/*
 * STRUMPACK -- STRUctured Matrices PACKage, Copyright (c) 2014, The
 * Regents of the University of California, through Lawrence Berkeley
 * National Laboratory (subject to receipt of any required approvals
 * from the U.S. Dept. of Energy).  All rights reserved.
 *
 * If you have questions about your rights to use or distribute this
 * software, please contact Berkeley Lab's Technology Transfer
 * Department at TTD@lbl.gov.
 *
 * NOTICE. This software is owned by the U.S. Department of Energy. As
 * such, the U.S. Government has been granted for itself and others
 * acting on its behalf a paid-up, nonexclusive, irrevocable,
 * worldwide license in the Software to reproduce, prepare derivative
 * works, and perform publicly and display publicly.  Beginning five
 * (5) years after the date permission to assert copyright is obtained
 * from the U.S. Department of Energy, and subject to any subsequent
 * five (5) year renewals, the U.S. Government is granted for itself
 * and others acting on its behalf a paid-up, nonexclusive,
 * irrevocable, worldwide license in the Software to reproduce,
 * prepare derivative works, distribute copies to the public, perform
 * publicly and display publicly, and to permit others to do so.
 *
 * Developers: Pieter Ghysels, Francois-Henry Rouet, Xiaoye S. Li.
 *             (Lawrence Berkeley National Lab, Computational Research
 *             Division).
 *
 */

#include "FrontHODLR.hpp"
#include "BPACK/BPACKWrapper.hpp"
#include "ExtendAdd.hpp"
#if defined(STRUMPACK_USE_CUDA)
#include "FrontGPUKernels.hpp"
#include <cuda_runtime.h>
#endif
#include "FrontHODLRSchurDevice.hpp"

#include <numeric>

namespace strumpack {

  // The ButterflyPACK option set this front's blocks are built from:
  // the --h2_* family for an H2 front (--sp_compression h2), the
  // --hodlr_* one for a HODLR or HODBF front.  The two are separate
  // objects with separate defaults, so an H2 run never reads the
  // HODLR options and the other way round.
  template<typename scalar_t> const bpack::BPACKOptions<scalar_t>&
  bpack_options(const SPOptions<scalar_t>& opts) {
    return opts.compression() == CompressionType::H2
      ? opts.H2_options() : opts.HODLR_options();
  }

  // The same, to modify on a copy of the options (a per-level
  // tolerance, the GPU turned off inside an OpenMP task).
  template<typename scalar_t> bpack::BPACKOptions<scalar_t>&
  bpack_options(SPOptions<scalar_t>& opts) {
    return opts.compression() == CompressionType::H2
      ? opts.H2_options() : opts.HODLR_options();
  }

  // F12's and F21's options: an H2 front's auto BF_entry_n15 (-1, the
  // --h2_* default) resolved by the ordering.  Entry-evaluated butterflies
  // with forwardN15flag 0 are too inaccurate on the irregular separators of
  // METIS or ParMETIS (four-block Poisson 200^3 on 64 ranks: no convergence
  // in 200 GMRES iterations; 11-12 with 3).  After a GEOMETRIC reordering 0
  // is as accurate (7 iterations both) and F12 and F21 cost 2.6x less.
  template<typename scalar_t> bpack::BPACKOptions<scalar_t>
  butterfly_options(const SPOptions<scalar_t>& opts) {
    auto o = bpack_options(opts);
    if (o.BF_entry_n15() < 0)
      o.set_BF_entry_n15
        (opts.reordering_method() == ReorderingStrategy::GEOMETRIC ? 0 : 3);
    return o;
  }

    static constexpr const char* kSchurBfStats[16] =
      {"Time_Fill", "Time_Entry", "Time_Entry_Traverse", "Time_Entry_BF", "Time_Entry_Comm", "Time_C_Extract", "Time_C_Mult", "Time_Extract_Gemm", "Cnt_Extract_Gemm", "Time_BF_MVP_Gemm_Leaf", "Time_BF_MVP_Gemm_Kernel", "Time_BF_MVP_Exchange", "Time_BF_MVP_All2All", "Time_BF_MVP_Other", "Flop_BF_MVP_Gemm_Leaf", "Flop_BF_MVP_Gemm_Kernel"};


  template<typename scalar_t,typename integer_t>
  FrontHODLR<scalar_t,integer_t>::FrontHODLR
  (integer_t sep, integer_t sep_begin, integer_t sep_end,
   std::vector<integer_t>& upd)
    : F_t(nullptr, nullptr, sep, sep_begin, sep_end, upd),
    commself_(MPI_COMM_SELF) { }

  template<typename scalar_t,typename integer_t>
  FrontHODLR<scalar_t,integer_t>::~FrontHODLR() {
#if defined(STRUMPACK_COUNT_FLOPS)
    auto HOD_mem =
      F11_.get_stat("Mem_Fill") + F11_.get_stat("Mem_Factor")
      + F12_.get_stat("Mem_Fill") + F21_.get_stat("Mem_Fill");
    if (F22_) HOD_mem += F22_->get_stat("Mem_Fill");
    STRUMPACK_SUB_MEMORY(HOD_mem*1.e6);
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::release_work_memory() {
    if (F22_) {
      TaskTimer t_traverse(TaskType::BF_EXTRACT_TRAVERSE, 3),
        t_bf(TaskType::BF_EXTRACT_ENTRY, 3),
        t_comm(TaskType::BF_EXTRACT_COMM, 3);
      t_traverse.set_elapsed(F22_->get_stat("Time_Entry_Traverse"));
      t_bf.set_elapsed(F22_->get_stat("Time_Entry_BF"));
      t_comm.set_elapsed(F22_->get_stat("Time_Entry_Comm"));
      STRUMPACK_SUB_MEMORY(F22_->get_stat("Mem_Fill")*1.e6);
      F22_.reset(nullptr);
    }
  }
  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::release_work_memory
  (VectorPool<scalar_t>& workspace) {
    release_work_memory();
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::CB_mult
  (Trans op, const DenseM_t& R, DenseM_t& S) const {
    F22_->mult(op, R, S);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::CB_extract
  (const VecVec_t& I, const VecVec_t& J, std::vector<DenseM_t>& B) const {
    F22_->extract_elements(I, J, B);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::CB_extract
  (const std::vector<std::size_t>& I, const std::vector<std::size_t>& J,
   DenseM_t& B) const {
    F22_->extract_elements(I, J, B);
  }

  template<typename scalar_t,typename integer_t> long long
  FrontHODLR<scalar_t,integer_t>::CB_mult_flops() const {
    return F22_->get_stat("Flop_C_Mult");
  }

  template<typename scalar_t,typename integer_t> DenseMatrix<scalar_t>
  FrontHODLR<scalar_t,integer_t>::get_dense_CB() const {
    const std::size_t dupd = dim_upd();
    DenseM_t CB(dupd, dupd), id(dupd, dupd);
    TIMER_TIME(TaskType::F22_MULT, 1, t_f22mult);
#if defined(STRUMPACK_PERMUTE_CB)
    if (CB_perm_.size() == dupd) {
      CB.eye();
      F22_->mult(Trans::N, CB, id);
      for (std::size_t c=0; c<dupd; c++) {
        auto pc = CB_perm_[c];
        for (std::size_t r=0; r<dupd; r++)
          CB(r, c) = id(CB_perm_[r], pc);
      }
    } else {
      id.eye();
      F22_->mult(Trans::N, id, CB);
    }
#else
    id.eye();
    F22_->mult(Trans::N, id, CB);
#endif
    TIMER_STOP(t_f22mult);
#if defined(STRUMPACK_COUNT_FLOPS)
    long long int f = F22_->get_stat("Flop_C_Mult");
    STRUMPACK_CB_SAMPLE_FLOPS(f);
    STRUMPACK_FLOPS(f);
#endif
    return CB;
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::extend_add_to_dense
  (DenseM_t& paF11, DenseM_t& paF12, DenseM_t& paF21, DenseM_t& paF22,
   const F_t* p, int task_depth) {
    const std::size_t dupd = dim_upd();
    if (!dupd) return;
    const std::size_t pdsep = paF11.rows();
    std::size_t upd2sep;
    auto I = this->upd_to_parent(p, upd2sep);
    auto CB = get_dense_CB();
#if defined(STRUMPACK_USE_OPENMP_TASKLOOP)
#pragma omp taskloop default(shared) grainsize(64)      \
  if(task_depth < params::task_recursion_cutoff_level)
#endif
    for (std::size_t c=0; c<dupd; c++) {
      auto pc = I[c];
      if (pc < pdsep) {
        for (std::size_t r=0; r<upd2sep; r++)
          paF11(I[r],pc) += CB(r,c);
        for (std::size_t r=upd2sep; r<dupd; r++)
          paF21(I[r]-pdsep,pc) += CB(r,c);
      } else {
        for (std::size_t r=0; r<upd2sep; r++)
          paF12(I[r],pc-pdsep) += CB(r, c);
        for (std::size_t r=upd2sep; r<dupd; r++)
          paF22(I[r]-pdsep,pc-pdsep) += CB(r,c);
      }
    }
    STRUMPACK_FLOPS((is_complex<scalar_t>()?2:1) * dupd * dupd);
    STRUMPACK_FULL_RANK_FLOPS((is_complex<scalar_t>()?2:1) * dupd * dupd);
    release_work_memory();
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::extend_add_to_blr
  (BLRM_t& paF11, BLRM_t& paF12, BLRM_t& paF21, BLRM_t& paF22,
   const F_t* p, VectorPool<scalar_t>& workspace,
   int task_depth, const Opts_t& opts) {
    // extend_add from Dense to seq. BLR
    const std::size_t pdsep = paF11.rows();
    const std::size_t dupd = dim_upd();
    std::size_t upd2sep;
    auto I = this->upd_to_parent(p, upd2sep);
    auto CB = get_dense_CB();
#if defined(STRUMPACK_USE_OPENMP_TASKLOOP)
#pragma omp taskloop default(shared) grainsize(64)      \
  if(task_depth < params::task_recursion_cutoff_level)
#endif
    for (std::size_t c=0; c<dupd; c++) {
      auto pc = I[c];
      if (pc < pdsep) {
        for (std::size_t r=0; r<upd2sep; r++)
          paF11(I[r],pc) += CB(r,c);
        for (std::size_t r=upd2sep; r<dupd; r++)
          paF21(I[r]-pdsep,pc) += CB(r,c);
      } else {
        for (std::size_t r=0; r<upd2sep; r++)
          paF12(I[r],pc-pdsep) += CB(r, c);
        for (std::size_t r=upd2sep; r<dupd; r++)
          paF22(I[r]-pdsep,pc-pdsep) += CB(r,c);
      }
    }
    STRUMPACK_FLOPS((is_complex<scalar_t>()?2:1) * dupd * dupd);
    STRUMPACK_FULL_RANK_FLOPS((is_complex<scalar_t>()?2:1) * dupd * dupd);
    release_work_memory(workspace);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::extend_add_to_blr_col
  (BLRM_t& paF11, BLRM_t& paF12, BLRM_t& paF21, BLRM_t& paF22,
   const F_t* p, integer_t begin_col, integer_t end_col, int task_depth,
   const Opts_t& opts) {
    // extend_add from Dense to seq. BLR
    const std::size_t pdsep = paF11.rows();
    const std::size_t dupd = dim_upd();
    std::size_t upd2sep;
    auto I = this->upd_to_parent(p, upd2sep);
    auto CB = get_dense_CB();
#if defined(STRUMPACK_USE_OPENMP_TASKLOOP)
#pragma omp taskloop default(shared) grainsize(64)      \
  if(task_depth < params::task_recursion_cutoff_level)
#endif
    for (std::size_t c=0; c<dupd; c++) {
      auto pc = I[c];
      if (pc < std::size_t(begin_col) || pc >= std::size_t(end_col))
        continue;
      if (pc < pdsep) {
        for (std::size_t r=0; r<upd2sep; r++)
          paF11(I[r],pc) += CB(r,c);
        for (std::size_t r=upd2sep; r<dupd; r++)
          paF21(I[r]-pdsep,pc) += CB(r,c);
      } else {
        for (std::size_t r=0; r<upd2sep; r++)
          paF12(I[r],pc-pdsep) += CB(r, c);
        for (std::size_t r=upd2sep; r<dupd; r++)
          paF22(I[r]-pdsep,pc-pdsep) += CB(r,c);
      }
    }
    STRUMPACK_FLOPS((is_complex<scalar_t>()?2:1) * dupd * dupd);
    STRUMPACK_FULL_RANK_FLOPS((is_complex<scalar_t>()?2:1) * dupd * dupd);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::extend_add_copy_to_buffers
  (std::vector<std::vector<scalar_t>>& sbuf,
   const FrontMPI<scalar_t,integer_t>* pa) const {
    const std::size_t dupd = dim_upd();
    if (!dupd) return;
    auto CB = get_dense_CB();
    ExtendAdd<scalar_t,integer_t>::extend_add_seq_copy_to_buffers
      (CB, sbuf, pa, this);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::extadd_blr_copy_to_buffers
  (std::vector<std::vector<scalar_t>>& sbuf,
   const FrontBLRMPI<scalar_t,integer_t>* pa) const {
    const std::size_t dupd = dim_upd();
    if (!dupd) return;
    auto CB = get_dense_CB();
    BLR::BLRExtendAdd<scalar_t,integer_t>::
      seq_copy_to_buffers(CB, sbuf, pa, this);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::extadd_blr_copy_to_buffers_col
  (std::vector<std::vector<scalar_t>>& sbuf,
   const FrontBLRMPI<scalar_t,integer_t>* pa,
   integer_t begin_col, integer_t end_col, const Opts_t& opts) const {
    const std::size_t dupd = dim_upd();
    if (!dupd) return;
    auto CB = get_dense_CB();
    BLR::BLRExtendAdd<scalar_t,integer_t>::
      seq_copy_to_buffers_col(CB, sbuf, pa, this, begin_col, end_col);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::sample_CB
  (Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa, int task_depth) const {
    auto I = this->upd_to_parent(pa);
    auto cR = R.extract_rows(I);
    DenseM_t cS(dim_upd(), R.cols());
    TIMER_TIME(TaskType::F22_MULT, 1, t_f22mult);
    CB_mult(op, cR, cS);
    TIMER_STOP(t_f22mult);
    S.scatter_rows_add(I, cS, task_depth);
#if defined(STRUMPACK_COUNT_FLOPS)
    long long int f = CB_mult_flops() + cS.rows()*cS.cols();
    STRUMPACK_CB_SAMPLE_FLOPS(f);
    STRUMPACK_FLOPS(f);
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::sample_CB_to_F11
  (Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa, int task_depth) const {
    const std::size_t dupd = dim_upd();
    if (!dupd) return;
    std::size_t u2s;
    auto Ir = this->upd_to_parent(pa, u2s);
    auto Rcols = R.cols();
    DenseM_t cR(dupd, Rcols);
    for (std::size_t c=0; c<Rcols; c++) {
      for (std::size_t r=0; r<u2s; r++) cR(r,c) = R(Ir[r],c);
      for (std::size_t r=u2s; r<dupd; r++) cR(r,c) = scalar_t(0.);
    }
    DenseM_t cS(dupd, Rcols);
    TIMER_TIME(TaskType::F22_MULT, 1, t_f22mult);
    CB_mult(op, cR, cS);
    TIMER_STOP(t_f22mult);
    for (std::size_t c=0; c<Rcols; c++)
      for (std::size_t r=0; r<u2s; r++)
        S(Ir[r],c) += cS(r,c);
#if defined(STRUMPACK_COUNT_FLOPS)
    long long int f = CB_mult_flops() + Rcols*u2s;
    STRUMPACK_CB_SAMPLE_FLOPS(f);
    STRUMPACK_FLOPS(f);
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::sample_CB_to_F12
  (Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa, int task_depth) const {
    const std::size_t dupd = dim_upd();
    if (!dupd) return;
    std::size_t u2s;
    auto Ir = this->upd_to_parent(pa, u2s);
    auto Rcols = R.cols();
    auto pds = pa->dim_sep();
    DenseM_t cR(dupd, Rcols), cS(dupd, Rcols);
    if (op == Trans::N) {
      for (std::size_t c=0; c<Rcols; c++) {
        for (std::size_t r=0; r<u2s; r++) cR(r,c) = scalar_t(0.);
        for (std::size_t r=u2s; r<dupd; r++)
          cR(r,c) = R(Ir[r]-pds,c);
      }
      TIMER_TIME(TaskType::F22_MULT, 1, t_f22mult);
      CB_mult(op, cR, cS);
      TIMER_STOP(t_f22mult);
      for (std::size_t c=0; c<Rcols; c++)
        for (std::size_t r=0; r<u2s; r++)
          S(Ir[r],c) += cS(r,c);
#if defined(STRUMPACK_COUNT_FLOPS)
      long long int f = CB_mult_flops() + Rcols*u2s;
      STRUMPACK_CB_SAMPLE_FLOPS(f);
      STRUMPACK_FLOPS(f);
#endif
    } else {
      for (std::size_t c=0; c<Rcols; c++) {
        for (std::size_t r=0; r<u2s; r++) cR(r,c) = R(Ir[r],c);
        for (std::size_t r=u2s; r<dupd; r++) cR(r,c) = scalar_t(0.);
      }
      TIMER_TIME(TaskType::F22_MULT, 1, t_f22mult);
      CB_mult(op, cR, cS);
      TIMER_STOP(t_f22mult);
      for (std::size_t c=0; c<Rcols; c++)
        for (std::size_t r=u2s; r<dupd; r++)
          S(Ir[r]-pds,c) += cS(r,c);
#if defined(STRUMPACK_COUNT_FLOPS)
      long long int f = CB_mult_flops() + Rcols*(dupd-u2s);
      STRUMPACK_CB_SAMPLE_FLOPS(f);
      STRUMPACK_FLOPS(f);
#endif
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::sample_CB_to_F21
  (Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa, int task_depth) const {
    const std::size_t dupd = dim_upd();
    if (!dupd) return;
    std::size_t u2s;
    auto Ir = this->upd_to_parent(pa, u2s);
    auto pds = pa->dim_sep();
    auto Rcols = R.cols();
    DenseM_t cR(dupd, Rcols), cS(dupd, Rcols);
    if (op == Trans::N) {
      for (std::size_t c=0; c<Rcols; c++) {
        for (std::size_t r=0; r<u2s; r++) cR(r,c) = R(Ir[r],c);
        for (std::size_t r=u2s; r<dupd; r++) cR(r,c) = scalar_t(0.);
      }
      TIMER_TIME(TaskType::F22_MULT, 1, t_f22mult);
      CB_mult(op, cR, cS);
      TIMER_STOP(t_f22mult);
      for (std::size_t c=0; c<Rcols; c++)
        for (std::size_t r=u2s; r<dupd; r++)
          S(Ir[r]-pds,c) += cS(r,c);
#if defined(STRUMPACK_COUNT_FLOPS)
      long long int f = CB_mult_flops() + Rcols*(dupd-u2s);
      STRUMPACK_CB_SAMPLE_FLOPS(f);
      STRUMPACK_FLOPS(f);
#endif
    } else {
      for (std::size_t c=0; c<Rcols; c++) {
        for (std::size_t r=0; r<u2s; r++) cR(r,c) = scalar_t(0.);
        for (std::size_t r=u2s; r<dupd; r++)
          cR(r,c) = R(Ir[r]-pds,c);
      }
      TIMER_TIME(TaskType::F22_MULT, 1, t_f22mult);
      CB_mult(op, cR, cS);
      TIMER_STOP(t_f22mult);
      for (std::size_t c=0; c<Rcols; c++)
        for (std::size_t r=0; r<u2s; r++)
          S(Ir[r],c) += cS(r,c);
#if defined(STRUMPACK_COUNT_FLOPS)
      long long int f = CB_mult_flops() + Rcols*u2s;
      STRUMPACK_CB_SAMPLE_FLOPS(f);
      STRUMPACK_FLOPS(f);
#endif
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::sample_CB_to_F22
  (Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa, int task_depth) const {
    const std::size_t dupd = dim_upd();
    if (!dupd) return;
    std::size_t u2s;
    auto Ir = this->upd_to_parent(pa, u2s);
    auto pds = pa->dim_sep();
    auto Rcols = R.cols();
    DenseM_t cR(dupd, Rcols);
    for (std::size_t c=0; c<Rcols; c++) {
      for (std::size_t r=0; r<u2s; r++) cR(r,c) = scalar_t(0.);
      for (std::size_t r=u2s; r<dupd; r++)
        cR(r,c) = R(Ir[r]-pds,c);
    }
    DenseM_t cS(dupd, Rcols);
    TIMER_TIME(TaskType::F22_MULT, 1, t_f22mult);
    CB_mult(op, cR, cS);
    TIMER_STOP(t_f22mult);
    for (std::size_t c=0; c<Rcols; c++)
      for (std::size_t r=u2s; r<dupd; r++)
        S(Ir[r]-pds,c) += cS(r,c);
#if defined(STRUMPACK_COUNT_FLOPS)
    long long int f = CB_mult_flops() + Rcols*(dupd-u2s);
    STRUMPACK_CB_SAMPLE_FLOPS(f);
    STRUMPACK_FLOPS(f);
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::element_extraction
  (const SpMat_t& A, const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   std::vector<DenseMW_t>& B, int task_depth, bool skip_sparse) {
    if (skip_sparse) {
      for (std::size_t k=0; k<I.size(); k++)
        B[k].zero();
    } else {
      TIMER_TIME(TaskType::EXTRACT_SEP_2D, 2, t_ex_sep);
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
      for (std::size_t k=0; k<I.size(); k++)
        A.extract_separator(sep_end_, I[k], J[k], B[k], task_depth);
    }
    TIMER_TIME(TaskType::GET_SUBMATRIX_2D, 2, t_getsub);
    if (lchild_)
      lchild_->extract_CB_sub_matrix_blocks(I, J, B, task_depth);
    if (rchild_)
      rchild_->extract_CB_sub_matrix_blocks(I, J, B, task_depth);
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontHODLR<scalar_t,integer_t>::multifrontal_factorization
  (const SpMat_t& A, const Opts_t& opts, int etree_level, int task_depth) {
    ReturnCode err_code = ReturnCode::SUCCESS;
    // An H2 front on the GPU takes its children's contribution blocks on
    // the device (four_block_extraction_device), so a FrontGPU child
    // leaves its own there, as for FrontH2Only.
    if (opts.compression() == CompressionType::H2 &&
        bpack_options(opts).use_gpu() && !task_depth && this->dim_blk() &&
        bpack_options(opts).compression_algorithm() ==
        bpack::CompressionAlgorithm::ELEMENT_EXTRACTION)
      for (auto* ch : {lchild_.get(), rchild_.get()})
        if (ch) ch->keep_CB_on_device(true);
    if (lchild_) {
      auto el = lchild_->multifrontal_factorization
        (A, opts, etree_level+1, task_depth);
      if (el != ReturnCode::SUCCESS) err_code = el;
    }
    if (rchild_) {
      auto er = rchild_->multifrontal_factorization
        (A, opts, etree_level+1, task_depth);
      if (er != ReturnCode::SUCCESS) err_code = er;
    }
    if (!this->dim_blk()) return err_code;
    TaskTimer t("");
    if (opts.print_compressed_front_stats()) t.start();
    construct_hierarchy(A, opts, task_depth);
    switch (bpack_options(opts).compression_algorithm()) {
    case bpack::CompressionAlgorithm::RANDOM_SAMPLING:
      compress_sampling(A, opts, task_depth); break;
    case bpack::CompressionAlgorithm::ELEMENT_EXTRACTION: {
      auto lopts = opts;
      bpack_options(lopts).set_rel_tol
        (bpack_options(lopts).rel_tol() / (etree_level+1));
      compress_extraction(A, lopts, task_depth);
    } break;
    }
#if defined(STRUMPACK_COUNT_FLOPS)
    auto HOD_peak_mem = F11_.get_stat("Mem_Peak") +
      F12_.get_stat("Mem_Peak") + F21_.get_stat("Mem_Peak");
    if (F22_) HOD_peak_mem += F22_->get_stat("Mem_Peak");
    STRUMPACK_ADD_MEMORY(HOD_peak_mem*1.e6);
    STRUMPACK_SUB_MEMORY(HOD_peak_mem*1.e6);
    auto HOD_mem =
      F11_.get_stat("Mem_Fill") + F11_.get_stat("Mem_Factor") +
      F12_.get_stat("Mem_Fill") + F21_.get_stat("Mem_Fill");
    if (F22_) HOD_mem += F22_->get_stat("Mem_Fill");
    STRUMPACK_ADD_MEMORY(HOD_mem*1.e6);
#endif
    if (opts.print_compressed_front_stats()) {
      auto time = t.elapsed();
      float perbyte = 1.0e6 / sizeof(scalar_t);
      auto F11rank = F11_.get_stat("Rank_max");
      float F11nnzH = F11_.get_stat("Mem_Fill") * perbyte;
      float F11nnzFactors = F11_.get_stat("Mem_Factor") * perbyte;
      auto F12rank = F12_.get_stat("Rank_max");
      float F12nnzH = F12_.get_stat("Mem_Fill") * perbyte;
      auto F21rank = F21_.get_stat("Rank_max");
      float F21nnzH = F21_.get_stat("Mem_Fill") * perbyte;
      int F22rank = 0;
      float F22nnzH = 0;
      if (F22_) {
        F22rank = F22_->get_stat("Rank_max");
        F22nnzH = F22_->get_stat("Mem_Fill") * perbyte;
      }
      std::cout << "#   - HODLR front: Nsep= " << dim_sep()
                << " Nupd= " << dim_upd()
                << " level= " << etree_level << "\n#       "
                << " nnz(F11)= " << F11nnzH << " , nnz(factor(F11))= "
                << F11nnzFactors << " , rank(F11)= " << F11rank << " ,\n#       "
                << " nnz(F12)= " << F12nnzH << " , rank(F12)= " << F12rank << " , "
                << " nnz(F21)= " << F21nnzH << " , rank(F21)= " << F21rank << " ,\n#       "
                << " nnz(F22)= " << F22nnzH << " , rank(F22)= " << F22rank << " , "
                << (float(F11nnzH + F11nnzFactors + F12nnzH + F21nnzH + F22nnzH)
                    / (float(dim_blk())*dim_blk()) * 100.)
                << " %compression, time= " << time
                << " sec" << std::endl;
      if (bpack_options(opts).compression_algorithm() ==
          bpack::CompressionAlgorithm::ELEMENT_EXTRACTION) {
        std::ostringstream os;
        os << "#   - HODLR front: Nsep= " << dim_sep() << " Nupd= " << dim_upd()
           << " level= " << etree_level << " time: F11 compress= " << step_time_[0]
           << " , F11 factor= " << step_time_[1] << " , F12= " << step_time_[2]
           << " , F21= " << step_time_[3] << " , Schur= " << step_time_[4]
           << " , F22= " << step_time_[5] << " sec\n";
        os << "#   - HODLR front F22 entries: sparse+CB= " << step_time_[6]
           << " , Schur= " << step_time_[7] << " sec\n";
        // (of the Schur step: F11's inverse inside its samples, as
        // FrontHODLRMPI prints it)
        os << "#   - HODLR front Schur samples: F11 inverse= " << f11_inv_time_
           << " sec in " << f11_inv_calls_ << " calls\n";
        {
          const char* bn[16] = {"fill", "entry", "entry_traverse", "entry_BF", "entry_comm", "C_extract", "C_mult", "gemm_time", "gemm_cnt", "mvp_leaf", "mvp_kern", "mvp_exch", "mvp_a2a", "mvp_other", "mvp_fl_leaf", "mvp_fl_kern"};
          for (int w=0; w<3; w++) {
            const char* wh[3] = {"F12", "F21", "S"};
            os << "#        " << wh[w] << " butterfly:";
            for (int q=0; q<16; q++) {
              double v = w==0 ? F12_.get_stat(kSchurBfStats[q])
                : (w==1 ? F21_.get_stat(kSchurBfStats[q]) : schur_bf_[q]);
              os << " " << bn[q] << "= " << v;
            }
            os << "\n";
          }
        }
        if (etree_level == 0) {
          double xp[12];
          bpack::BPACK_get_extraction_profile<scalar_t>(xp);
          const char* nm[8] = {"resolve", "tasks", "vectors up",
                               "column side", "compute", "pack",
                               "route", "unpack"};
          os << "#   - compressed-child extraction profile, all fronts (sec):\n";
          for (int x=0; x<8; x++)
            os << "#        " << nm[x] << "= " << xp[x] << "\n";
          os << "#        route MPI= " << xp[8] << " , entries= " << xp[9]
             << " , bytes routed= " << xp[10] << " , calls= " << xp[11] << "\n";
        }
        std::cout << os.str() << std::flush;
      }
#if defined(STRUMPACK_COUNT_FLOPS)
      std::cout << "#        total memory: "
                << double(strumpack::params::memory) / 1.0e6 << " MB"
                << ",   peak memory: "
                << double(strumpack::params::peak_memory) / 1.0e6
                << " MB" << std::endl;
#endif
    }
    // the solve multiplies by F21 forward and F12 backward: on the GPU,
    // their one-time setup now, in the factorization, rather than in the
    // first solve
    if (dim_upd()) {
      F21_.prepare_mult(Trans::N);
      F12_.prepare_mult(Trans::N);
    } else F11_.prepare_solve();  // (otherwise the Schur update solved with it)
    if (lchild_) lchild_->release_work_memory();
    if (rchild_) rchild_->release_work_memory();
    return err_code;
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::construct_hierarchy
  (const SpMat_t& A, const Opts_t& opts, int task_depth) {
    TIMER_TIME(TaskType::CONSTRUCT_HIERARCHY, 0, t_construct_h);
    TIMER_TIME(TaskType::EXTRACT_GRAPH, 0, t_graph_11);
    auto g = A.extract_graph
      (opts.separator_ordering_level(), sep_begin_, sep_end_);
    TIMER_STOP(t_graph_11);
    // the GPU HODLR (--hodlr_use_gpu) for F11 and F22 (a HODLR built
    // from matvecs, by compress_sampling, stays on the CPU), unless
    // this front is factored in an OpenMP task of a dense ancestor
    // (task_depth > 0), concurrently with its sibling: the GPU HODLR
    // is not thread safe
    auto hopts = bpack_options(opts);
    if (task_depth) hopts.set_use_gpu(0);
    F22_gpu_ = hopts.use_gpu() > 0;
    // --sp_compression h2: F11 becomes an H2 (ButterflyPACK's format 7) and
    // the other blocks stay as they are, so F12 and F21 are built on the
    // H2's mesh and the Schur complement goes through its inverse.  An H2
    // clusters its own points, so it takes geometry instead of the
    // separator tree and the graph.
    const bool h2 = opts.compression() == CompressionType::H2;
    // c_bpack_set_entry_addend writes a kernelquant term that only the
    // Fortran entry path and the HODLR GPU fill read; an H2 would ignore it
    // without saying so, and the Schur complement would be left out of F22.
    // Until that is implemented, an H2 F22 takes the Schur's entries through
    // Schur.extract_add_elements, which is what F22_gpu_ false selects.
    if (h2) F22_gpu_ = false;
    // (element extraction only: a sampled front's blocks never ask for
    // entries)
    h2_gpu_ = h2 && hopts.use_gpu() > 0 &&
      bpack_options(opts).compression_algorithm() ==
      bpack::CompressionAlgorithm::ELEMENT_EXTRACTION;
    F22_h2_gpu_ = h2_gpu_ && dim_upd() > 0;
    auto h11opts = hopts;
    if (h2) {
      if (!opts.coordinates())
        throw std::invalid_argument
          ("--sp_compression h2 needs the coordinates of the degrees of "
           "freedom: the sparse solver sets them itself after a GEOMETRIC "
           "reordering; with any other ordering the application passes "
           "them with set_coordinates");
      h11opts.set_format(7);
      std::vector<std::size_t> idx(dim_sep());
      for (integer_t i=0; i<dim_sep(); i++)
        idx[i] = std::size_t(sep_begin_) + i;
      std::vector<typename RealType<scalar_t>::value_type> points;
      const int dk = front_points(opts, idx, points);
      F11_ = bpack::BPACKMatrix<scalar_t>
        (commself_, int(dim_sep()), points.data(), dk, h11opts);
    } else
      F11_ = bpack::BPACKMatrix<scalar_t>
        (commself_, sep_tree_, g, hopts);
    if (dim_upd()) {
      if (bpack_options(opts).compression_algorithm() ==
          bpack::CompressionAlgorithm::ELEMENT_EXTRACTION) {
        TIMER_TIME(TaskType::EXTRACT_GRAPH, 0, t_graph_22);
        auto gCB = A.extract_graph_CB(opts.separator_ordering_level(), this->upd());
        auto g12 = A.extract_graph_sep_CB
          (opts.separator_ordering_level(), sep_begin_, sep_end_, this->upd());
        auto g21 = A.extract_graph_CB_sep
          (opts.separator_ordering_level(), sep_begin_, sep_end_, this->upd());
#if defined(STRUMPACK_PERMUTE_CB)
        CB_perm_.resize(dim_upd());
        CB_iperm_.resize(dim_upd());
        auto CB_tree = gCB.recursive_bisection
          (bpack_options(opts).leaf_size(), 0,
           CB_perm_.data(), CB_iperm_.data(), 0, 0, gCB.size());
        gCB.permute(CB_perm_.data(), CB_iperm_.data());
        g12.permute_cols(CB_perm_.data());
        g21.permute_rows(CB_iperm_.data());
#else
        structured::ClusterTree CB_tree(dim_upd());
        CB_tree.refine(bpack_options(opts).leaf_size());
#endif
        TIMER_STOP(t_graph_22);
        if (h2) {
          // F22 is a compression-only H2 (ButterflyPACK's precon 2): its
          // entries are only served to the parent, never factored.
          auto h22opts = hopts;
          h22opts.set_format(7);
          h22opts.set_compression_only(true);
          std::vector<std::size_t> idx22(dim_upd());
          for (integer_t i=0; i<dim_upd(); i++)
            idx22[i] = std::size_t(this->upd_[i]);
          std::vector<typename RealType<scalar_t>::value_type> p22;
          const int d22 = front_points(opts, idx22, p22);
          F22_ = std::unique_ptr<bpack::BPACKMatrix<scalar_t>>
            (new bpack::BPACKMatrix<scalar_t>
             (commself_, int(dim_upd()), p22.data(), d22, h22opts, &F11_));
        } else
          F22_ = std::unique_ptr<bpack::BPACKMatrix<scalar_t>>
            (new bpack::BPACKMatrix<scalar_t>
             (commself_, CB_tree, gCB, hopts, &F11_));
        auto knn = bpack_options(opts).knn_lrbf();
        auto nns12 = bpack::get_odiag_neighbors(knn, g12, g, gCB);
        auto nns21 = bpack::get_odiag_neighbors(knn, g21, gCB, g);
        F12_ = bpack::ButterflyMatrix<scalar_t>
          (F11_, *F22_, nns12, nns21, butterfly_options(opts));
        F21_ = bpack::ButterflyMatrix<scalar_t>
          (*F22_, F11_, nns21, nns12, butterfly_options(opts));
      } else {
        structured::ClusterTree CB_tree(dim_upd());
        CB_tree.refine(bpack_options(opts).leaf_size());
        F22_ = std::unique_ptr<bpack::BPACKMatrix<scalar_t>>
          (new bpack::BPACKMatrix<scalar_t>
           (commself_, CB_tree, hopts, &F11_));
        F12_ = bpack::ButterflyMatrix<scalar_t>(F11_, *F22_);
        F21_ = bpack::ButterflyMatrix<scalar_t>(*F22_, F11_);
      }
    }
  }


  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::compress_extraction
  (const SpMat_t& A, const Opts_t& opts, int task_depth) {
    TaskTimer t("");
    t.start();
    double tlast = 0.;
    auto lap = [&]() { double e = t.elapsed(), d = e - tlast; tlast = e; return d; };
    F11_.set_sampling_parameter(1.2);
    auto extract_F11 =
      [&](VecVec_t& I, VecVec_t& J, std::vector<DenseMW_t>& B,
          bpack::ExtractionMeta& e) {
        for (auto& Ik : I) for (auto& i : Ik) i += this->sep_begin_;
        for (auto& Jk : J) for (auto& j : Jk) j += this->sep_begin_;
        element_extraction(A, I, J, B, task_depth);
      };
    // On the GPU F11 and F22 take their entries on the device, as
    // FrontH2Only's H2 does: a device block callback (tried first) adds the
    // children's contribution blocks from their device copies and the
    // sparse part as entries into the H2's own device blocks, so nothing
    // goes through the host.  The host callbacks stay for the calls the
    // device one declines, in the distributed form the device callback is
    // registered with (one rank: 1 x 1 grids).
    using DistMW_t = DistributedMatrixWrapper<scalar_t>;
    using BPM_t = bpack::BPACKMatrix<scalar_t>;
    auto local = [](std::vector<DistMW_t>& B) {
      std::vector<DenseMW_t> Bl;
      Bl.reserve(B.size());
      for (auto& Bk : B)
        Bl.emplace_back(Bk.rows(), Bk.cols(), Bk.data(), std::max(1, Bk.ld()));
      return Bl;
    };
    { TIMER_TIME(TaskType::HSS_COMPRESS, 0, t_f11_compress);
      if (h2_gpu_) {
        auto extract_F11_dist =
          [&](VecVec_t& I, VecVec_t& J, std::vector<DistMW_t>& B,
              bpack::ExtractionMeta& e) {
            auto Bl = local(B);
            extract_F11(I, J, Bl, e);
          };
        auto extract_F11_device =
          [&](VecVec_t& I, VecVec_t& J,
              const std::vector<bpack::SketchTarget>& B, void* stream) {
            for (auto& Ik : I) for (auto& i : Ik) i += this->sep_begin_;
            for (auto& Jk : J) for (auto& j : Jk) j += this->sep_begin_;
            return four_block_extraction_device(A, I, J, B, false, stream);
          };
        F11_.compress(extract_F11_dist, typename BPM_t::delem_sketch_t(),
                      typename BPM_t::delem_sketch_device_t(),
                      extract_F11_device);
      } else F11_.compress(extract_F11); }
    step_time_[0] = lap();
    { TIMER_TIME(TaskType::HSS_FACTOR, 0, t_fact);
      F11_.factor(); }
    step_time_[1] = lap();
    compress_flops_F11();
    if (dim_upd()) {
      // F12_.set_sampling_parameter(2.0);
      // F21_.set_sampling_parameter(2.0);
      auto extract_F12 =
        [&](VecVec_t& I, VecVec_t& J, std::vector<DenseMW_t>& B,
            bpack::ExtractionMeta& e) {
          for (auto& Ik : I) for (auto& i : Ik) i += this->sep_begin_;
#if defined(STRUMPACK_PERMUTE_CB)
          for (auto& Jk : J) for (auto& j : Jk) j = this->upd_[CB_iperm_[j]];
#else
          for (auto& Jk : J) for (auto& j : Jk) j = this->upd_[j];
#endif
          element_extraction(A, I, J, B, task_depth);
        };
      auto extract_F21 =
        [&](VecVec_t& I, VecVec_t& J, std::vector<DenseMW_t>& B,
            bpack::ExtractionMeta& e) {
#if defined(STRUMPACK_PERMUTE_CB)
          for (auto& Ik : I) for (auto& i : Ik) i = this->upd_[CB_iperm_[i]];
#else
          for (auto& Ik : I) for (auto& i : Ik) i = this->upd_[i];
#endif
          for (auto& Jk : J) for (auto& j : Jk) j += this->sep_begin_;
          element_extraction(A, I, J, B, task_depth);
        };
      // On the GPU F12's and F21's entries go to the device too: the
      // butterflies' GPU block evaluator (ButterflyPACK leaves them there
      // for the device rank-reveal), filled as F11's and F22's are; a
      // child that cannot serve on the device leaves the host's blocks to
      // be uploaded, since the evaluator has no host fallback below it.
#if defined(STRUMPACK_USE_CUDA)
      auto fill_device =
        [&](VecVec_t& I, VecVec_t& J,
            const std::vector<bpack::SketchTarget>& B, void* stream) {
          if (four_block_extraction_device(A, I, J, B, false, stream))
            return true;
          const std::size_t nk = I.size();
          std::vector<DenseM_t> Bh(nk);
          std::vector<DenseMW_t> Bw;
          Bw.reserve(nk);
          for (std::size_t k=0; k<nk; k++) {
            Bh[k] = DenseM_t(I[k].size(), J[k].size());
            Bw.emplace_back(Bh[k].rows(), Bh[k].cols(), Bh[k].data(),
                            std::max(std::size_t(1), Bh[k].rows()));
          }
          element_extraction(A, I, J, Bw, task_depth);
          auto s = static_cast<cudaStream_t>(stream);
          for (std::size_t k=0; k<nk; k++)
            if (Bh[k].rows() && Bh[k].cols())
              cudaMemcpy2DAsync
                (B[k].p, B[k].ld*sizeof(scalar_t), Bh[k].data(),
                 Bh[k].ld()*sizeof(scalar_t), Bh[k].rows()*sizeof(scalar_t),
                 Bh[k].cols(), cudaMemcpyHostToDevice, s);
          cudaStreamSynchronize(s);
          return true;
        };
      if (h2_gpu_) {
        F12_.set_device_blocks
          ([&](VecVec_t& I, VecVec_t& J,
               const std::vector<bpack::SketchTarget>& B, void* stream) {
            for (auto& Ik : I) for (auto& i : Ik) i += this->sep_begin_;
#if defined(STRUMPACK_PERMUTE_CB)
            for (auto& Jk : J) for (auto& j : Jk) j = this->upd_[CB_iperm_[j]];
#else
            for (auto& Jk : J) for (auto& j : Jk) j = this->upd_[j];
#endif
            return fill_device(I, J, B, stream);
          });
        F21_.set_device_blocks
          ([&](VecVec_t& I, VecVec_t& J,
               const std::vector<bpack::SketchTarget>& B, void* stream) {
#if defined(STRUMPACK_PERMUTE_CB)
            for (auto& Ik : I) for (auto& i : Ik) i = this->upd_[CB_iperm_[i]];
#else
            for (auto& Ik : I) for (auto& i : Ik) i = this->upd_[i];
#endif
            for (auto& Jk : J) for (auto& j : Jk) j += this->sep_begin_;
            return fill_device(I, J, B, stream);
          });
      }
#endif
      { TIMER_TIME(TaskType::LRBF_COMPRESS, 0, t_lrbf_compress);
        F12_.compress(extract_F12);
        step_time_[2] = lap();
        F21_.compress(extract_F21);
        step_time_[3] = lap(); }
      compress_flops_F12_F21();

      // first construct S=-F21*inv(F11)*F12, then construct F22+S
      // using element extraction
      auto sample_Schur =
        [&](Trans op, scalar_t a, const DenseM_t& R, scalar_t b, DenseM_t& S) {
          TIMER_TIME(TaskType::RANDOM_SAMPLING, 0, t_sampling);
          TIMER_TIME(TaskType::HSS_SCHUR_PRODUCT, 2, t_sprod);
          DenseM_t F12R(F12_.rows(), R.cols()),
            invF11F12R(F11_.rows(), R.cols());
          auto& F1 = (op == Trans::N) ? F12_ : F21_;
          auto& F2 = (op == Trans::N) ? F21_ : F12_;
          a = -a; // construct S=b*S-a*F21*inv(F11)*F12
          F1.mult(op, R, F12R);
          if (a != scalar_t(1.))
            F12R.scale(a);
          long long int invf11_mult_flops = F11_.inv_mult(op, F12R, invF11F12R);
          f11_inv_time_ += F11_.get_stat("Time_C_Mult");
          f11_inv_calls_ += 1;
          if (b != scalar_t(0.)) {
            DenseM_t Stmp(S.rows(), S.cols());
            F2.mult(op, invF11F12R, Stmp);
            S.scale_and_add(b, Stmp);
          } else F2.mult(op, invF11F12R, S);
          compress_flops_Schur(invf11_mult_flops);
        };
      bpack::ButterflyMatrix<scalar_t> Schur(*F22_, *F22_);
      // S from the factors of F12 and F21 when they are low rank; its
      // entries computed by ButterflyPACK when F22 is built on the GPU
      // (on the device, from the rows of S each rank holds), else
      // extracted with the children's (Schur.extract_add_elements)
      // c_bf_schur_deterministic composes F21, inv(F11) and F12 from their
      // low-rank factors inside Fortran, reaching an H2's inverse through the
      // C_BPACK_Inv_Mult bridge.  That composition is wrong for format 7, by
      // enough to cost 59 GMRES iterations against 5 at 100^3 and to diverge
      // at 200^3, and no tolerance reaches it.  The sampled Schur reaches the
      // inverse through BPACKMatrix::inv_mult, which permutes into the tree's
      // order; it is both right and faster, so an H2 always takes it.
      bool lr = bpack_options(opts).butterfly_levels() == 0 &&
        opts.compression() != CompressionType::H2;
      bool schur_added = lr && F22_gpu_;
      if (lr) {
        Schur.compress_schur(F21_, F11_, F12_);
        compress_flops_Schur(F11_.get_stat("Flop_C_Mult"));
      } else {
#if defined(STRUMPACK_USE_CUDA)
        // on the GPU, S's samples on the device (FrontHODLRSchurDevice.hpp)
        std::unique_ptr<SchurDeviceBox<scalar_t>> sbox;
        if (h2_gpu_) {
          sbox.reset(new SchurDeviceBox<scalar_t>
                     (F12_, F21_, F11_, f11_inv_time_, f11_inv_calls_));
          Schur.set_device_mult
            ([&](Trans op, int nvec, const scalar_t* X, scalar_t* Y,
                 void* stream) { (*sbox)(op, nvec, X, Y, stream); });
        }
#endif
        Schur.compress(sample_Schur);
#if defined(STRUMPACK_USE_CUDA)
        if (sbox) Schur.set_device_mult({});
#endif
      }
      if (schur_added) Schur.add_to_entries(*F22_);
      step_time_[4] = lap();
      auto extract_F22 =
        [&](VecVec_t& I, VecVec_t& J, std::vector<DenseMW_t>& B,
            bpack::ExtractionMeta& e) {
#if defined(STRUMPACK_PERMUTE_CB)
          for (auto& Ik : I) for (auto& i : Ik) i = this->upd_[CB_iperm_[i]];
          for (auto& Jk : J) for (auto& j : Jk) j = this->upd_[CB_iperm_[j]];
#else
          for (auto& Ik : I) for (auto& i : Ik) i = this->upd_[i];
          for (auto& Jk : J) for (auto& j : Jk) j = this->upd_[j];
#endif
          double t0 = MPI_Wtime();
          element_extraction(A, I, J, B, task_depth, true);
          double t1 = MPI_Wtime();
          step_time_[6] += t1 - t0;
          if (!schur_added) Schur.extract_add_elements(e, B);
          schur_xflops_ += Schur.get_stat("Flop_C_Extract");
          step_time_[7] += MPI_Wtime() - t1;
        };
      TIMER_TIME(TaskType::HSS_COMPRESS, 0, t_f22_compress);
      if (h2_gpu_) {
        auto extract_F22_dist =
          [&](VecVec_t& I, VecVec_t& J, std::vector<DistMW_t>& B,
              bpack::ExtractionMeta& e) {
            auto Bl = local(B);
            extract_F22(I, J, Bl, e);
          };
        // the children's blocks, then S's from its device copy at F22's
        // own indices (the butterfly is over them), each block's rows and
        // columns in order
        auto extract_F22_device =
          [&](VecVec_t& I, VecVec_t& J,
              const std::vector<bpack::SketchTarget>& B, void* stream) {
            const VecVec_t Il(I), Jl(J);
#if defined(STRUMPACK_PERMUTE_CB)
            for (auto& Ik : I) for (auto& i : Ik) i = this->upd_[CB_iperm_[i]];
            for (auto& Jk : J) for (auto& j : Jk) j = this->upd_[CB_iperm_[j]];
#else
            for (auto& Ik : I) for (auto& i : Ik) i = this->upd_[i];
            for (auto& Jk : J) for (auto& j : Jk) j = this->upd_[j];
#endif
            double t0 = MPI_Wtime();
            if (!four_block_extraction_device(A, I, J, B, true, stream))
              return false;
            double t1 = MPI_Wtime();
            step_time_[6] += t1 - t0;
            const std::size_t nk = Il.size();
            std::vector<std::vector<int>> rows(nk), cols(nk);
            for (std::size_t k=0; k<nk; k++) {
              rows[k].resize(Il[k].size());
              std::iota(rows[k].begin(), rows[k].end(), 0);
              cols[k].resize(Jl[k].size());
              std::iota(cols[k].begin(), cols[k].end(), 0);
            }
            if (!schur_added &&
                !Schur.extract_add_elements_device(Il, Jl, B, rows, cols, stream)) {
#if defined(STRUMPACK_USE_CUDA)
              // (no device room for S's partial products) its host blocks,
              // as entries
              std::vector<DenseM_t> Sh(nk);
              std::vector<DenseMW_t> Sw;
              Sw.reserve(nk);
              for (std::size_t k=0; k<nk; k++) {
                Sh[k] = DenseM_t(Il[k].size(), Jl[k].size());
                Sh[k].zero();
                Sw.emplace_back(Sh[k].rows(), Sh[k].cols(), Sh[k].data(),
                                std::max(std::size_t(1), Sh[k].rows()));
              }
              Schur.extract_add_elements(Il, Jl, Sw);
              schur_xflops_ += Schur.get_stat("Flop_C_Extract");
              std::vector<int> ek, ei, ej;
              std::vector<scalar_t> ev;
              for (std::size_t k=0; k<nk; k++)
                for (std::size_t j=0; j<Sh[k].cols(); j++)
                  for (std::size_t i=0; i<Sh[k].rows(); i++) {
                    ek.push_back(int(k));
                    ei.push_back(int(i));
                    ej.push_back(int(j));
                    ev.push_back(Sh[k](i, j));
                  }
              std::vector<void*> dst(nk);
              std::vector<std::int64_t> ld(nk);
              for (std::size_t k=0; k<nk; k++) {
                dst[k] = B[k].p;
                ld[k] = B[k].ld;
              }
              gpu::add_entries(dst, ld, ek, ei, ej, ev,
                               static_cast<cudaStream_t>(stream));
#endif
            }
            step_time_[7] += MPI_Wtime() - t1;
            return true;
          };
        F22_->compress(extract_F22_dist, typename BPM_t::delem_sketch_t(),
                       typename BPM_t::delem_sketch_device_t(),
                       extract_F22_device);
      } else F22_->compress(extract_F22);
      if (schur_added) F22_->clear_entry_addend();
      step_time_[5] = lap();
      for (int q=0; q<16; q++)
        schur_bf_[q] = Schur.get_stat(kSchurBfStats[q]);

      compress_flops_F22();
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::compress_sampling
  (const SpMat_t& A, const Opts_t& opts, int task_depth) {
    const auto dsep = dim_sep();
    const auto dupd = dim_upd();
    auto sample_F11 = [&](Trans op, const DenseM_t& R, DenseM_t& S) {
      TIMER_TIME(TaskType::RANDOM_SAMPLING, 0, t_sampling);
      S.zero();
      { TIMER_TIME(TaskType::FRONT_MULTIPLY_2D, 1, t_fmult);
        A.front_multiply_F11(op, sep_begin_, sep_end_, R, S, 0); }
      TIMER_TIME(TaskType::UUTXR, 1, t_UUtxR);
      if (lchild_) lchild_->sample_CB_to_F11(op, R, S, this, task_depth);
      if (rchild_) rchild_->sample_CB_to_F11(op, R, S, this, task_depth);
    };
    { TIMER_TIME(TaskType::HSS_COMPRESS, 0, t_f11_compress);
      F11_.compress(sample_F11); }
    { TIMER_TIME(TaskType::HSS_FACTOR, 0, t_fact);
      F11_.factor(); }
    compress_flops_F11();
    if (dupd) {
      auto sample_F12 = [&]
        (Trans op, scalar_t a, const DenseM_t& R, scalar_t b, DenseM_t& S) {
        TIMER_TIME(TaskType::RANDOM_SAMPLING, 0, t_sampling);
        DenseM_t lR(R);
        lR.scale(a);
        if (b == scalar_t(0.)) S.zero();
        else S.scale(b);
        { TIMER_TIME(TaskType::FRONT_MULTIPLY_2D, 1, t_fmult);
          A.front_multiply_F12(op, sep_begin_, sep_end_, this->upd_, R, S, 0); }
        TIMER_TIME(TaskType::UUTXR, 1, t_UUtxR);
        if (lchild_) lchild_->sample_CB_to_F12(op, lR, S, this, task_depth);
        if (rchild_) rchild_->sample_CB_to_F12(op, lR, S, this, task_depth);
      };
      auto sample_F21 = [&]
        (Trans op, scalar_t a, const DenseM_t& R, scalar_t b, DenseM_t& S) {
        TIMER_TIME(TaskType::RANDOM_SAMPLING, 0, t_sampling);
        DenseM_t lR(R), lS(S);
        lR.scale(a);
        if (b == scalar_t(0.)) S.zero();
        else S.scale(b);
        { TIMER_TIME(TaskType::FRONT_MULTIPLY_2D, 1, t_fmult);
          A.front_multiply_F21(op, sep_begin_, sep_end_, this->upd_, R, S, 0); }
        TIMER_TIME(TaskType::UUTXR, 1, t_UUtxR);
        if (lchild_) lchild_->sample_CB_to_F21(op, lR, S, this, task_depth);
        if (rchild_) rchild_->sample_CB_to_F21(op, lR, S, this, task_depth);
      };
      { TIMER_TIME(TaskType::LRBF_COMPRESS, 0, t_lrbf_compress);
        F12_.compress(sample_F12);
        F21_.compress(sample_F21, F12_.get_stat("Rank_max")+10); }
      compress_flops_F12_F21();
      long long int invf11_mult_flops = 0;
      auto sample_CB =
        [&](Trans op, const DenseM_t& R, DenseM_t& S) {
          TIMER_TIME(TaskType::RANDOM_SAMPLING, 0, t_sampling);
          TIMER_TIME(TaskType::UUTXR, 1, t_UUtxR);
          TIMER_TIME(TaskType::HSS_SCHUR_PRODUCT, 2, t_sprod);
          DenseM_t F12R(dsep, R.cols()), invF11F12R(dsep, R.cols());
          if (op == Trans::N) {
            F12_.mult(op, R, F12R);
            invf11_mult_flops += F11_.inv_mult(op, F12R, invF11F12R);
            F21_.mult(op, invF11F12R, S);
          } else {
            F21_.mult(op, R, F12R);
            invf11_mult_flops += F11_.inv_mult(op, F12R, invF11F12R);
            F12_.mult(op, invF11F12R, S);
          }
          TIMER_STOP(t_sprod);
          S.scale(-1.);
          compress_flops_Schur(invf11_mult_flops);
          if (lchild_) lchild_->sample_CB_to_F22(op, R, S, this, task_depth);
          if (rchild_) rchild_->sample_CB_to_F22(op, R, S, this, task_depth);
        };
      { TIMER_TIME(TaskType::HSS_COMPRESS, 0, t_f22_compress);
        F22_->compress(sample_CB, std::max(F12_.get_stat("Rank_max"),
                                           F21_.get_stat("Rank_max"))); }
      compress_flops_F22();
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::compress_flops_F11() {
#if defined(STRUMPACK_COUNT_FLOPS)
    long long int f11_fill_flops = F11_.get_stat("Flop_Fill");
    long long int f11_factor_flops = F11_.get_stat("Flop_Factor");
    STRUMPACK_HODLR_F11_FILL_FLOPS(f11_fill_flops);
    STRUMPACK_ULV_FACTOR_FLOPS(f11_factor_flops);
    STRUMPACK_FLOPS(f11_fill_flops + f11_factor_flops);
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::compress_flops_F12_F21() {
#if defined(STRUMPACK_COUNT_FLOPS)
    long long int f12_fill_flops = F12_.get_stat("Flop_Fill");
    long long int f21_fill_flops = F21_.get_stat("Flop_Fill");
    STRUMPACK_HODLR_F12_FILL_FLOPS(f12_fill_flops);
    STRUMPACK_HODLR_F21_FILL_FLOPS(f21_fill_flops);
    STRUMPACK_FLOPS(f12_fill_flops + f21_fill_flops);
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::compress_flops_F22() {
#if defined(STRUMPACK_COUNT_FLOPS)
    long long int f22_fill_flops = F22_->get_stat("Flop_Fill");
    STRUMPACK_HODLR_F22_FILL_FLOPS(f22_fill_flops);
    STRUMPACK_FLOPS(f22_fill_flops);
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::compress_flops_Schur
  (long long int invf11_mult_flops) {
#if defined(STRUMPACK_COUNT_FLOPS)
    long long int f21_mult_flops = F21_.get_stat("Flop_C_Mult"),
      //invf11_mult_flops = F11_.get_stat("Flop_C_Mult"),
      f12_mult_flops = F12_.get_stat("Flop_C_Mult");
    long long int schur_flops = f21_mult_flops + invf11_mult_flops
      + f12_mult_flops; // + S.rows()*S.cols(); // extra scaling?
    STRUMPACK_SCHUR_FLOPS(schur_flops);
    STRUMPACK_FLOPS(schur_flops);
    STRUMPACK_HODLR_F21_MULT_FLOPS(f21_mult_flops);
    STRUMPACK_HODLR_F12_MULT_FLOPS(f12_mult_flops);
    STRUMPACK_HODLR_INVF11_MULT_FLOPS(invf11_mult_flops);
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::extract_CB_sub_matrix
  (const std::vector<std::size_t>& I, const std::vector<std::size_t>& J,
   DenseM_t& B, int task_depth) const {
    TIMER_TIME(TaskType::HSS_EXTRACT_SCHUR, 3, t_ex_schur);
    std::vector<std::size_t> lJ, oJ;
    this->find_upd_indices(J, lJ, oJ);
    auto n = lJ.size();
    if (n == 0) return;
    std::vector<std::size_t> lI, oI;
    this->find_upd_indices(I, lI, oI);
    auto m = lI.size();
    if (m == 0) return;
#if defined(STRUMPACK_PERMUTE_CB)
    if (CB_perm_.size() == std::size_t(dim_upd())) {
      for (auto& i : lI) i = CB_perm_[i];
      for (auto& j : lJ) j = CB_perm_[j];
    }
#endif
    DenseM_t Bloc(m, n);
    CB_extract(lI, lJ, Bloc);
    for (std::size_t j=0; j<n; j++)
      for (std::size_t i=0; i<m; i++)
        B(oI[i], oJ[j]) += Bloc(i, j);
    STRUMPACK_FLOPS((is_complex<scalar_t>()?2:1)*m*n);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::extract_CB_sub_matrix_blocks
  (const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   std::vector<DenseM_t>& Bseq, int task_depth) const {
    if (!dim_upd()) return;
    TIMER_TIME(TaskType::HSS_EXTRACT_SCHUR, 3, t_ex_schur);
    auto nB = I.size();
    std::vector<std::vector<std::size_t>> lI(nB), lJ(nB), oI(nB), oJ(nB);
    std::vector<DenseM_t> Bloc(nB);
    // (the blocks' index and copy loops a thread a block; CB_extract, which
    // calls ButterflyPACK, from this thread)
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t b=0; b<nB; b++) {
      this->find_upd_indices(I[b], lI[b], oI[b]);
      this->find_upd_indices(J[b], lJ[b], oJ[b]);
#if defined(STRUMPACK_PERMUTE_CB)
      if (CB_perm_.size() == std::size_t(dim_upd())) {
        for (auto& li : lI[b]) li = CB_perm_[li];
        for (auto& lj : lJ[b]) lj = CB_perm_[lj];
      }
#endif
      Bloc[b] = DenseM_t(lI[b].size(), lJ[b].size());
    }
    CB_extract(lI, lJ, Bloc);
    for (std::size_t b=0; b<nB; b++)
      Bseq.emplace_back(I[b].size(), J[b].size());
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t b=0; b<nB; b++) {
      Bseq[b].zero();
      for (std::size_t j=0; j<lJ[b].size(); j++)
        for (std::size_t i=0; i<lI[b].size(); i++)
          Bseq[b](oI[b][i], oJ[b][j]) = Bloc[b](i, j);
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::extract_CB_sub_matrix_blocks
  (const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   std::vector<DenseMW_t>& Bseq, int task_depth) const {
    if (!dim_upd()) return;
    TIMER_TIME(TaskType::HSS_EXTRACT_SCHUR, 3, t_ex_schur);
    auto nB = I.size();
    std::vector<std::vector<std::size_t>> lI(nB), lJ(nB), oI(nB), oJ(nB);
    std::vector<DenseM_t> Bloc(nB);
    // (the blocks' index and copy loops a thread a block; CB_extract, which
    // calls ButterflyPACK, from this thread)
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t b=0; b<nB; b++) {
      this->find_upd_indices(I[b], lI[b], oI[b]);
      this->find_upd_indices(J[b], lJ[b], oJ[b]);
#if defined(STRUMPACK_PERMUTE_CB)
      if (CB_perm_.size() == std::size_t(dim_upd())) {
        for (auto& li : lI[b]) li = CB_perm_[li];
        for (auto& lj : lJ[b]) lj = CB_perm_[lj];
      }
#endif
    }
    for (std::size_t b=0; b<nB; b++)
      Bloc[b] = DenseM_t(lI[b].size(), lJ[b].size());
    CB_extract(lI, lJ, Bloc);
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t b=0; b<nB; b++) {
      for (std::size_t j=0; j<lJ[b].size(); j++)
        for (std::size_t i=0; i<lI[b].size(); i++)
          Bseq[b](oI[b][i], oJ[b][j]) += Bloc[b](i, j);
      STRUMPACK_FLOPS((is_complex<scalar_t>()?2:1)*lI[b].size()*lJ[b].size());
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::extract_CB_parts
  (const VecVec_t& I, const VecVec_t& J, const std::vector<int>&,
   std::vector<DenseM_t>& B) const {
    B.clear();
    B.resize(I.size());
    if (!dim_upd()) return;
    TIMER_TIME(TaskType::HSS_EXTRACT_SCHUR, 3, t_ex_schur);
    // (one rank: every part lands here; a thread a block, then those
    // meeting the update set in order)
    const std::size_t nb = I.size();
    VecVec_t li(nb), lj(nb);
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t b=0; b<nb; b++) {
      std::vector<std::size_t> oi, oj;
      this->find_upd_indices(I[b], li[b], oi);
      if (li[b].empty()) continue;
      this->find_upd_indices(J[b], lj[b], oj);
#if defined(STRUMPACK_PERMUTE_CB)
      if (CB_perm_.size() == std::size_t(dim_upd())) {
        for (auto& i : li[b]) i = CB_perm_[i];
        for (auto& j : lj[b]) j = CB_perm_[j];
      }
#endif
    }
    std::vector<std::size_t> of;
    VecVec_t lI, lJ;
    for (std::size_t b=0; b<nb; b++) {
      if (li[b].empty() || lj[b].empty()) continue;
      of.push_back(b);
      lI.push_back(std::move(li[b]));
      lJ.push_back(std::move(lj[b]));
    }
    if (of.empty()) return;
    std::vector<DenseM_t> Bloc(of.size());
    for (std::size_t q=0; q<of.size(); q++)
      Bloc[q] = DenseM_t(lI[q].size(), lJ[q].size());
    CB_extract(lI, lJ, Bloc);
    for (std::size_t q=0; q<of.size(); q++)
      B[of[q]] = std::move(Bloc[q]);
  }

  template<typename scalar_t,typename integer_t> bool
  FrontHODLR<scalar_t,integer_t>::extract_CB_sub_matrix_blocks_into
  (const VecVec_t& I, const VecVec_t& J,
   const std::vector<CBBlockTarget>& targets) const {
    if (!dim_upd()) return true;
    if (!F22_h2_gpu_ || !F22_) return false;
    TIMER_TIME(TaskType::HSS_EXTRACT_SCHUR, 3, t_ex_schur);
    // (as extract_CB_sub_matrix_blocks: each block's rows and columns in
    // the update set, and their places in the parent's block)
    const std::size_t nB = I.size();
    VecVec_t lI(nB), lJ(nB), oI(nB), oJ(nB);
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t b=0; b<nB; b++) {
      this->find_upd_indices(I[b], lI[b], oI[b]);
      if (lI[b].empty()) continue;
      this->find_upd_indices(J[b], lJ[b], oJ[b]);
#if defined(STRUMPACK_PERMUTE_CB)
      if (CB_perm_.size() == std::size_t(dim_upd())) {
        for (auto& li : lI[b]) li = CB_perm_[li];
        for (auto& lj : lJ[b]) lj = CB_perm_[lj];
      }
#endif
    }
    VecVec_t LI, LJ;
    std::vector<bpack::SketchTarget> tg;
    std::vector<std::vector<int>> rows, cols;
    for (std::size_t b=0; b<nB; b++) {
      if (lI[b].empty() || lJ[b].empty()) continue;
      LI.push_back(std::move(lI[b]));
      LJ.push_back(std::move(lJ[b]));
      tg.push_back({targets[b].p, targets[b].ld});
      rows.emplace_back(oI[b].begin(), oI[b].end());
      cols.emplace_back(oJ[b].begin(), oJ[b].end());
    }
    if (LI.empty()) return true;
    return F22_->extract_elements_device(LI, LJ, tg, rows, cols, nullptr);
  }

  template<typename scalar_t,typename integer_t> bool
  FrontHODLR<scalar_t,integer_t>::four_block_extraction_device
  (const SpMat_t& A, const VecVec_t& I, const VecVec_t& J,
   const std::vector<bpack::SketchTarget>& B, bool skip_sparse,
   void* stream) const {
#if defined(STRUMPACK_USE_CUDA)
    // a child holding its contribution block on the host only would send
    // all of its entries as adds: the host's blocks are asked for instead
    for (auto* ch : {lchild_.get(), rchild_.get()})
      if (ch && !ch->has_device_CB()) return false;
    const std::size_t nk = I.size();
    std::vector<CBBlockTarget> tg(nk);
    for (std::size_t k=0; k<nk; k++) tg[k] = {B[k].p, B[k].ld};
    // the host's part as entries (k, i, j, value), added on the device at
    // the end: the sparse matrix's nonzeros, and a child that could not add
    // its blocks there (its device extraction declined) by its host copy
    std::vector<int> ek, ei, ej;
    std::vector<scalar_t> ev;
    {
      TIMER_TIME(TaskType::GET_SUBMATRIX_2D, 2, t_getsub);
      for (auto* ch : {lchild_.get(), rchild_.get()}) {
        if (!ch || ch->extract_CB_sub_matrix_blocks_into(I, J, tg)) continue;
        std::vector<DenseM_t> Bh;
        ch->extract_CB_sub_matrix_blocks(I, J, Bh, 0);
        for (std::size_t k=0; k<nk; k++)
          for (std::size_t j=0; j<Bh[k].cols(); j++)
            for (std::size_t i=0; i<Bh[k].rows(); i++)
              if (Bh[k](i, j) != scalar_t(0)) {
                ek.push_back(int(k));
                ei.push_back(int(i));
                ej.push_back(int(j));
                ev.push_back(Bh[k](i, j));
              }
      }
    }
    if (!skip_sparse) {
      TIMER_TIME(TaskType::EXTRACT_SEP_2D, 2, t_ex_sep);
      std::vector<std::vector<Triplet<scalar_t,int>>> nz(nk);
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
      for (std::size_t k=0; k<nk; k++)
        A.extract_separator_nonzeros(sep_end_, I[k], J[k], nz[k]);
      for (std::size_t k=0; k<nk; k++)
        for (const auto& t : nz[k]) {
          ek.push_back(int(k));
          ei.push_back(t.r);
          ej.push_back(t.c);
          ev.push_back(t.v);
        }
    }
    if (!ek.empty()) {
      std::vector<void*> dst(nk);
      std::vector<std::int64_t> ld(nk);
      for (std::size_t k=0; k<nk; k++) {
        dst[k] = B[k].p;
        ld[k] = B[k].ld;
      }
      gpu::add_entries(dst, ld, ek, ei, ej, ev,
                       static_cast<cudaStream_t>(stream));
    }
    return true;
#else
    return false;
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::forward_multifrontal_solve
  (DenseM_t& b, DenseM_t* work, int etree_level, int task_depth) const {
    DenseMW_t bupd(dim_upd(), b.cols(), work[0], 0, 0);
    bupd.zero();
    if (lchild_) {
      lchild_->forward_multifrontal_solve
        (b, work+1, etree_level+1, task_depth);
      DenseMW_t CBch(lchild_->dim_upd(), b.cols(), work[1], 0, 0);
      lchild_->extend_add_b(b, bupd, CBch, this);
    }
    if (rchild_) {
      rchild_->forward_multifrontal_solve
        (b, work+1, etree_level+1, task_depth);
      DenseMW_t CBch(rchild_->dim_upd(), b.cols(), work[1], 0, 0);
      rchild_->extend_add_b(b, bupd, CBch, this);
    }
    if (dim_sep()) {
      DenseMW_t bloc(dim_sep(), b.cols(), b, this->sep_begin_, 0);
      DenseM_t rhs(bloc);
#if defined(STRUMPACK_COUNT_FLOPS)
      long long int solve_flops = F11_.solve(rhs, bloc);
      STRUMPACK_FLOPS(solve_flops);
#else
      F11_.solve(rhs, bloc);
#endif
      if (dim_upd()) {
        DenseM_t tmp(bupd.rows(), bupd.cols());
        F21_.mult(Trans::N, bloc, tmp);
#if defined(STRUMPACK_PERMUTE_CB)
        DenseM_t ptmp(tmp.rows(), tmp.cols());
        for (std::size_t r=0; r<tmp.rows(); r++)
          for (std::size_t c=0; c<tmp.cols(); c++)
            ptmp(r, c) = tmp(CB_perm_[r], c);
        bupd.scaled_add(scalar_t(-1.), ptmp);
#else
        bupd.scaled_add(scalar_t(-1.), tmp);
#endif
        STRUMPACK_FLOPS(F21_.get_stat("Flop_C_Mult") +
                        2*bupd.rows()*bupd.cols());
      }
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::backward_multifrontal_solve
  (DenseM_t& y, DenseM_t* work, int etree_level, int task_depth) const {
    DenseMW_t yupd(dim_upd(), y.cols(), work[0], 0, 0);
    if (dim_sep() && dim_upd()) {
      DenseM_t tmp(dim_sep(), y.cols()), tmp2(dim_sep(), y.cols());
#if defined(STRUMPACK_PERMUTE_CB)
      DenseM_t pyupd(yupd.rows(), yupd.cols());
      for (std::size_t r=0; r<yupd.rows(); r++)
        for (std::size_t c=0; c<yupd.cols(); c++)
          pyupd(r, c) = yupd(CB_iperm_[r], c);
      F12_.mult(Trans::N, pyupd, tmp);
#else
      F12_.mult(Trans::N, yupd, tmp);
#endif
#if defined(STRUMPACK_COUNT_FLOPS)
      long long int solve_flops = F11_.solve(tmp, tmp2);
#else
      F11_.solve(tmp, tmp2);
#endif
      DenseMW_t yloc(dim_sep(), y.cols(), y, this->sep_begin_, 0);
      yloc.scaled_add(scalar_t(-1.), tmp2);
      STRUMPACK_FLOPS(F12_.get_stat("Flop_C_Mult") +
                      solve_flops + 2*yloc.rows()*yloc.cols());
    }
    // this->bwd_solve_phase2(y, yupd, work, etree_level, task_depth);
    if (lchild_) {
      DenseMW_t CB(lchild_->dim_upd(), y.cols(), work[1], 0, 0);
      lchild_->extract_b(y, yupd, CB, this);
      lchild_->backward_multifrontal_solve
        (y, work+1, etree_level+1, task_depth);
    }
    if (rchild_) {
      DenseMW_t CB(rchild_->dim_upd(), y.cols(), work[1], 0, 0);
      rchild_->extract_b(y, yupd, CB, this);
      rchild_->backward_multifrontal_solve
        (y, work+1, etree_level+1, task_depth);
    }
  }

  template<typename scalar_t,typename integer_t> integer_t
  FrontHODLR<scalar_t,integer_t>::front_rank(int task_depth) const {
    return std::max(F11_.get_stat("Rank_max"),
                    std::max(F12_.get_stat("Rank_max"),
                             F21_.get_stat("Rank_max")));
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::print_rank_statistics
  (std::ostream &out) const {
    if (lchild_) lchild_->print_rank_statistics(out);
    if (rchild_) rchild_->print_rank_statistics(out);
    out << "# BPACKMatrix rank info .... TODO" << std::endl;
    // _H.print_info(out);
  }

  template<typename scalar_t,typename integer_t> long long
  FrontHODLR<scalar_t,integer_t>::node_factor_nonzeros() const {
    return (F11_.get_stat("Mem_Fill") + F11_.get_stat("Mem_Factor")
            + F12_.get_stat("Mem_Fill") + F21_.get_stat("Mem_Fill"))
      * 1.0e6 / sizeof(scalar_t);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::draw_node
  (std::ostream& of, bool is_root) const {
    std::cout << "TODO draw" << std::endl;
    // if (is_root) _H.draw(of, sep_begin_, sep_begin_);
    // else _H.child(0)->draw(of, sep_begin_, sep_begin_);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLR<scalar_t,integer_t>::partition
  (const Opts_t& opts, const SpMat_t& A, SepEntries<integer_t> sorder,
   bool is_root, int task_depth) {
    auto g = A.extract_graph
      (opts.separator_ordering_level(), sep_begin_, sep_end_);
    sep_tree_ = g.recursive_bisection
      (bpack_options(opts).leaf_size(), 0,
       sorder+sep_begin_, nullptr, 0, 0, dim_sep());
    std::vector<integer_t> siorder(dim_sep());
    for (integer_t i=sep_begin_; i<sep_end_; i++)
      siorder[sorder[i]] = i - sep_begin_;
    for (integer_t i=sep_begin_; i<sep_end_; i++)
      sorder[i] += sep_begin_;
  }

  // explicit template instantiations
  template class FrontHODLR<float,int>;
  template class FrontHODLR<double,int>;
  template class FrontHODLR<std::complex<float>,int>;
  template class FrontHODLR<std::complex<double>,int>;

  template class FrontHODLR<float,long int>;
  template class FrontHODLR<double,long int>;
  template class FrontHODLR<std::complex<float>,long int>;
  template class FrontHODLR<std::complex<double>,long int>;

  template class FrontHODLR<float,long long int>;
  template class FrontHODLR<double,long long int>;
  template class FrontHODLR<std::complex<float>,long long int>;
  template class FrontHODLR<std::complex<double>,long long int>;

} // end namespace strumpack
