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

#include <mutex>
#include <array>

#include "FrontDense.hpp"
#include "misc/PivotReplacement.hpp"
#if defined(STRUMPACK_USE_MPI)
#include "ExtendAdd.hpp"
#include "FrontMPI.hpp"
#include "FrontBLRMPI.hpp"
#endif

namespace strumpack {

  template<typename scalar_t,typename integer_t>
  FrontDense<scalar_t,integer_t>::FrontDense
  (integer_t sep, integer_t sep_begin, integer_t sep_end,
   std::vector<integer_t>& upd)
    : F_t(nullptr, nullptr, sep, sep_begin, sep_end, upd) {}

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::release_work_memory
  (VectorPool<scalar_t>& workspace) {
    workspace.restore(CBstorage_);
    F22_.clear();
  }

  template<typename scalar_t,typename integer_t> scalar_t*
  FrontDense<scalar_t,integer_t>::get_device_F22(scalar_t* dF22) {
#if defined(STRUMPACK_USE_GPU)
    gpu::copy_host_to_device(dF22, F22_);
#endif
    return dF22;
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontDense<scalar_t,integer_t>::matrix_inertia
  (const DenseM_t& F, integer_t& neg, integer_t& zero, integer_t& pos) const {
    using real_t = typename RealType<scalar_t>::value_type;
    for (std::size_t i=0; i<F.rows(); i++) {
      if (piv_[i] != int(i+1)) return ReturnCode::INACCURATE_INERTIA;
      // the sign of the pivot is what the inertia is made of; std::abs would
      // make every one of them non-negative
      real_t Fii = std::real(F(i, i));
      if (Fii > real_t(0.)) pos++;
      else if (Fii < real_t(0.)) neg++;
      else if (Fii == real_t(0.)) zero++;
      else std::cerr << "F(" << i << "," << i << ")=" << F(i,i) << std::endl;
    }
    return ReturnCode::SUCCESS;
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontDense<scalar_t,integer_t>::node_inertia
  (integer_t& neg, integer_t& zero, integer_t& pos) const {
    return matrix_inertia(F11_, neg, zero, pos);
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontDense<scalar_t,integer_t>::node_subnormals
  (std::size_t& ns, std::size_t& nz) const {
    auto dns = F11_.subnormals() + F12_.subnormals() + F21_.subnormals();
    auto dnz = F11_.zeros() + F12_.zeros() + F21_.zeros();
    // if (dns || dnz)
    //   std::cout << "DENSE front ds= " << this->dim_sep()
    //             << " du= " << this->dim_upd()
    //             << " subnormals= " << dns
    //             << " zeros= " << dnz << std::endl;
    ns += dns;
    nz += dnz;
    return ReturnCode::SUCCESS;
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontDense<scalar_t,integer_t>::node_pivot_growth
  (scalar_t& pgL, scalar_t& pgU) const {
    for (std::size_t i=0; i<F11_.rows(); i++)
      pgU = std::max(std::abs(pgU), std::abs(F11_(i, i)));
    pgL = std::max(std::abs(pgL), std::abs(scalar_t(1.)));
    return ReturnCode::SUCCESS;
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::extend_add_to_dense
  (DenseM_t& paF11, DenseM_t& paF12, DenseM_t& paF21, DenseM_t& paF22,
   const F_t* p, int task_depth) {
    VectorPool<scalar_t> workspace;
    extend_add_to_dense(paF11, paF12, paF21, paF22, p, workspace, task_depth);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::extend_add_to_dense
  (DenseM_t& paF11, DenseM_t& paF12, DenseM_t& paF21, DenseM_t& paF22,
   const F_t* p, VectorPool<scalar_t>& workspace, int task_depth) {
    this->extend_add(paF11, paF12, paF21, paF22, F22_, p);
    release_work_memory(workspace);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::extend_add_to_blr
  (BLRM_t& paF11, BLRM_t& paF12, BLRM_t& paF21, BLRM_t& paF22,
   const F_t* p, VectorPool<scalar_t>& workspace,
   int task_depth, const Opts_t& opts) {
    // extend_add from Dense to seq. BLR
    const std::size_t pdsep = paF11.rows();
    const std::size_t dupd = dim_upd();
    std::size_t upd2sep;
    auto I = this->upd_to_parent(p, upd2sep);
#if defined(STRUMPACK_USE_OPENMP_TASKLOOP)
#pragma omp taskloop default(shared) grainsize(64)      \
  if(task_depth < params::task_recursion_cutoff_level)
#endif
    for (std::size_t c=0; c<dupd; c++) {
      auto pc = I[c];
      if (pc < pdsep) {
        for (std::size_t r=0; r<upd2sep; r++)
          paF11(I[r],pc) += F22_(r,c);
        for (std::size_t r=upd2sep; r<dupd; r++)
          paF21(I[r]-pdsep,pc) += F22_(r,c);
      } else {
        for (std::size_t r=0; r<upd2sep; r++)
          paF12(I[r],pc-pdsep) += F22_(r, c);
        for (std::size_t r=upd2sep; r<dupd; r++)
          paF22(I[r]-pdsep,pc-pdsep) += F22_(r,c);
      }
    }
    STRUMPACK_FLOPS((is_complex<scalar_t>()?2:1) * dupd * dupd);
    STRUMPACK_FULL_RANK_FLOPS((is_complex<scalar_t>()?2:1) * dupd * dupd);
    release_work_memory(workspace);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::extend_add_to_blr_col
  (BLRM_t& paF11, BLRM_t& paF12, BLRM_t& paF21, BLRM_t& paF22,
   const F_t* p, integer_t begin_col, integer_t end_col, int task_depth,
   const Opts_t& opts) {
    // extend_add from Dense to seq. BLR
    const std::size_t pdsep = paF11.rows();
    const std::size_t dupd = dim_upd();
    std::size_t upd2sep;
    auto I = this->upd_to_parent(p, upd2sep);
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
          paF11(I[r],pc) += F22_(r,c);
        for (std::size_t r=upd2sep; r<dupd; r++)
          paF21(I[r]-pdsep,pc) += F22_(r,c);
      } else {
        for (std::size_t r=0; r<upd2sep; r++)
          paF12(I[r],pc-pdsep) += F22_(r, c);
        for (std::size_t r=upd2sep; r<dupd; r++)
          paF22(I[r]-pdsep,pc-pdsep) += F22_(r,c);
      }
    }
    STRUMPACK_FLOPS((is_complex<scalar_t>()?2:1) * dupd * dupd);
    STRUMPACK_FULL_RANK_FLOPS((is_complex<scalar_t>()?2:1) * dupd * dupd);
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontDense<scalar_t,integer_t>::factor
  (const SpMat_t& A, const Opts_t& opts, VectorPool<scalar_t>& workspace,
   int etree_level, int task_depth) {
    ReturnCode e1, e2;
    if (task_depth == 0) {
#pragma omp parallel if(!omp_in_parallel()) default(shared)
#pragma omp single nowait
      {
        e1 = factor_phase1(A, opts, workspace, etree_level, task_depth+1);
        e2 = factor_phase2(A, opts, etree_level, task_depth);
      }
    } else {
      e1 = factor_phase1(A, opts, workspace, etree_level, task_depth);
      e2 = factor_phase2(A, opts, etree_level, task_depth);
    }
    return (e1 == ReturnCode::SUCCESS) ? e2 : e1;
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontDense<scalar_t,integer_t>::factor_phase1
  (const SpMat_t& A, const Opts_t& opts, VectorPool<scalar_t>& workspace,
   int etree_level, int task_depth) {
    ReturnCode el = ReturnCode::SUCCESS, er = ReturnCode::SUCCESS;
    if (opts.use_openmp_tree() &&
        task_depth < params::task_recursion_cutoff_level) {
      if (lchild_)
#pragma omp task default(shared)                                        \
  final(task_depth >= params::task_recursion_cutoff_level-1) mergeable
        el = lchild_->factor(A, opts, workspace, etree_level+1, task_depth+1);
      if (rchild_)
#pragma omp task default(shared)                                        \
  final(task_depth >= params::task_recursion_cutoff_level-1) mergeable
        er = rchild_->factor(A, opts, workspace, etree_level+1, task_depth+1);
#pragma omp taskwait
    } else {
      if (lchild_)
        el = lchild_->factor(A, opts, workspace, etree_level+1, task_depth);
      if (rchild_)
        er = rchild_->factor(A, opts, workspace, etree_level+1, task_depth);
    }
    ReturnCode err_code = (el == ReturnCode::SUCCESS) ? er : el;
    // TODO can we allocate the memory in one go??
    const auto dsep = dim_sep();
    const auto dupd = dim_upd();
    F11_ = DenseM_t(dsep, dsep); F11_.zero();
    F12_ = DenseM_t(dsep, dupd); F12_.zero();
    F21_ = DenseM_t(dupd, dsep); F21_.zero();
    A.extract_front
      (F11_, F12_, F21_, this->sep_begin_, this->sep_end_,
       this->upd_, task_depth);
    if (dupd) {
      CBstorage_ = workspace.get(std::size_t(dupd)*dupd);
      F22_ = DenseMW_t(dupd, dupd, CBstorage_.data(), dupd);
      F22_.zero();
    }
    if (lchild_)
      lchild_->extend_add_to_dense
        (F11_, F12_, F21_, F22_, this, workspace, task_depth);
    if (rchild_)
      rchild_->extend_add_to_dense
        (F11_, F12_, F21_, F22_, this, workspace, task_depth);
    if (etree_level == 0 && opts.write_root_front()) F11_.write("Froot");
    return err_code;
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontDense<scalar_t,integer_t>::factor_phase2
  (const SpMat_t& A, const Opts_t& opts,
   int etree_level, int task_depth) {
    ReturnCode err_code = ReturnCode::SUCCESS;
    if (this->schur_root_) return err_code;
    if (dim_sep()) {
      if (F11_.LU(piv_, task_depth))
        err_code = ReturnCode::ZERO_PIVOT;
      if (opts.replace_tiny_pivots()) {
        auto thresh = opts.pivot_threshold();
        long long nrep = 0;
        for (std::size_t i=0; i<F11_.rows(); i++) {
          auto a = std::abs(F11_(i,i));
          if (a < thresh) {
            F11_(i,i) = pivot_at_threshold(F11_(i,i), a, thresh);
            nrep++;
          }
        }
        add_replaced_pivots(nrep);
      }
      if (dim_upd()) {
        F12_.laswp(piv_, true);
        trsm(Side::L, UpLo::L, Trans::N, Diag::U,
             scalar_t(1.), F11_, F12_, task_depth);
        trsm(Side::R, UpLo::U, Trans::N, Diag::N,
             scalar_t(1.), F11_, F21_, task_depth);
        gemm(Trans::N, Trans::N, scalar_t(-1.), F21_, F12_,
             scalar_t(1.), F22_, task_depth);
      }
    }
    STRUMPACK_FULL_RANK_FLOPS
      (LU_flops(F11_) +
       gemm_flops(Trans::N, Trans::N, scalar_t(-1.), F21_, F12_, scalar_t(1.)) +
       trsm_flops(Side::L, scalar_t(1.), F11_, F12_) +
       trsm_flops(Side::R, scalar_t(1.), F11_, F21_));
    // the Schur update has read them: only the solve does now
    const double ctol = bitcomp_tol(opts, etree_level);
    if (ctol > 0 && dim_sep() && dim_upd()) {
      cF12_ = BitcompPanel<scalar_t>(F12_, ctol);
      cF21_ = BitcompPanel<scalar_t>(F21_, ctol);
      F12_ = DenseM_t();
      F21_ = DenseM_t();
    }
    return err_code;
  }

  template<typename scalar_t,typename integer_t> double
  FrontDense<scalar_t,integer_t>::bitcomp_tol
  (const Opts_t& opts, int etree_level) {
    // Bitcomp compresses the DENSE fronts, the ones sitting below the
    // compressed ones, so which hierarchical format compresses the large
    // fronts does not matter: both families offer it, as
    // --h2_compress_factors and --hodlr_compress_factors, and each reads
    // its own BPACKOptions -- so the tolerance below must follow that
    // family's rel_tol, not always the H2 one.
    const auto comp = opts.compression();
    const bool h2 = comp == CompressionType::H2;
    if (!h2 && comp != CompressionType::HODLR) return 0.;
    const auto& bopts = h2 ? opts.H2_options() : opts.HODLR_options();
    const int c = bopts.H2_compress_factors();
    if (c != 1 && c != 2) return 0.;
    if (!BitcompPanel<scalar_t>::available()) {
      static std::once_flag warned;
      std::call_once(warned, [&]() {
        int rank = 0;
#if defined(STRUMPACK_USE_MPI)
        int init = 0;
        MPI_Initialized(&init);
        if (init) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
        if (!rank)
          std::cerr << "# WARNING: --" << (h2 ? "h2" : "hodlr")
                    << "_compress_factors " << c
                    << ": STRUMPACK was built without Bitcomp, the dense"
                    << " fronts stay uncompressed" << std::endl;
      });
      return 0.;
    }
    return 0.2 * bopts.rel_tol() / (etree_level + 1);
  }

  template<typename scalar_t,typename integer_t> long long
  FrontDense<scalar_t,integer_t>::node_factor_nonzeros() const {
    if (!cF12_.active() && !cF21_.active())
      return F_t::node_factor_nonzeros();
    // F11 and the compressed bytes, as entries
    const long long dsep = dim_sep(), s = sizeof(scalar_t);
    return dsep * dsep + (cF12_.memory() + cF21_.memory() + s - 1) / s;
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::fwd_solve_phase2
  (DenseM_t& b, DenseM_t& bupd, int etree_level, int task_depth) const {
    if (dim_sep()) {
      DenseMW_t bloc(dim_sep(), b.cols(), b, this->sep_begin_, 0);
      bloc.laswp(piv_, true);
      if (b.cols() == 1) {
        trsv(UpLo::L, Trans::N, Diag::U, F11_, bloc, task_depth);
        if (dim_upd()) {
          if (cF21_.active()) cF21_.mult_sub(bloc, bupd);
          else gemv(Trans::N, scalar_t(-1.), F21_, bloc,
                    scalar_t(1.), bupd, task_depth);
        }
      } else {
        trsm(Side::L, UpLo::L, Trans::N, Diag::U,
             scalar_t(1.), F11_, bloc, task_depth);
        if (dim_upd()) {
          if (cF21_.active()) cF21_.mult_sub(bloc, bupd);
          else gemm(Trans::N, Trans::N, scalar_t(-1.), F21_, bloc,
                    scalar_t(1.), bupd, task_depth);
        }
      }
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::bwd_solve_phase1
  (DenseM_t& y, DenseM_t& yupd, int etree_level, int task_depth) const {
    if (dim_sep()) {
      DenseMW_t yloc(dim_sep(), y.cols(), y, this->sep_begin_, 0);
      if (y.cols() == 1) {
        if (dim_upd()) {
          if (cF12_.active()) cF12_.mult_sub(yupd, yloc);
          else gemv(Trans::N, scalar_t(-1.), F12_, yupd,
                    scalar_t(1.), yloc, task_depth);
        }
        trsv(UpLo::U, Trans::N, Diag::N, F11_, yloc, task_depth);
      } else {
        if (dim_upd()) {
          if (cF12_.active()) cF12_.mult_sub(yupd, yloc);
          else gemm(Trans::N, Trans::N, scalar_t(-1.), F12_, yupd,
                    scalar_t(1.), yloc, task_depth);
        }
        trsm(Side::L, UpLo::U, Trans::N, Diag::N, scalar_t(1.),
             F11_, yloc, task_depth);
      }
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::extract_CB_sub_matrix
  (const std::vector<std::size_t>& I, const std::vector<std::size_t>& J,
   DenseM_t& B, int task_depth) const {
    dense_CB_extract(*this, F22_, I, J, B);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::extract_CB_sub_matrix_blocks
  (const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   std::vector<DenseM_t>& Bseq, int task_depth) const {
    // (as Front's: block i into Bseq[i], new blocks appended)
    std::vector<DenseM_t*> B(I.size());
    for (std::size_t i=0; i<I.size(); i++)
      Bseq.emplace_back(I[i].size(), J[i].size());
    for (std::size_t i=0; i<I.size(); i++) B[i] = &Bseq[i];
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t i=0; i<I.size(); i++) B[i]->zero();
    dense_CB_extract_blocks(*this, F22_, I, J, B);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::extract_CB_sub_matrix_blocks
  (const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   std::vector<DenseMW_t>& Bseq, int task_depth) const {
    std::vector<DenseM_t*> B(I.size());
    for (std::size_t i=0; i<I.size(); i++) B[i] = &Bseq[i];
    dense_CB_extract_blocks(*this, F22_, I, J, B);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::sample_CB
  (const Opts_t& opts, const DenseM_t& R, DenseM_t& Sr,
   DenseM_t& Sc, F_t* pa, int task_depth) {
    dense_CB_sample(*this, F22_, R, Sr, Sc, pa, task_depth);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::sample_CB
  (Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa, int task_depth) const {
    dense_CB_sample(*this, F22_, op, R, S, pa, task_depth);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::sample_CB_to_F11
  (Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa, int task_depth) const {
    dense_CB_sample_to_F11(*this, F22_, op, R, S, pa, task_depth);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::sample_CB_to_F12
  (Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa, int task_depth) const {
    dense_CB_sample_to_F12(*this, F22_, op, R, S, pa, task_depth);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::sample_CB_to_F21
  (Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa, int task_depth) const {
    dense_CB_sample_to_F21(*this, F22_, op, R, S, pa, task_depth);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::sample_CB_to_F22
  (Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa, int task_depth) const {
    dense_CB_sample_to_F22(*this, F22_, op, R, S, pa, task_depth);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::dense_CB_extract
  (const F_t& f, const DenseM_t& CB, const std::vector<std::size_t>& I,
   const std::vector<std::size_t>& J, DenseM_t& B) {
    std::vector<std::size_t> lJ, oJ;
    f.find_upd_indices(J, lJ, oJ);
    if (lJ.empty()) return;
    std::vector<std::size_t> lI, oI;
    f.find_upd_indices(I, lI, oI);
    if (lI.empty()) return;
    for (std::size_t j=0; j<lJ.size(); j++)
      for (std::size_t i=0; i<lI.size(); i++)
        B(oI[i], oJ[j]) += CB(lI[i], lJ[j]);
    STRUMPACK_FLOPS((is_complex<scalar_t>() ? 2 : 1) * lJ.size() * lI.size());
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::dense_CB_extract_blocks
  (const F_t& f, const DenseM_t& CB,
   const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   const std::vector<DenseM_t*>& B) {
    // the blocks' positions in the update set, then a range of a block's
    // columns a thread, about 2^16 entries (a thread a block waited on the
    // largest)
    const std::size_t nk = I.size();
    std::vector<std::vector<std::size_t>> lI(nk), oI(nk), lJ(nk), oJ(nk);
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t k=0; k<nk; k++) {
      f.find_upd_indices(J[k], lJ[k], oJ[k]);
      if (!lJ[k].empty()) f.find_upd_indices(I[k], lI[k], oI[k]);
    }
    std::vector<std::array<std::size_t,3>> items;
    for (std::size_t k=0; k<nk; k++) {
      const std::size_t m = lI[k].size(), n = lJ[k].size();
      if (!m || !n) continue;
      const std::size_t w = std::max(std::size_t(1), (std::size_t(1) << 16) / m);
      for (std::size_t c=0; c<n; c+=w) items.push_back({k, c, std::min(n, c+w)});
      STRUMPACK_FLOPS((is_complex<scalar_t>() ? 2 : 1) * m * n);
    }
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t t=0; t<items.size(); t++) {
      const auto k = items[t][0];
      auto& Bk = *B[k];
      const auto& li = lI[k];
      const auto& oi = oI[k];
      for (std::size_t j=items[t][1]; j<items[t][2]; j++)
        for (std::size_t i=0; i<li.size(); i++)
          Bk(oi[i], oJ[k][j]) += CB(li[i], lJ[k][j]);
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::dense_CB_sample
  (const F_t& f, const DenseM_t& CB, const DenseM_t& R, DenseM_t& Sr,
   DenseM_t& Sc, const F_t* pa, int task_depth) {
    auto I = f.upd_to_parent(pa);
    auto cR = R.extract_rows(I);
    DenseM_t cS(f.dim_upd(), R.cols());
    TIMER_TIME(TaskType::F22_MULT, 1, t_f22mult);
    gemm(Trans::N, Trans::N, scalar_t(1.), CB, cR,
         scalar_t(0.), cS, task_depth);
    TIMER_STOP(t_f22mult);
    Sr.scatter_rows_add(I, cS, task_depth);
    TIMER_TIME(TaskType::F22_MULT, 1, t_f22mult2);
    gemm(Trans::C, Trans::N, scalar_t(1.), CB, cR,
         scalar_t(0.), cS, task_depth);
    TIMER_STOP(t_f22mult2);
    Sc.scatter_rows_add(I, cS, task_depth);
    STRUMPACK_CB_SAMPLE_FLOPS
      (gemm_flops(Trans::N, Trans::N, scalar_t(1.), CB, cR, scalar_t(0.)) +
       gemm_flops(Trans::C, Trans::N, scalar_t(1.), CB, cR, scalar_t(0.)) +
       cS.rows()*cS.cols()*2); // for the skinny-extend add
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::dense_CB_sample
  (const F_t& f, const DenseM_t& CB, Trans op, const DenseM_t& R,
   DenseM_t& S, const F_t* pa, int task_depth) {
    auto I = f.upd_to_parent(pa);
    auto cR = R.extract_rows(I);
    DenseM_t cS(f.dim_upd(), R.cols());
    TIMER_TIME(TaskType::F22_MULT, 1, t_f22mult);
    gemm(op, Trans::N, scalar_t(1.), CB, cR,
         scalar_t(0.), cS, task_depth);
    TIMER_STOP(t_f22mult);
    S.scatter_rows_add(I, cS, task_depth);
    STRUMPACK_CB_SAMPLE_FLOPS
      (gemm_flops(op, Trans::N, scalar_t(1.), CB, cR, scalar_t(0.)) +
       cS.rows()*cS.cols()); // for the skinny-extend add
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::dense_CB_sample_to_F11
  (const F_t& f, const DenseM_t& CB, Trans op, const DenseM_t& R,
   DenseM_t& S, const F_t* pa, int task_depth) {
    const std::size_t dupd = f.dim_upd();
    if (!dupd) return;
    std::size_t u2s;
    auto Ir = f.upd_to_parent(pa, u2s);
    auto Rcols = R.cols();
    DenseM_t cR(u2s, Rcols);
    for (std::size_t c=0; c<Rcols; c++)
      for (std::size_t r=0; r<u2s; r++)
        cR(r,c) = R(Ir[r],c);
    DenseM_t cS(u2s, Rcols);
    DenseMW_t CB11(u2s, u2s, const_cast<DenseM_t&>(CB), 0, 0);
    gemm(op, Trans::N, scalar_t(1.), CB11, cR, scalar_t(0.), cS, task_depth);
    for (std::size_t c=0; c<Rcols; c++)
      for (std::size_t r=0; r<u2s; r++)
        S(Ir[r],c) += cS(r,c);
    STRUMPACK_CB_SAMPLE_FLOPS(u2s*Rcols);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::dense_CB_sample_to_F12
  (const F_t& f, const DenseM_t& CB, Trans op, const DenseM_t& R,
   DenseM_t& S, const F_t* pa, int task_depth) {
    const std::size_t dupd = f.dim_upd();
    if (!dupd) return;
    std::size_t u2s;
    auto Ir = f.upd_to_parent(pa, u2s);
    auto pds = pa->dim_sep();
    auto Rcols = R.cols();
    DenseMW_t CB12(u2s, dupd-u2s, const_cast<DenseM_t&>(CB), 0, u2s);
    if (op == Trans::N) {
      DenseM_t cR(dupd-u2s, Rcols);
      for (std::size_t c=0; c<Rcols; c++)
        for (std::size_t r=u2s; r<dupd; r++)
          cR(r-u2s,c) = R(Ir[r]-pds,c);
      DenseM_t cS(u2s, Rcols);
      gemm(op, Trans::N, scalar_t(1.), CB12, cR, scalar_t(0.), cS, task_depth);
      for (std::size_t c=0; c<Rcols; c++)
        for (std::size_t r=0; r<u2s; r++)
          S(Ir[r],c) += cS(r,c);
      STRUMPACK_CB_SAMPLE_FLOPS(u2s*Rcols);
    } else {
      DenseM_t cR(u2s, Rcols);
      for (std::size_t c=0; c<Rcols; c++)
        for (std::size_t r=0; r<u2s; r++)
          cR(r,c) = R(Ir[r],c);
      DenseM_t cS(dupd-u2s, Rcols);
      gemm(op, Trans::N, scalar_t(1.), CB12, cR, scalar_t(0.), cS, task_depth);
      for (std::size_t c=0; c<Rcols; c++)
        for (std::size_t r=u2s; r<dupd; r++)
          S(Ir[r]-pds,c) += cS(r-u2s,c);
      STRUMPACK_CB_SAMPLE_FLOPS((dupd-u2s)*Rcols);
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::dense_CB_sample_to_F21
  (const F_t& f, const DenseM_t& CB, Trans op, const DenseM_t& R,
   DenseM_t& S, const F_t* pa, int task_depth) {
    const std::size_t dupd = f.dim_upd();
    if (!dupd) return;
    std::size_t u2s;
    auto Ir = f.upd_to_parent(pa, u2s);
    auto Rcols = R.cols();
    auto pds = pa->dim_sep();
    DenseMW_t CB21(dupd-u2s, u2s, const_cast<DenseM_t&>(CB), u2s, 0);
    if (op == Trans::N) {
      DenseM_t cR(u2s, Rcols);
      for (std::size_t c=0; c<Rcols; c++)
        for (std::size_t r=0; r<u2s; r++)
          cR(r,c) = R(Ir[r],c);
      DenseM_t cS(dupd-u2s, Rcols);
      gemm(op, Trans::N, scalar_t(1.), CB21, cR, scalar_t(0.), cS, task_depth);
      for (std::size_t c=0; c<Rcols; c++)
        for (std::size_t r=u2s; r<dupd; r++)
          S(Ir[r]-pds,c) += cS(r-u2s,c);
      STRUMPACK_CB_SAMPLE_FLOPS((dupd-u2s)*Rcols);
    } else {
      DenseM_t cR(dupd-u2s, Rcols);
      for (std::size_t c=0; c<Rcols; c++)
        for (std::size_t r=u2s; r<dupd; r++)
          cR(r-u2s,c) = R(Ir[r]-pds,c);
      DenseM_t cS(u2s, Rcols);
      gemm(op, Trans::N, scalar_t(1.), CB21, cR, scalar_t(0.), cS, task_depth);
      for (std::size_t c=0; c<Rcols; c++)
        for (std::size_t r=0; r<u2s; r++)
          S(Ir[r],c) += cS(r,c);
      STRUMPACK_CB_SAMPLE_FLOPS(u2s*Rcols);
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::dense_CB_sample_to_F22
  (const F_t& f, const DenseM_t& CB, Trans op, const DenseM_t& R,
   DenseM_t& S, const F_t* pa, int task_depth) {
    const std::size_t dupd = f.dim_upd();
    if (!dupd) return;
    std::size_t u2s;
    auto Ir = f.upd_to_parent(pa, u2s);
    auto pds = pa->dim_sep();
    auto Rcols = R.cols();
    DenseM_t cR(dupd-u2s, Rcols);
    for (std::size_t c=0; c<Rcols; c++)
      for (std::size_t r=u2s; r<dupd; r++)
        cR(r-u2s,c) = R(Ir[r]-pds,c);
    DenseM_t cS(dupd-u2s, Rcols);
    DenseMW_t CB22(dupd-u2s, dupd-u2s, const_cast<DenseM_t&>(CB), u2s, u2s);
    gemm(op, Trans::N, scalar_t(1.), CB22, cR, scalar_t(0.), cS, task_depth);
    for (std::size_t c=0; c<Rcols; c++)
      for (std::size_t r=u2s; r<dupd; r++)
        S(Ir[r]-pds,c) += cS(r-u2s,c);
    STRUMPACK_CB_SAMPLE_FLOPS((dupd-u2s)*Rcols);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::delete_factors() {
    if (lchild_) lchild_->delete_factors();
    if (rchild_) rchild_->delete_factors();
    F11_ = DenseM_t();
    F12_ = DenseM_t();
    F21_ = DenseM_t();
    cF12_ = BitcompPanel<scalar_t>();
    cF21_ = BitcompPanel<scalar_t>();
    F22_ = DenseMW_t();
    piv_ = std::vector<int>();
  }

#if defined(STRUMPACK_USE_MPI)
  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::extend_add_copy_to_buffers
  (std::vector<std::vector<scalar_t>>& sbuf,
   const FrontMPI<scalar_t,integer_t>* pa) const {
    ExtendAdd<scalar_t,integer_t>::extend_add_seq_copy_to_buffers
      (F22_, sbuf, pa, this);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::extadd_blr_copy_to_buffers
  (std::vector<std::vector<scalar_t>>& sbuf,
   const FrontBLRMPI<scalar_t,integer_t>* pa) const {
    BLR::BLRExtendAdd<scalar_t,integer_t>::
      seq_copy_to_buffers(F22_, sbuf, pa, this);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDense<scalar_t,integer_t>::extadd_blr_copy_to_buffers_col
  (std::vector<std::vector<scalar_t>>& sbuf,
   const FrontBLRMPI<scalar_t,integer_t>* pa,
   integer_t begin_col, integer_t end_col, const Opts_t& opts) const {
    BLR::BLRExtendAdd<scalar_t,integer_t>::
      seq_copy_to_buffers_col(F22_, sbuf, pa, this, begin_col, end_col);
  }
#endif

  // explicit template instantiations
  template class FrontDense<float,int>;
  template class FrontDense<double,int>;
  template class FrontDense<std::complex<float>,int>;
  template class FrontDense<std::complex<double>,int>;

  template class FrontDense<float,long int>;
  template class FrontDense<double,long int>;
  template class FrontDense<std::complex<float>,long int>;
  template class FrontDense<std::complex<double>,long int>;

  template class FrontDense<float,long long int>;
  template class FrontDense<double,long long int>;
  template class FrontDense<std::complex<float>,long long int>;
  template class FrontDense<std::complex<double>,long long int>;

} // end namespace strumpack

