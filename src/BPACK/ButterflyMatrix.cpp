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
#include <cassert>
#include <algorithm>
#include <cstdint>
#include <limits>

#include "misc/TaskTimer.hpp"
#include "misc/Tools.hpp"
#include "ButterflyMatrix.hpp"
#include <stdexcept>
#include "BPACKWrapper.hpp"
#if defined(STRUMPACK_USE_CUDA)
#include <cuda_runtime.h>
#endif

namespace strumpack {
  namespace bpack {

    template<typename scalar_t> ButterflyMatrix<scalar_t>::ButterflyMatrix
    (const MPIComm& comm, const structured::ClusterTree& row_tree,
     const structured::ClusterTree& col_tree, const opts_t& opts)
      : ButterflyMatrix<scalar_t>
      (BPACKMatrix<scalar_t>(comm, row_tree, opts),
       BPACKMatrix<scalar_t>(comm, col_tree, opts)) {
    }

    template<typename scalar_t> ButterflyMatrix<scalar_t>::ButterflyMatrix
    (const BPACKMatrix<scalar_t>& A, const BPACKMatrix<scalar_t>& B)
      : c_(A.c_) {
      rows_ = A.rows();
      cols_ = B.cols();
      Fcomm_ = A.Fcomm_;
      share_process_tree(A, B);
      BPACK_createstats<scalar_t>(stats_);
      F2Cptr Aoptions = const_cast<F2Cptr>(A.options_);
      BPACK_copyoptions<scalar_t>(Aoptions, options_);
      gpu_ = A.gpu_;
      // A low-rank or butterfly block is a block, whatever A is: undo the
      // settings that only belong to an H2 A (BPACKOptions::use_h2), which
      // are the values a HODLR A would have had.
      BPACK_set_I_option<scalar_t>(options_, "format", 1);
      BPACK_set_I_option<scalar_t>(options_, "elem_extract", 1);
      BPACK_set_I_option<scalar_t>(options_, "nogeo", 1);
      BPACK_set_I_option<scalar_t>(options_, "knn", 0);
      LRBF_construct_init<scalar_t>
        (rows_, cols_, lrows_, lcols_, nullptr, nullptr, A.msh_, B.msh_,
         lr_bf_, options_, stats_, msh_, kerquant_, ptree_,
         nullptr, nullptr, nullptr);
      set_dist();
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::share_process_tree
    (const BPACKMatrix<scalar_t>& A, const BPACKMatrix<scalar_t>& B) {
      if (!A.process_tree_ || !B.process_tree_)
        throw std::invalid_argument("Butterfly blocks require nonempty process trees");
      int comparison = MPI_UNEQUAL;
      MPI_Comm_compare(A.c_->comm(), B.c_->comm(), &comparison);
      if (comparison != MPI_IDENT && comparison != MPI_CONGRUENT)
        throw std::invalid_argument
          ("Butterfly blocks require the same ordered MPI group");
      process_tree_ = A.process_tree_;
      ptree_ = process_tree_.get();
    }

    template<typename scalar_t> double
    ButterflyMatrix<scalar_t>::get_stat(const std::string& name) const {
      if (!stats_) return 0;
      return BPACK_get_stat<scalar_t>(stats_, name);
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::print_stats() {
      if (!stats_) return;
      BPACK_printstats<scalar_t>(stats_, ptree_);
    }

    template<typename integer_t> struct AdmInfoButterfly {
      std::pair<std::vector<int>,std::vector<int>> rmaps, cmaps;
      const DenseMatrix<bool>* adm;
    };

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::options_init(const opts_t& opts) {
      gpu_ = opts.use_gpu() > 0;
      process_tree_ = BPACK_shared_process_tree<scalar_t>(*c_);
      ptree_ = process_tree_.get();
      BPACK_createoptions<scalar_t>(options_);
      BPACK_createstats<scalar_t>(stats_);

      // set hodlr options
      BPACK_set_I_option<scalar_t>(options_, "verbosity", opts.verbose() ? 2 : -2);
      // BPACK_set_I_option<scalar_t>(options_, "Nbundle", 8);
      // BPACK_set_I_option<scalar_t>(options_, "rmax", 10000);
      BPACK_set_I_option<scalar_t>(options_, "nogeo", 1);
      BPACK_set_I_option<scalar_t>(options_, "Nmin_leaf", rows_);
      // set RecLR_leaf to 2 for RRQR at bottom level of Hierarchical BACA
      BPACK_set_I_option<scalar_t>(options_, "RecLR_leaf", opts.lr_leaf()); // 5 = new version of BACA
      BPACK_set_I_option<scalar_t>(options_, "BACA_Batch", opts.BACA_block_size());
      BPACK_set_I_option<scalar_t>(options_, "xyzsort", 0);
      BPACK_set_I_option<scalar_t>(options_, "elem_extract", 1); // block extraction
      // set ErrFillFull to 1 to check acc for extraction code
      //BPACK_set_I_option<scalar_t>(options_, "ErrFillFull", opts.verbose() ? 1 : 0);
      BPACK_set_I_option<scalar_t>(options_, "ErrFillFull", 0);
      BPACK_set_I_option<scalar_t>(options_, "rank0", opts.rank_guess());
      BPACK_set_I_option<scalar_t>(options_, "less_adapt", opts.less_adapt()); // 0 or 1
      // (-1, the H2 family's auto, is resolved by the front for F12 and
      // F21; anywhere else it is 0)
      BPACK_set_I_option<scalar_t>(options_, "forwardN15flag", std::max(0, opts.BF_entry_n15())); // 0, 1, 2, 3
      // forwardN15flag 3 (tree-based adaptive sampling) runs with pattern
      // computation 1, and ButterflyPACK only asserts that in debug builds,
      // so a Release run would silently sample with the default pat_comp 3
      if (opts.BF_entry_n15() == 3)
        BPACK_set_I_option<scalar_t>(options_, "pat_comp", 1);
      BPACK_set_I_option<scalar_t>(options_, "cpp", 1);
      BPACK_set_D_option<scalar_t>(options_, "sample_para", opts.BF_sampling_parameter());
      BPACK_set_D_option<scalar_t>(options_, "sample_para_outer", opts.BF_sampling_parameter());
      BPACK_set_D_option<scalar_t>(options_, "rankrate", opts.rank_rate());
      if (opts.butterfly_levels() > 0)
        BPACK_set_I_option<scalar_t>(options_, "LRlevel", opts.butterfly_levels());
      BPACK_set_D_option<scalar_t>(options_, "tol_comp", opts.rel_tol());
      BPACK_set_D_option<scalar_t>(options_, "tol_rand", opts.rel_tol());
      BPACK_set_D_option<scalar_t>(options_, "tol_Rdetect", 0.1*opts.rel_tol());
    }

    /**
     * This is not used now, but could be useful for the H format.
     */
    template<typename integer_t> void Butterfly_admissibility_query
    (int* m, int* n, int* admissible, C2Fptr fdata) {
      auto& info = *static_cast<AdmInfoButterfly<integer_t>*>(fdata);
      auto& adm = *(info.adm);
      auto& rmap0 = info.rmaps.first;
      auto& rmap1 = info.rmaps.second;
      auto& cmap0 = info.cmaps.first;
      auto& cmap1 = info.cmaps.second;
      int r = LRBF_treeindex_merged2child(*m);
      int c = LRBF_treeindex_merged2child(*n);
      if (r < 0) {
        r = -r;
        std::swap(r, c);
      } else c = -c;
      r--;
      c--;
      assert(r < int(rmap0.size()) && r < int(rmap1.size()));
      assert(c < int(cmap0.size()) && c < int(cmap1.size()));
      bool a = true;
      for (int j=cmap0[c]; j<=cmap1[c] && a; j++)
        for (int i=rmap0[r]; i<=rmap1[r] && a; i++)
          a = a && adm(i, j);
      *admissible = a;
    }

    // the neighbors of rows [r0, r1) of gA, in those columns of nns (the
    // rest of a column zero)
    template<typename integer_t> void odiag_neighbors
    (int knn, const CSRGraph<integer_t>& gAB,
     const CSRGraph<integer_t>& gA, const CSRGraph<integer_t>& gB,
     int r0, int r1, DenseMatrix<int>& nns) {
      int rows = gA.size(), cols = gB.size();
      for (int i=r0; i<r1; i++)
        for (int k=0; k<knn; k++) nns(k, i) = 0;
      int B = std::max(1, (r1 - r0) / params::num_threads);
#pragma omp parallel for schedule(static, 1)
      for (int lo=r0; lo<r1; lo+=B) {
        std::vector<bool> rmark(rows), cmark(cols);
        std::vector<int> rq(rows), cq(cols);
        for (int i=lo; i<std::min(lo+B, r1); i++) {
          int rqfront = 0, rqback = 0, cqfront = 0, cqback = 0, nn = 0;
          rq[rqback++] = i;
          rmark[i] = true;
          while (nn < knn && (rqfront < rqback || cqfront < cqback)) {
            if (rqfront < rqback) {
              auto k = rq[rqfront++];
              auto hi = gAB.ind() + gAB.ptr(k+1);
              for (auto pl=gAB.ind()+gAB.ptr(k); pl!=hi; pl++) {
                auto l = *pl;
                if (!cmark[l]) {
                  nns(nn++, i) = l+1;
                  if (nn == knn) break;
                  cmark[l] = true;
                  cq[cqback++] = l;
                }
              }
              if (nn == knn) break;
              hi = gA.ind() + gA.ptr(k+1);
              for (auto pl=gA.ind()+gA.ptr(k); pl!=hi; pl++) {
                auto l = *pl;
                if (!rmark[l]) {
                  rmark[l] = true;
                  rq[rqback++] = l;
                }
              }
            }
            if (cqfront < cqback) {
              auto k = cq[cqfront++];
              auto hi = gB.ind() + gB.ptr(k+1);
              for (auto pl=gB.ind()+gB.ptr(k); pl!=hi; pl++) {
                auto l = *pl;
                if (!cmark[l]) {
                  nns(nn++, i) = l+1;
                  if (nn == knn) break;
                  cmark[l] = true;
                  cq[cqback++] = l;
                }
              }
            }
          }
          for (int l=0; l<cqback; l++) cmark[cq[l]] = false;
          for (int l=0; l<rqback; l++) rmark[rq[l]] = false;
        }
      }
    }

    template<typename integer_t> DenseMatrix<int> get_odiag_neighbors
    (int knn, const CSRGraph<integer_t>& gAB,
     const CSRGraph<integer_t>& gA, const CSRGraph<integer_t>& gB) {
      TIMER_TIME(TaskType::NEIGHBOR_SEARCH, 0, t_knn);
      DenseMatrix<int> nns(knn, gA.size());
      odiag_neighbors(knn, gAB, gA, gB, 0, gA.size(), nns);
      return nns;
    }

    template<typename integer_t> DenseMatrix<int> get_odiag_neighbors
    (int knn, const CSRGraph<integer_t>& gAB,
     const CSRGraph<integer_t>& gA, const CSRGraph<integer_t>& gB,
     const MPIComm& comm) {
      TIMER_TIME(TaskType::NEIGHBOR_SEARCH, 0, t_knn);
      const int rows = gA.size(), P = comm.size();
      DenseMatrix<int> nns(knn, rows);
      if (P == 1 || nns.ld() != std::size_t(knn) ||
          std::int64_t(knn) * rows > std::numeric_limits<int>::max()) {
        odiag_neighbors(knn, gAB, gA, gB, 0, rows, nns);
        return nns;
      }
      // a contiguous share of the rows a rank, then the columns of nns
      // (knn a row, column major) gathered in place
      auto first = [&](int p) { return int(std::int64_t(rows) * p / P); };
      const int r = comm.rank();
      odiag_neighbors(knn, gAB, gA, gB, first(r), first(r+1), nns);
      std::vector<int> cnt(P), dsp(P);
      for (int p=0; p<P; p++) {
        dsp[p] = knn * first(p);
        cnt[p] = knn * (first(p+1) - first(p));
      }
      MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, nns.data(),
                     cnt.data(), dsp.data(), MPI_INT, comm.comm());
      return nns;
    }

    template<typename scalar_t> ButterflyMatrix<scalar_t>::ButterflyMatrix
    (const BPACKMatrix<scalar_t>& A, const BPACKMatrix<scalar_t>& B,
     DenseMatrix<int>& neighbors_rows, DenseMatrix<int>& neighbors_cols,
     const opts_t& opts) : c_(A.c_) {
      rows_ = A.rows();
      cols_ = B.cols();
      Fcomm_ = A.Fcomm_;
      share_process_tree(A, B);
      BPACK_createstats<scalar_t>(stats_);
      F2Cptr Aoptions = const_cast<F2Cptr>(A.options_);
      BPACK_copyoptions<scalar_t>(Aoptions, options_);
      gpu_ = A.gpu_;
      // A low-rank or butterfly block is a block, whatever A is: undo the
      // settings that only belong to an H2 A (BPACKOptions::use_h2), which
      // are the values a HODLR A would have had.
      BPACK_set_I_option<scalar_t>(options_, "format", 1);
      BPACK_set_I_option<scalar_t>(options_, "elem_extract", 1);
      assert(neighbors_rows.rows() == std::size_t(opts.knn_lrbf()) &&
             neighbors_rows.cols() == rows() &&
             neighbors_cols.rows() == std::size_t(opts.knn_lrbf()) &&
             neighbors_cols.cols() == cols());
      BPACK_set_D_option<scalar_t>(options_, "tol_comp", 0.1*opts.rel_tol());
      BPACK_set_D_option<scalar_t>(options_, "tol_rand", 0.1*opts.rel_tol());
      BPACK_set_D_option<scalar_t>(options_, "tol_Rdetect", 0.01*opts.rel_tol());
      BPACK_set_I_option<scalar_t>(options_, "nogeo", 3);
      BPACK_set_I_option<scalar_t>(options_, "knn", opts.knn_lrbf());
      // (-1, the H2 family's auto, is resolved by the front for F12 and
      // F21; anywhere else it is 0)
      BPACK_set_I_option<scalar_t>(options_, "forwardN15flag", std::max(0, opts.BF_entry_n15())); // 0, 1, 2, 3
      // forwardN15flag 3 (tree-based adaptive sampling) runs with pattern
      // computation 1, and ButterflyPACK only asserts that in debug builds,
      // so a Release run would silently sample with the default pat_comp 3
      if (opts.BF_entry_n15() == 3)
        BPACK_set_I_option<scalar_t>(options_, "pat_comp", 1);
      BPACK_set_I_option<scalar_t>(options_, "RecLR_leaf", opts.lr_leaf());
      { TIMER_TIME(TaskType::CONSTRUCT_INIT, 0, t_construct_h);
        LRBF_construct_init<scalar_t>
          (rows_, cols_, lrows_, lcols_,
           neighbors_rows.data(), neighbors_cols.data(),
           A.msh_, B.msh_, lr_bf_, options_, stats_, msh_,
           kerquant_, ptree_, nullptr, nullptr, nullptr);
      }
      set_dist();
    }

    template<typename scalar_t> void ButterflyMatrix<scalar_t>::set_dist() {
      int P = c_->size(), rank = c_->rank();
      rdist_.resize(P+1);
      cdist_.resize(P+1);
      rdist_[rank+1] = lrows_;
      cdist_[rank+1] = lcols_;
      c_->all_gather(rdist_.data()+1, 1);
      c_->all_gather(cdist_.data()+1, 1);
      for (int p=0; p<P; p++) {
        rdist_[p+1] += rdist_[p];
        cdist_[p+1] += cdist_[p];
      }
    }

    template<typename scalar_t> ButterflyMatrix<scalar_t>::~ButterflyMatrix() {
      clear();
    }

    template<typename scalar_t> void ButterflyMatrix<scalar_t>::clear() {
      if (stats_) BPACK_deletestats<scalar_t>(stats_);
      if (msh_) BPACK_deletemesh<scalar_t>(msh_);
      if (kerquant_) BPACK_deletekernelquant<scalar_t>(kerquant_);
      if (options_) BPACK_deleteoptions<scalar_t>(options_);
      if (lr_bf_) LRBF_deletebf<scalar_t>(lr_bf_);
      lr_bf_ = options_ = stats_ = msh_ = kerquant_ = ptree_ = nullptr;
      process_tree_.reset();
    }

    template<typename scalar_t> ButterflyMatrix<scalar_t>&
    ButterflyMatrix<scalar_t>::operator=(ButterflyMatrix<scalar_t>&& h) {
      if (this == &h) return *this;
      clear();
      process_tree_ = std::move(h.process_tree_);
      lr_bf_ = h.lr_bf_;       h.lr_bf_ = nullptr;
      options_ = h.options_;   h.options_ = nullptr;
      stats_ = h.stats_;       h.stats_ = nullptr;
      msh_ = h.msh_;           h.msh_ = nullptr;
      kerquant_ = h.kerquant_; h.kerquant_ = nullptr;
      ptree_ = h.ptree_;       h.ptree_ = nullptr;
      Fcomm_ = h.Fcomm_;
      c_ = h.c_;
      gpu_ = h.gpu_;
      rows_ = h.rows_;
      cols_ = h.cols_;
      lrows_ = h.lrows_;
      lcols_ = h.lcols_;
      std::swap(rdist_, h.rdist_);
      std::swap(cdist_, h.cdist_);
      // (every member: F12_ = ButterflyMatrix(...) is this assignment)
      std::swap(dblocks_, h.dblocks_);
      std::swap(dmult_, h.dmult_);
      return *this;
    }

    template<typename scalar_t> bool
    ButterflyMatrix<scalar_t>::mult_device
    (Trans op, int nrhs, const scalar_t* X, int ldx, scalar_t* Y, int ldy,
     scalar_t alpha, scalar_t beta) {
      if (c_->is_null()) return true;
      return LRBF_mult_device<scalar_t>
        (lr_bf_, ptree_, static_cast<char>(op), nrhs, X, ldx, Y, ldy, alpha, beta);
    }

    // (ButterflyPACK's device black box, bpack_gpu_bf_matvec, for the
    // front's device_mult_t)
    template<typename scalar_t> void device_mult_trampoline
    (char trans, int, int, int nvec, const void* x, void* y, void* stream,
     void* user) {
      (*static_cast<typename ButterflyMatrix<scalar_t>::device_mult_t*>(user))
        (c2T(trans), nvec, static_cast<const scalar_t*>(x),
         static_cast<scalar_t*>(y), stream);
    }

    template<typename scalar_t> bool
    ButterflyMatrix<scalar_t>::set_device_mult(const device_mult_t& Amult) {
      if (!Amult) {
        dmult_.reset();
        return LRBF_set_device_matvec<scalar_t>(lr_bf_, nullptr, nullptr);
      }
      dmult_ = std::make_shared<device_mult_t>(Amult);
      return LRBF_set_device_matvec<scalar_t>
        (lr_bf_, &device_mult_trampoline<scalar_t>, dmult_.get());
    }

    template<typename scalar_t> void LRBF_matvec_routine
    (const char* op, int* nin, int* nout, int* nvec,
     const scalar_t* X, scalar_t* Y, C2Fptr func, scalar_t* a, scalar_t* b) {
      auto A = static_cast<typename ButterflyMatrix<scalar_t>::mult_t*>(func);
      DenseMatrixWrapper<scalar_t> Yw(*nout, *nvec, Y, *nout),
        Xw(*nin, *nvec, const_cast<scalar_t*>(X), *nin);
      (*A)(c2T(*op), *a, Xw, *b, Yw);
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::compress(const mult_t& Amult) {
      C2Fptr f = static_cast<void*>(const_cast<mult_t*>(&Amult));
      LRBF_construct_matvec_compute
        (lr_bf_, options_, stats_, msh_, kerquant_, ptree_,
         &(LRBF_matvec_routine<scalar_t>), f);
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::compress(const mult_t& Amult, int rank_guess) {
      BPACK_set_I_option<scalar_t>(options_, "rank0", rank_guess);
      compress(Amult);
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::compress_schur
    (const ButterflyMatrix<scalar_t>& F21, const BPACKMatrix<scalar_t>& F11,
     const ButterflyMatrix<scalar_t>& F12) {
      F2Cptr bf21 = F21.lr_bf_, bf12 = F12.lr_bf_, ho_bf11 = F11.ho_bf_,
        options11 = F11.options_, stats11 = F11.stats_, ptree11 = F11.ptree_;
      LRBF_schur_deterministic<scalar_t>
        (bf21, bf12, ho_bf11, options11, stats11, ptree11,
         lr_bf_, options_, stats_, ptree_);
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::add_to_entries(BPACKMatrix<scalar_t>& H) const {
      F2Cptr bf = lr_bf_, ptree = ptree_;
      BPACK_set_entry_addend<scalar_t>(H.kerquant_, bf, ptree);
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::compress(const delem_blocks_t& Aelem) {
      BLACSGrid gloc(MPIComm(MPI_COMM_SELF), 1),
        gnull(MPIComm(MPI_COMM_NULL), 1);
      AelemCommPtrs<scalar_t> AC{&Aelem, c_, &gloc, &gnull};
      LRBF_construct_element_compute<scalar_t>
        (lr_bf_, options_, stats_, msh_, kerquant_, ptree_,
         &(BPACK_block_evaluation<scalar_t>), &AC);
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::compress(const elem_blocks_t& Aelem) {
      C2Fptr f = static_cast<void*>(const_cast<elem_blocks_t*>(&Aelem));
      LRBF_construct_element_compute<scalar_t>
        (lr_bf_, options_, stats_, msh_, kerquant_, ptree_,
         &(BPACK_block_evaluation_seq<scalar_t>), f);
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::mult
    (Trans op, const DenseM_t& X, DenseM_t& Y) const {
      assert(Y.cols() == X.cols());
      // ButterflyPACK takes ld == rows; a DenseMatrixWrapper view
      // (e.g. part of a multi-column right-hand side) has a larger ld
      if (X.cols() > 1 && ((X.rows() && X.ld() != X.rows()) ||
                            (Y.rows() && Y.ld() != Y.rows()))) {
        DenseM_t Xc(X), Yc(Y.rows(), Y.cols());
        mult(op, Xc, Yc);
        Y.copy(Yc);
        return;
      }
      auto lock = gpu_call_lock(gpu_);
      if (op == Trans::N)
        LRBF_mult(char(op), X.data(), Y.data(), lcols_, lrows_, X.cols(),
                  lr_bf_, options_, stats_, ptree_);
      else
        LRBF_mult(char(op), X.data(), Y.data(), lrows_, lcols_, X.cols(),
                  lr_bf_, options_, stats_, ptree_);
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::mult
    (Trans op, const DistM_t& X, DistM_t& Y) const {
      DenseM_t Y1D(lrows_, X.cols());
      if (op == Trans::N) {
        auto X1D = redistribute_2D_to_1D(X, cdist_);
        auto lock = gpu_call_lock(gpu_);
        LRBF_mult(char(op), X1D.data(), Y1D.data(), lcols_, lrows_,
                  X1D.cols(), lr_bf_, options_, stats_, ptree_);
        redistribute_1D_to_2D(Y1D, Y, rdist_);
      } else {
        auto X1D = redistribute_2D_to_1D(X, rdist_);
        auto lock = gpu_call_lock(gpu_);
        LRBF_mult(char(op), X1D.data(), Y1D.data(), lrows_, lcols_,
                  X1D.cols(), lr_bf_, options_, stats_, ptree_);
        redistribute_1D_to_2D(Y1D, Y, cdist_);
      }
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::prepare_mult(Trans op) const {
      if (!gpu_ || !lr_bf_) return;
      const bool N = op == Trans::N;
      DenseM_t X(N ? lcols_ : lrows_, 1), Y(N ? lrows_ : lcols_, 1);
      X.zero();
      auto lock = gpu_call_lock(gpu_);
      if (N)
        LRBF_mult(char(op), X.data(), Y.data(), lcols_, lrows_, 1,
                  lr_bf_, options_, stats_, ptree_);
      else
        LRBF_mult(char(op), X.data(), Y.data(), lrows_, lcols_, 1,
                  lr_bf_, options_, stats_, ptree_);
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::set_sampling_parameter(double sample_param) {
      BPACK_set_D_option<scalar_t>(options_, "sample_para", sample_param);
      BPACK_set_D_option<scalar_t>(options_, "sample_para_outer", sample_param);
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::set_BACA_block(int bsize) {
      BPACK_set_I_option<scalar_t>(options_, "BACA_Batch", bsize);
    }


    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::extract_add_elements
    (ExtractionMeta& e, std::vector<DistMW_t>& B) {
      std::unique_ptr<scalar_t[]> alldat_loc(new scalar_t[e.Nalldat_loc]);
      auto ptr = alldat_loc.get();
      LRBF_extract_elements<scalar_t>
        (lr_bf_, options_, msh_, stats_, ptree_, e.Ninter,
         e.Nallrows, e.Nallcols, e.Nalldat_loc, e.allrows, e.allcols,
         ptr, e.rowids, e.colids, e.pgids, e.Npmap, e.pmaps);
      for (auto& Bk : B) {
        auto m = Bk.lcols();
        auto n = Bk.lrows();
        auto Bdata = Bk.data();
        auto Bld = Bk.ld();
        for (int j=0; j<m; j++)
          for (int i=0; i<n; i++)
            Bdata[i+j*Bld] += *ptr++;
      }
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::extract_add_elements
    (const VecVec_t& I, const VecVec_t& J, std::vector<DenseMW_t>& B) {
      if (I.empty()) return;
      assert(I.size() == J.size() && I.size() == B.size());
      ExtractionMeta e;
      int pmaps[3] = {1, 1, 0};
      int Nalldat_loc = 0;
      for (auto& Bk : B) Nalldat_loc += Bk.rows() * Bk.cols();
      set_extraction_meta_1grid(I, J, e, Nalldat_loc, pmaps);
      // extract_add_elements(I, J, B, e);
      std::unique_ptr<scalar_t[]> alldat_loc(new scalar_t[e.Nalldat_loc]);
      auto ptr = alldat_loc.get();
      LRBF_extract_elements<scalar_t>
        (lr_bf_, options_, msh_, stats_, ptree_, e.Ninter,
         e.Nallrows, e.Nallcols, e.Nalldat_loc, e.allrows, e.allcols,
         ptr, e.rowids, e.colids, e.pgids, e.Npmap, e.pmaps);
      for (auto& Bk : B) {
        auto m = Bk.cols();
        auto n = Bk.rows();
        auto Bdata = Bk.data();
        auto Bld = Bk.ld();
        for (std::size_t j=0; j<m; j++)
          for (std::size_t i=0; i<n; i++)
            Bdata[i+j*Bld] += *ptr++;
      }
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::extract_add_elements
    (ExtractionMeta& e, std::vector<DenseMW_t>& B) {
      std::unique_ptr<scalar_t[]> alldat_loc(new scalar_t[e.Nalldat_loc]);
      auto ptr = alldat_loc.get();
      LRBF_extract_elements<scalar_t>
        (lr_bf_, options_, msh_, stats_, ptree_, e.Ninter,
         e.Nallrows, e.Nallcols, e.Nalldat_loc, e.allrows, e.allcols,
         ptr, e.rowids, e.colids, e.pgids, e.Npmap, e.pmaps);
      for (auto& Bk : B) {
        auto m = Bk.cols();
        auto n = Bk.rows();
        auto Bdata = Bk.data();
        auto Bld = Bk.ld();
        for (std::size_t j=0; j<m; j++)
          for (std::size_t i=0; i<n; i++)
            Bdata[i+j*Bld] += *ptr++;
      }
    }

    template<typename scalar_t> bool
    ButterflyMatrix<scalar_t>::set_device_blocks
    (const typename BPACKMatrix<scalar_t>::delem_blocks_device_t& Ablocks) {
#if defined(STRUMPACK_USE_CUDA)
      if (c_->size() != 1) return false;
      // the requests as the callback takes them (VecVec_t, SketchTarget),
      // each block zeroed first: the callback adds into it
      auto user = Ablocks;
      auto f = std::make_shared<device_blocks_t>
                     ([user](const std::vector<DeviceBlockRequest>& b,
                             void* stream) {
                        const std::size_t nk = b.size();
                        VecVec_t I(nk), J(nk);
                        std::vector<SketchTarget> B(nk);
                        auto s = static_cast<cudaStream_t>(stream);
                        for (std::size_t k=0; k<nk; k++) {
                          I[k].assign(b[k].rows, b[k].rows + b[k].m);
                          J[k].assign(b[k].cols, b[k].cols + b[k].n);
                          B[k] = {b[k].out, b[k].ld};
                          if (b[k].m > 0 && b[k].n > 0)
                            cudaMemset2DAsync
                              (b[k].out, b[k].ld*sizeof(scalar_t), 0,
                               b[k].m*sizeof(scalar_t), b[k].n, s);
                        }
                        cudaStreamSynchronize(s);
                        user(I, J, B, stream);
                      });
      dblocks_ = f;
      return LRBF_set_device_blocks<scalar_t>(lr_bf_, f.get());
#else
      return false;
#endif
    }

    template<typename scalar_t> bool
    ButterflyMatrix<scalar_t>::extract_add_elements_device
    (const VecVec_t& I, const VecVec_t& J, const std::vector<SketchTarget>& B,
     const std::vector<std::vector<int>>& rows,
     const std::vector<std::vector<int>>& cols, void* stream) {
      if (c_->size() != 1) return false;
      const int ni = I.size();
      if (!ni) return true;
      std::vector<int> allrows, allcols, rowidx(ni), colidx(ni), drows, dcols;
      std::vector<void*> dout(ni);
      std::vector<std::int64_t> ldo(ni);
      for (int k=0; k<ni; k++) {
        assert(rows[k].size() == I[k].size() && cols[k].size() == J[k].size());
        rowidx[k] = I[k].size();
        colidx[k] = J[k].size();
        dout[k] = B[k].p;
        ldo[k] = B[k].ld;
        for (auto l : I[k]) allrows.push_back(l+1);
        for (auto l : J[k]) allcols.push_back(l+1);
        drows.insert(drows.end(), rows[k].begin(), rows[k].end());
        dcols.insert(dcols.end(), cols[k].begin(), cols[k].end());
      }
      return LRBF_extract_elements_device<scalar_t>
        (lr_bf_, options_, ptree_, ni, allrows.data(), allcols.data(),
         rowidx.data(), colidx.data(), dout.data(), ldo.data(),
         drows.data(), dcols.data(), stream);
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::set_extraction_meta_1grid
    (const VecVec_t& I, const VecVec_t& J,
     ExtractionMeta& e, int Nalldat_loc, int* pmaps) const {
      e.Ninter = I.size();
      e.Npmap = 1;
      e.pmaps = pmaps;
      // (the buffer's size: zeroing it with the counts left the extraction
      // a zero-length buffer to write)
      e.Nalldat_loc = Nalldat_loc;
      e.Nallrows = e.Nallcols = 0;
      for (auto Ik : I) e.Nallrows += Ik.size();
      for (auto Jk : J) e.Nallcols += Jk.size();
      e.iwork.reset(new int[e.Nallrows + e.Nallcols + 3*e.Ninter]);
      e.allrows = e.iwork.get();
      e.allcols = e.allrows + e.Nallrows;
      e.rowids = e.allcols + e.Nallcols;
      e.colids = e.rowids + e.Ninter;
      e.pgids = e.colids + e.Ninter;
      for (int k=0, i=0, j=0; k<e.Ninter; k++) {
        e.rowids[k] = I[k].size();
        e.colids[k] = J[k].size();
        e.pgids[k] = 0;
        for (auto l : I[k]) { assert(l < rows()); e.allrows[i++] = l+1; }
        for (auto l : J[k]) { assert(l < cols()); e.allcols[j++] = l+1; }
      }
    }

    template<typename scalar_t> DistributedMatrix<scalar_t>
    ButterflyMatrix<scalar_t>::dense(const BLACSGrid* g) const {
      DistM_t A(g, rows_, cols_), I(g, rows_, cols_);
      I.eye();
      mult(Trans::N, I, A);
      return A;
    }

    template<typename scalar_t> DenseMatrix<scalar_t>
    ButterflyMatrix<scalar_t>::redistribute_2D_to_1D
    (const DistM_t& R2D, const std::vector<int>& dist) const {
      const auto rank = c_->rank();
      DenseM_t R1D(dist[rank+1] - dist[rank], R2D.cols());
      redistribute_2D_to_1D(scalar_t(1.), R2D, scalar_t(0.), R1D, dist);
      return R1D;
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::redistribute_2D_to_1D
    (scalar_t a, const DistM_t& R2D, scalar_t b, DenseM_t& R1D,
     const std::vector<int>& dist) const {
      TIMER_TIME(TaskType::REDIST_2D_TO_HSS, 0, t_redist);
      const auto P = c_->size();
      const auto rank = c_->rank();
      // for (int p=0; p<P; p++)
      //   copy(dist[rank+1]-dist[rank], R2D.cols(), R2D, dist[rank], 0,
      //        R1D, p, R2D.grid()->ctxt_all());
      // return;
      const auto Rcols = R2D.cols();
      int R2Drlo, R2Drhi, R2Dclo, R2Dchi;
      R2D.lranges(R2Drlo, R2Drhi, R2Dclo, R2Dchi);
      const int Rlcols = R2Dchi - R2Dclo;
      const int Rlrows = R2Drhi - R2Drlo;
      const int nprows = R2D.nprows();
      const int lrows = R1D.rows();
      assert(lrows == dist[rank+1] - dist[rank]);
      std::vector<std::vector<scalar_t>> sbuf(P);
      if (R2D.active()) {
        // global, local, proc
        std::vector<std::tuple<int,int,int>> glp(Rlrows);
        {
          std::vector<std::size_t> count(P);
          for (int r=R2Drlo; r<R2Drhi; r++) {
            auto gr = R2D.rowl2g(r);
            auto p = -1 + std::distance
              (dist.begin(), std::upper_bound
               (dist.begin(), dist.end(), gr));
            glp[r-R2Drlo] = std::tuple<int,int,int>{gr, r, p};
            assert(p >= 0 && p < P);
            count[p] += Rlcols;
          }
          std::sort(glp.begin(), glp.end());
          for (int p=0; p<P; p++)
            sbuf[p].reserve(count[p]);
        }
        for (int r=R2Drlo; r<R2Drhi; r++)
          for (int c=R2Dclo, lr=std::get<1>(glp[r-R2Drlo]),
                 p=std::get<2>(glp[r-R2Drlo]); c<R2Dchi; c++)
            sbuf[p].push_back(R2D(lr,c));
      }
      std::vector<scalar_t,NoInit<scalar_t>> rbuf;
      std::vector<scalar_t*> pbuf;
      c_->all_to_all_v(sbuf, rbuf, pbuf);
      if (lrows) {
        std::vector<int> src_c(Rcols);
        for (int c=0; c<Rcols; c++)
          src_c[c] = R2D.colg2p_fixed(c)*nprows;
        if (b == scalar_t(0.)) {
          // don't assume that 0 * Nan == 0
          for (int r=0; r<lrows; r++)
            for (int c=0, src_r=R2D.rowg2p_fixed(r+dist[rank]); c<Rcols; c++)
              R1D(r, c) = *(pbuf[src_r + src_c[c]]++) * a;
        } else {
          for (int r=0; r<lrows; r++)
            for (int c=0, src_r=R2D.rowg2p_fixed(r+dist[rank]); c<Rcols; c++)
              R1D(r, c) = *(pbuf[src_r + src_c[c]]++) * a + b * R1D(r, c);
        }
      }
    }

    template<typename scalar_t> void
    ButterflyMatrix<scalar_t>::redistribute_1D_to_2D
    (const DenseM_t& S1D, DistM_t& S2D, const std::vector<int>& dist) const {
      TIMER_TIME(TaskType::REDIST_2D_TO_HSS, 0, t_redist);
      const int rank = c_->rank();
      const int P = c_->size();
      const int cols = S1D.cols();
      int S2Drlo, S2Drhi, S2Dclo, S2Dchi;
      S2D.lranges(S2Drlo, S2Drhi, S2Dclo, S2Dchi);
      const int nprows = S2D.nprows();
      const int lrows = dist[rank+1] - dist[rank];
      std::vector<std::vector<scalar_t>> sbuf(P);
      if (lrows) {
        std::vector<std::tuple<int,int,int>> glp(lrows);
        for (int r=0; r<lrows; r++) {
          auto gr = r + dist[rank];
          glp[r] = std::tuple<int,int,int>{gr,r,S2D.rowg2p_fixed(gr)};
        }
        std::sort(glp.begin(), glp.end());
        std::vector<int> pc(cols);
        for (int c=0; c<cols; c++)
          pc[c] = S2D.colg2p_fixed(c)*nprows;
        {
          std::vector<std::size_t> count(P);
          for (int r=0; r<lrows; r++)
            for (int c=0, pr=std::get<2>(glp[r]); c<cols; c++)
              count[pr+pc[c]]++;
          for (int p=0; p<P; p++)
            sbuf[p].reserve(count[p]);
        }
        for (int r=0; r<lrows; r++)
          for (int c=0, lr=std::get<1>(glp[r]),
                 pr=std::get<2>(glp[r]); c<cols; c++)
            sbuf[pr+pc[c]].push_back(S1D(lr,c));
      }
      std::vector<scalar_t,NoInit<scalar_t>> rbuf;
      std::vector<scalar_t*> pbuf;
      c_->all_to_all_v(sbuf, rbuf, pbuf);
      if (S2D.active()) {
        for (int r=S2Drlo; r<S2Drhi; r++) {
          auto gr = S2D.rowl2g(r);
          auto p = -1 + std::distance
            (dist.begin(), std::upper_bound
             (dist.begin(), dist.end(), gr));
          for (int c=S2Dclo; c<S2Dchi; c++)
            S2D(r,c) = *(pbuf[p]++);
        }
      }
    }

    // explicit instantiations
    template class ButterflyMatrix<float>;
    template class ButterflyMatrix<double>;
    template class ButterflyMatrix<std::complex<float>>;
    template class ButterflyMatrix<std::complex<double>>;

    template DenseMatrix<int>
    get_odiag_neighbors(int knn, const CSRGraph<int>& gAB,
                        const CSRGraph<int>& gA,
                        const CSRGraph<int>& gB);
    template DenseMatrix<int>
    get_odiag_neighbors(int knn, const CSRGraph<long>& gAB,
                        const CSRGraph<long>& gA,
                        const CSRGraph<long>& gB);
    template DenseMatrix<int>
    get_odiag_neighbors(int knn, const CSRGraph<long long int>& gAB,
                        const CSRGraph<long long int>& gA,
                        const CSRGraph<long long int>& gB);
    template DenseMatrix<int>
    get_odiag_neighbors(int knn, const CSRGraph<int>& gAB,
                        const CSRGraph<int>& gA,
                        const CSRGraph<int>& gB, const MPIComm& comm);
    template DenseMatrix<int>
    get_odiag_neighbors(int knn, const CSRGraph<long>& gAB,
                        const CSRGraph<long>& gA,
                        const CSRGraph<long>& gB, const MPIComm& comm);
    template DenseMatrix<int>
    get_odiag_neighbors(int knn, const CSRGraph<long long int>& gAB,
                        const CSRGraph<long long int>& gA,
                        const CSRGraph<long long int>& gB,
                        const MPIComm& comm);

  } // end namespace bpack
} // end namespace strumpack
