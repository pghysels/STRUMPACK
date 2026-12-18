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
 * five (5) year renewals, the U.S. Government igs granted for itself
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
#include <atomic>
#include <iostream>
#include <fstream>
#include <cassert>
#include <stdexcept>
#include <limits>
#include <cmath>

#include <type_traits>
#include <memory>
#include "FrontDenseMPI.hpp"
#include "misc/PivotReplacement.hpp"
#include "FrontDense.hpp"
#include "FrontBLRMPI.hpp"
#include "ExtendAdd.hpp"
#include "dense/DistTrsmNarrow.hpp"
#include "BLR/BLRExtendAdd.hpp"

namespace strumpack {

  template<typename scalar_t,typename integer_t>
  FrontDenseMPI<scalar_t,integer_t>::FrontDenseMPI
  (integer_t sep, integer_t sep_begin, integer_t sep_end,
   std::vector<integer_t>& upd, const MPIComm& comm, int P)
    : FrontMPI<scalar_t,integer_t>
    (sep, sep_begin, sep_end, upd, comm, P) {
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::release_work_memory() {
    F22_.clear(); // remove the update block
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::extend_add_copy_to_buffers
  (std::vector<std::vector<scalar_t>>& sbuf, const FMPI_t* pa) const {
    ExtendAdd<scalar_t,integer_t>::extend_add_copy_to_buffers
      (F22_, sbuf, pa, this->upd_to_parent(pa));
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::extadd_blr_copy_to_buffers
  (std::vector<std::vector<scalar_t>>& sbuf, const FBLRMPI_t* pa) const {
    BLR::BLRExtendAdd<scalar_t,integer_t>::copy_to_buffers
      (F22_, sbuf, pa, this->upd_to_parent(pa));
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::extadd_blr_copy_to_buffers_col
  (std::vector<std::vector<scalar_t>>& sbuf, const FBLRMPI_t* pa,
  integer_t begin_col, integer_t end_col, const SPOptions<scalar_t>& opts) const {
    BLR::BLRExtendAdd<scalar_t,integer_t>::copy_to_buffers_col
      (F22_, sbuf, pa, this->upd_to_parent(pa), begin_col, end_col);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::extadd_blr_copy_from_buffers
  (BLRMPI_t& F11, BLRMPI_t& F12, BLRMPI_t& F21, BLRMPI_t& F22,
   scalar_t** pbuf, const FBLRMPI_t* pa) const {
    BLR::BLRExtendAdd<scalar_t,integer_t>::copy_from_buffers
      (F11, F12, F21, F22, pbuf, pa, this);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::extadd_blr_copy_from_buffers_col
  (BLRMPI_t& F11, BLRMPI_t& F12, BLRMPI_t& F21, BLRMPI_t& F22,
   scalar_t** pbuf, const FBLRMPI_t* pa,
   integer_t begin_col, integer_t end_col) const {
    BLR::BLRExtendAdd<scalar_t,integer_t>::copy_from_buffers_col
      (F11, F12, F21, F22, pbuf, pa, this, begin_col, end_col);
  }

  template<typename scalar_t,typename integer_t> long long
  FrontDenseMPI<scalar_t,integer_t>::node_factor_nonzeros() const {
    if (bitcomp_) {
      // F11 (on the root, as FrontMPI counts it) and every rank's
      // compressed bytes, as entries
      const long long dsep = this->dim_sep(), s = sizeof(scalar_t);
      return (Comm().is_root() ? dsep * dsep : 0) +
        (cF12_.memory() + cF21_.memory() + s - 1) / s;
    }
#if defined(STRUMPACK_USE_ZFP) || defined(STRUMPACK_USE_SZ3)
    if (compressed_)
      return (F11c_.compressed_size() + F12c_.compressed_size() +
              F21c_.compressed_size()) / sizeof(scalar_t);
    else
#endif
      return FMPI_t::node_factor_nonzeros();
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::extend_add() {
    if (!lchild_ && !rchild_) return;
    std::vector<std::vector<scalar_t>> sbuf(this->P());
    for (auto& ch : {lchild_.get(), rchild_.get()}) {
      if (ch) {
        STRUMPACK_FLOPS
          (static_cast<long long int>(ch->dim_upd())*ch->dim_upd()/
           grid()->npactives());
      }
      if (!visit(ch)) continue;
      /*
       * Why would a DENSE front ever be the parent of a COMPRESSED one?
       * It should not be able to happen on the usual reasoning -- a front is
       * compressed when dim_sep passes the threshold, and separators grow
       * towards the root -- but a separator tree can hold nodes that
       * eliminate (almost) nothing.  EliminationTree::setup_tree says so
       * outright: "dummy nodes added at the end of the separator tree have
       * dim_sep==0".  A node like that can never pass `dsep >= min_sep`, so
       * it is dense by construction, and it sits above whatever it merges --
       * which on NSTX-U order 3 is a compressed front with dim_upd ~ 34866.
       * Its Schur complement is then expanded densely by get_dense_CB, on
       * the CHILD's grid (often only 2 ranks), and that is where the host
       * memory went: three arms of job 61067496 OOM-killed at 96-103 GB a
       * rank.  Print the sizes, capped, so this is settled by data.
       *
       * Test the child's type POSITIVELY against the compressed formats.
       * The earlier test was `type().find("Dense") == npos`, i.e. "not
       * dense", which flags every dense front whose class name does not
       * happen to contain "Dense" -- FrontGPU above all, but also
       * FrontMAGMA and FrontMPI.  FrontGPU IS a dense front: it is built in
       * the dense branch of create_frontal_matrix and counted fc.dense++,
       * precisely so that an H2 or HODLR parent can read a dense child's
       * contribution block by entries and by products.  That false positive
       * reported 30 "violations" an arm in job 61098140 (all 120 printed
       * lines across the four arms named a FrontGPU child, none named a
       * compressed one) while the invariant was in fact intact, and it only
       * appeared past 64 ranks because the finer partition turns these
       * children from FrontDenseMPI, which does contain "Dense", into
       * sequential FrontGPU, which does not.
       */
      auto compressed_child = [](const std::string& t) {
        return t.find("H2") != std::string::npos ||
               t.find("HODLR") != std::string::npos ||
               t.find("HSS") != std::string::npos ||
               t.find("BLR") != std::string::npos ||
               t.find("Lossy") != std::string::npos;
      };
      static std::atomic<int> said{0};
      if (compressed_child(ch->type()) &&
          ch->dim_upd() > 4096 && said.fetch_add(1) < 6)
        std::cout << "[dense-parent] dense front dsep= " << this->dim_sep()
                  << " dupd= " << this->dim_upd() << " has a " << ch->type()
                  << " child dsep= " << ch->dim_sep()
                  << " dupd= " << ch->dim_upd()
                  << ": the child's Schur complement is expanded densely"
                  << std::endl;
      ch->extend_add_copy_to_buffers(sbuf, this);
    }
    std::vector<scalar_t,NoInit<scalar_t>> rbuf;
    std::vector<scalar_t*> pbuf;
    Comm().all_to_all_v(sbuf, rbuf, pbuf);
    for (auto& ch : {lchild_.get(), rchild_.get()}) {
      if (!ch) continue;
      ch->extend_add_copy_from_buffers
        (F11_, F12_, F21_, F22_, pbuf.data()+this->master(ch), this);
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::build_front
  (const SpMat_t& A) {
    const auto dupd = this->dim_upd();
    const auto dsep = this->dim_sep();
    if (dsep) {
      F11_ = DistM_t(grid(), dsep, dsep);
      using ExFront = ExtractFront<scalar_t,integer_t>;
      ExFront::extract_F11(F11_, A, this->sep_begin_, dsep);
      if (this->dim_upd()) {
        F12_ = DistM_t(grid(), dsep, dupd);
        ExFront::extract_F12
          (F12_, A, this->sep_begin_, this->sep_end_, this->upd_);
        F21_ = DistM_t(grid(), dupd, dsep);
        ExFront::extract_F21
          (F21_, A, this->sep_end_, this->sep_begin_, this->upd_);
      }
    }
    if (dupd) {
      F22_ = DistM_t(grid(), dupd, dupd);
      F22_.zero();
    }
    extend_add();
  }

  // The factors of the front are stored compressed (see compress) and
  // decompressed in every solve. Such a front is not inverted
  // (selective inversion): the error of a lossy compressed inverse is
  // amplified by the condition number of the factor in every solve,
  // and the solve time is dominated by the decompression.
  template<typename scalar_t> static bool
  compressed_storage(const SPOptions<scalar_t>& opts) {
#if defined(STRUMPACK_USE_ZFP) || defined(STRUMPACK_USE_SZ3)
    return opts.compression() == CompressionType::LOSSY ||
      opts.compression() == CompressionType::LOSSLESS ||
      opts.compression() == CompressionType::ZFP_BLR_HODLR;
#else
    return false;
#endif
  }

#if !defined(STRUMPACK_USE_SLATE_SCALAPACK)
  // t = [|L| sL; |U| sU], with L the strictly lower part of A plus the
  // unit diagonal and U the upper triangle of A, sL, sU and t replicated
  // on all processes of the grid of A
  template<typename scalar_t> static std::vector<double>
  abs_tri_mv(const DistributedMatrix<scalar_t>& A,
             const std::vector<double>& sL, const std::vector<double>& sU) {
    const int n = A.rows();
    std::vector<double> t(2 * std::size_t(n), 0.);
    for (int c=0; c<A.lcols(); c++) {
      const int gc = A.coll2g(c);
      for (int r=0; r<A.lrows(); r++) {
        const int gr = A.rowl2g(r);
        const double a = std::abs(A(r,c));
        if (gr > gc) t[gr] += a * sL[gc];
        else t[n + gr] += a * sU[gc];
      }
    }
    for (int i=0; i<n; i++)
      if (A.rowg2p(i) == A.prow() && A.colg2p(i) == A.pcol())
        t[i] += sL[i];
    A.grid()->Comm_active().all_reduce(t, MPI_SUM);
    return t;
  }

  // the largest entry of t[b, e), a NaN (inverse with a NaN or Inf)
  // gives infinity
  static double max_cond(const double* b, const double* e) {
    double c = 0.;
    for (auto v=b; v!=e; v++)
      if (!(*v <= c))
        c = std::isnan(*v) ? std::numeric_limits<double>::infinity() : *v;
    return c;
  }

  template<typename scalar_t,typename integer_t> long long
  FrontDenseMPI<scalar_t,integer_t>::invert_factors
  (const SPOptions<scalar_t>& opts, double& condL, double& condU) {
    // Multiplying by the computed inverse of a triangular factor T has a
    // backward error of about u || |T^{-1}| |T| ||_inf, compared to u for
    // the triangular solve. The inverse of L11 (forward solve) and that
    // of U11 (backward solve) are each kept only if this condition
    // number is at most opts.selective_inversion_max_cond(), which
    // bounds the loss of backward accuracy of that solve phase in this
    // front to about that factor. The two condition numbers can differ
    // by many orders of magnitude (U11 of a nearly singular front can
    // be far above the limit when L11 is not), so one factor is often
    // kept inverted when the other is not. The inverses are computed in
    // a copy of F11. A limit below 1 (the condition number is at least
    // 1) skips the inversion.
    // Row i of |U11^-1| has the diagonal entry 1 / |u_ii| and its other
    // entries are nonnegative, so the condition number of U11 is at
    // least max_i (|U11| e)_i / |u_ii|. A pivot that is small compared
    // to its row makes this lower bound large. If it is already above
    // the limit, U11 is not inverted, which saves its PxTRTRI, and
    // condU is this bound.
    condL = condU = 0.;
    const double limit = opts.selective_inversion_max_cond();
    if (limit < 1) return 0;
    const int n = F11_.rows();
    std::vector<double> e(n, 1.);
    // s = [|L11| e; |U11| e], then t = [|L11^-1| sL; |U11^-1| sU]
    auto s = abs_tri_mv(F11_, e, e);
    for (int i=0; i<n; i++)
      if (F11_.is_local_fixed(i, i))
        condU = std::max(condU, s[n+i] / std::abs(F11_.global_fixed(i, i)));
    condU = grid()->Comm_active().all_reduce(condU, MPI_MAX);
    bool invU = condU <= limit;
    DistM_t Finv(F11_);
    if (invU && scalapack::ptrtri
        ('U', 'N', n, Finv.data(), Finv.I(), Finv.J(), Finv.desc())) {
      invU = false;
      condU = std::numeric_limits<double>::infinity();
    }
    scalapack::ptrtri
      ('L', 'U', n, Finv.data(), Finv.I(), Finv.J(), Finv.desc());
    std::vector<double> sL(s.begin(), s.begin() + n),
      sU(s.begin() + n, s.end());
    auto t = abs_tri_mv(Finv, sL, sU);
    condL = max_cond(t.data(), t.data() + n);
    if (invU) condU = max_cond(t.data() + n, t.data() + 2 * n);
    // the same choice on all processes of the front
    std::vector<int> inv = {condL <= limit, condU <= limit};
    grid()->Comm_active().all_reduce(inv, MPI_MIN);
    inverted_L_ = inv[0];
    inverted_U_ = inv[1];
    if (inverted_L_ && inverted_U_) F11_ = std::move(Finv);
    else if (inverted_L_ || inverted_U_)
      for (int c=0; c<F11_.lcols(); c++) {
        const int gc = F11_.coll2g(c);
        for (int r=0; r<F11_.lrows(); r++)
          if ((F11_.rowl2g(r) > gc) ? inverted_L_ : inverted_U_)
            F11_(r,c) = Finv(r,c);
      }
    // PxTRTRI: n^3 / 3 for each triangle
    return (is_complex<scalar_t>() ? 4 : 1) * (1 + invU) * (long long)n *
      n * n / 3 / F11_.npactives();
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::print_inversion
  (std::ostream& os, double condL, double condU) const {
    os << ", inversion cond L11=" << condL << ", U11=" << condU << " ("
       << (inverted_L_ ? (inverted_U_ ? "both" : "L11") :
           (inverted_U_ ? "U11" : "none")) << " inverted)";
  }
#endif

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontDenseMPI<scalar_t,integer_t>::partial_factorization
  (const SPOptions<scalar_t>& opts) {
    ReturnCode err_code = ReturnCode::SUCCESS;
    laswp_plan_ = LaswpPlan(); // pivots change with every factorization
    trsm_cache_[0].reset();
    trsm_cache_[1].reset();
    inverted_L_ = inverted_U_ = false;
    if (!this->dim_sep() || !grid()->active())
      return err_code;
    TaskTimer pf("FrontDenseMPI_factor");
    pf.start();
#if defined(STRUMPACK_USE_SLATE_SCALAPACK)
    if (opts.use_gpu()) {
      slate_opts_.insert({slate::Option::Target, slate::Target::Devices});
      slate_opts_.insert({slate::Option::MethodLU, slate::MethodLU::CALU});
    }
    auto slateF11 = slate_matrix(F11_);
    // TODO get return value
    if (!this->dim_upd())
      slate::getrf(slateF11, slate_piv_, slate_opts_);
#else
    if (F11_.LU(piv))
      err_code = ReturnCode::ZERO_PIVOT;
#endif
    if (opts.replace_tiny_pivots()) {
      auto thresh = opts.pivot_threshold();
      long long nrep = 0;
      int prow = F11_.prow(), pcol = F11_.pcol();
      for (int i=0; i<F11_.rows(); i++) {
        int pr = F11_.rowg2p_fixed(i);
        if (pr != prow) continue;
        int pc = F11_.colg2p_fixed(i);
        if (pc != pcol) continue;
        auto& Fii = F11_.global_fixed(i,i);
        auto a = std::abs(Fii);
        if (a < thresh) {
          Fii = pivot_at_threshold(Fii, a, thresh);
          nrep++;
        }
      }
      add_replaced_pivots(nrep);
    }
    long long flops = LU_flops(F11_);
    if (this->dim_upd()) {
#if defined(STRUMPACK_USE_SLATE_SCALAPACK)
      auto slateF12 = slate_matrix(F12_);
      auto slateF21 = slate_matrix(F21_);
      auto slateF22 = slate_matrix(F22_);
      /// slate::getrs(slateF11, slate_piv_, slateF12, slate_opts_);
      slate::gesv(slateF11, slate_piv_, slateF12, slate_opts_);
      slate::gemm(scalar_t(-1.), slateF21, slateF12,
                  scalar_t(1.), slateF22, slate_opts_);
#else
      F12_.laswp(piv, true);
      trsm(Side::L, UpLo::L, Trans::N, Diag::U, scalar_t(1.), F11_, F12_);
      trsm(Side::R, UpLo::U, Trans::N, Diag::N, scalar_t(1.), F11_, F21_);
      gemm(Trans::N, Trans::N, scalar_t(-1.), F21_, F12_, scalar_t(1.), F22_);
#endif
      flops += gemm_flops(Trans::N, Trans::N, scalar_t(-1.), F21_, F12_, scalar_t(1.)) +
        trsm_flops(Side::L, scalar_t(1.), F11_, F12_) +
        trsm_flops(Side::R, scalar_t(1.), F11_, F21_);
    }
#if !defined(STRUMPACK_USE_SLATE_SCALAPACK)
    double condL = 0., condU = 0.;
    if (opts.selective_inversion() && !compressed_storage(opts) &&
        err_code == ReturnCode::SUCCESS)
      flops += invert_factors(opts, condL, condU);
#endif
    if (Comm().is_root() && opts.verbose()) {
      auto time = pf.elapsed();
      std::cout << "# DenseMPI factorization complete, "
#if defined(STRUMPACK_USE_SLATE_SCALAPACK)
                << (opts.use_gpu() ? "GPU enabled" : "GPU disabled")
#else
                << "no GPU support"
#endif
                << ", P=" << Comm().size() << ", T=" << params::num_threads
                << ": " << time << " seconds, "
                << flops*F11_.npactives() / 1.e9  << " GFLOPS, "
                << (float(flops)*F11_.npactives() / time) / 1.e9 << " GFLOP/s, "
                << " ds=" << this->dim_sep()
                << ", du=" << this->dim_upd();
#if defined(STRUMPACK_USE_SLATE_SCALAPACK)
      if (opts.selective_inversion())
        std::cout << ", no selective inversion with SLATE";
#else
      if (opts.selective_inversion()) {
        if (compressed_storage(opts))
          std::cout << ", no selective inversion of a compressed front";
        else
          print_inversion(std::cout, condL, condU);
      }
#endif
      std::cout << std::endl;
    }
    STRUMPACK_FULL_RANK_FLOPS(flops);
#if defined(STRUMPACK_USE_SLATE_SCALAPACK)
    STRUMPACK_FLOPS(flops);
#endif
    return err_code;
  }


#if defined(STRUMPACK_USE_SLATE_SCALAPACK)
  template<typename scalar_t,typename integer_t> slate::Matrix<scalar_t>
  FrontDenseMPI<scalar_t,integer_t>::slate_matrix(const DistM_t& M) const {
    return slate::Matrix<scalar_t>::fromScaLAPACK
      (M.rows(), M.cols(), const_cast<scalar_t*>(M.data()), M.ld(),
       M.MB(), M.nprows(), M.npcols(), M.grid()->Comm_active().comm());
  }
#endif

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontDenseMPI<scalar_t,integer_t>::multifrontal_factorization
  (const SpMat_t& A, const SPOptions<scalar_t>& opts,
   int etree_level, int task_depth) {
    ReturnCode err_code = ReturnCode::SUCCESS;
    if (visit(lchild_)) {
      auto el = lchild_->multifrontal_factorization
        (A, opts, etree_level+1, task_depth);
      if (el != ReturnCode::SUCCESS) err_code = el;
    }
    if (visit(rchild_)) {
      auto er = rchild_->multifrontal_factorization
        (A, opts, etree_level+1, task_depth);
      if (er != ReturnCode::SUCCESS) err_code = er;
    }
    build_front(A);
    if (etree_level == 0 && opts.write_root_front()) {
      auto Fs = F11_.gather();
      std::string fname = is_complex<scalar_t>() ?
        "Froot_colmajor_complex_" : "Froot_colmajor_real_";
      fname += (sizeof(typename RealType<scalar_t>::value_type) == 4) ?
        "single_" : "double_";
      fname += std::to_string(this->dim_sep()) + "x"
        + std::to_string(this->dim_sep()) + ".dat";
      std::ofstream f(fname, std::ios::out | std::ios::binary);
      f.write((char*)Fs.data(), Fs.rows()*Fs.cols()*sizeof(scalar_t));
      Comm().barrier();
    }
    if (lchild_) lchild_->release_work_memory();
    if (rchild_) rchild_->release_work_memory();
    if (this->schur_root_) return err_code;
    auto ef = partial_factorization(opts);
    if (ef != ReturnCode::SUCCESS) err_code = ef;
#if defined(STRUMPACK_USE_ZFP) || defined(STRUMPACK_USE_SZ3)
    compress(opts);
#endif
    compress_bitcomp(opts, etree_level);
    return err_code;
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::compress_bitcomp
  (const SPOptions<scalar_t>& opts, int etree_level) {
#if defined(STRUMPACK_USE_SLATE_SCALAPACK)
    (void)opts; (void)etree_level;  // (the solve's products are SLATE's)
#else
    const double tol = FrontDense<scalar_t,integer_t>::bitcomp_tol
      (opts, etree_level);
    if (tol <= 0 || !this->dim_sep() || !this->dim_upd() ||
        !grid()->active())
      return;
    // each rank's blocks, each within tol of its own largest entry (no
    // looser than of the whole panel's)
    if (F12_.lrows() && F12_.lcols())
      cF12_ = BitcompPanel<scalar_t>(F12_.dense_wrapper(), tol);
    if (F21_.lrows() && F21_.lcols())
      cF21_ = BitcompPanel<scalar_t>(F21_.dense_wrapper(), tol);
    F12_.clear();
    F21_.clear();
    bitcomp_ = true;
#endif
  }

  namespace {
    // a sum over the scope of the BLACS grid ctxt ('A' all, 'R' this
    // process row), left on all of it (complex as pairs of reals)
    template<typename scalar_t> void
    grid_sum(int ctxt, char scope, DenseMatrix<scalar_t>& a) {
      using real_t = typename RealType<scalar_t>::value_type;
      constexpr int per = sizeof(scalar_t) / sizeof(real_t);
      if (!a.rows() || !a.cols()) return;
      scalapack::gsum2d(ctxt, scope, ' ', a.rows()*per, a.cols(),
                        reinterpret_cast<real_t*>(a.data()), a.ld()*per,
                        -1, -1);
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::mult_sub_bitcomp
  (const BitcompPanel<scalar_t>& cA, int m, int n,
   const DistM_t& x, DistM_t& y) const {
    if (!x.fixed() || !y.fixed())
      throw std::logic_error
        ("FrontDenseMPI: a compressed product needs the default blocks");
    const auto g = grid();
    const int k = x.cols(), MB = DistM_t::default_MB, NB = DistM_t::default_NB,
      pr = g->prow(), pc = g->pcol(), npr = g->nprows(), npc = g->npcols();
    // x on every process: its entries where they are, zeros elsewhere,
    // summed (the fronts kept dense are small)
    DenseM_t xg(n, k);
    xg.zero();
    for (int c=0; c<x.lcols(); c++) {
      const int gc = x.coll2g(c);
      for (int r=0; r<x.lrows(); r++)
        xg(x.rowl2g(r), gc) = x(r, c);
    }
    grid_sum(g->ctxt(), 'A', xg);
    // this rank's block times x's rows of its columns, summed over the
    // process row, whose rows are y's rows here
    const int lr = scalapack::numroc(m, MB, pr, 0, npr),
      lc = scalapack::numroc(n, NB, pc, 0, npc);
    DenseM_t s(lr, k);
    s.zero();
    if (lr && lc && cA.active()) {
      DenseM_t xJ(lc, k);
      for (int c=0; c<k; c++)
        for (int j=0; j<lc; j++)
          xJ(j, c) = xg(indxl2g(j+1, NB, pc, 0, npc) - 1, c);
      cA.mult_sub(xJ, s);  // s = -A x
    }
    grid_sum(g->ctxt(), 'R', s);
    assert(y.lrows() == 0 || y.lrows() == lr);
    for (int c=0; c<y.lcols(); c++) {
      const int gc = y.coll2g(c);
      for (int r=0; r<y.lrows(); r++)
        y(r, c) += s(r, gc);
    }
  }

#if defined(STRUMPACK_USE_ZFP) || defined(STRUMPACK_USE_SZ3)
  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::compress
  (const SPOptions<scalar_t>& opts) {
    if (compressed_storage(opts)) {
      auto prec = opts.lossy_precision();
      auto acc = opts.lossy_accuracy();
      F11c_ = LossyMatrix<scalar_t>(F11_.dense_wrapper(), prec, acc);
      F12c_ = LossyMatrix<scalar_t>(F12_.dense_wrapper(), prec, acc);
      F21c_ = LossyMatrix<scalar_t>(F21_.dense_wrapper(), prec, acc);
      F11_.clear();
      F12_.clear();
      F21_.clear();
      compressed_ = true;
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::decompress
  (DistM_t& F11, DistM_t& F12, DistM_t& F21) const {
    if (this->dim_sep()) {
      auto wF11 = F11.dense_wrapper();
      F11c_.decompress(wF11);
      if (this->dim_upd()) {
        auto wF12 = F12.dense_wrapper();
        F12c_.decompress(wF12);
        auto wF21 = F21.dense_wrapper();
        F21c_.decompress(wF21);
      }
    }
  }
#endif

  // PDTRSM for the narrow right-hand sides of the solve phase: same
  // result, fewer and cheaper messages (see dense/DistTrsmNarrow.hpp)
  template<typename scalar_t> static bool
  trsm_narrow(UpLo ul, Diag d, const DistributedMatrix<scalar_t>& A,
              DistributedMatrix<scalar_t>& B,
              std::shared_ptr<trsmnarrow::Cache>* cache) {
    if constexpr (std::is_same<scalar_t,double>::value) {
      const auto g = A.grid();
      const int m = B.rows(), n = B.cols(), nb = B.MB();
      if (!g || !g->active() || A.rows() != m || A.cols() != m || n < 1 ||
          A.ctxt() != B.ctxt() || A.I() != 1 || A.J() != 1 ||
          B.I() != 1 || B.J() != 1 || A.MB() != nb || A.NB() != nb ||
          B.NB() != nb || A.desc()[6] || A.desc()[7] || B.desc()[6] ||
          B.desc()[7] ||
          !trsmnarrow::applicable(m, n, nb, g->nprows(), g->npcols()))
        return false;
      trsmnarrow::Grid tg{g->nprows(), g->npcols(), g->prow(), g->pcol(),
                          g->ctxt(), g->Comm_active().comm()};
      trsmnarrow::Solver s(tg, ul == UpLo::U, d == Diag::U);
      if (cache) {
        if (!*cache) *cache = std::make_shared<trsmnarrow::Cache>();
        s.cache_ = cache->get();
      }
      s.solve(m, n, nb, A.data(), A.desc()[8], B.data(), B.desc()[8]);
      return true;
    } else return false;
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::fwd_solve_phase2
  (const DistM_t& F11, const DistM_t& F12, const DistM_t& F21,
   DistM_t& b, DistM_t& bupd) const {
    if (!grid()->active()) return;
    TIMER_TIME(TaskType::SOLVE_LOWER, 0, t_s);
#if defined(STRUMPACK_USE_SLATE_SCALAPACK)
    if (this->dim_sep()) {
      auto sbloc = slate_matrix(b);
      auto slateF11 = slate_matrix(F11);
      // there is a bug in SLATE's gemmA (when the A matrix is large
      // and the C matrix is small) for SLATE <= 20220700
#if SLATE_VERSION > 20220700
      auto& slopts = slate_opts_;
#else // run on host
      std::map<slate::Option, slate::Value> slopts;
#endif
      slate::getrs
        (slateF11, const_cast<slate::Pivots&>(slate_piv_), sbloc, slopts);
      // TODO count flops
      if (this->dim_upd()) {
        auto sbupd = slate_matrix(bupd);
        auto slateF21 = slate_matrix(F21);
        slate::gemm
          (scalar_t(-1.), slateF21, sbloc, scalar_t(1.), sbupd, slopts);
        // TODO count flops
      }
    }
#else
    if (this->dim_sep()) {
      if (!laswp_plan_.ready()) laswp_plan_ = F11.laswp_plan(piv);
      b.laswp(laswp_plan_);
      if (inverted_L_)
        trmm(Side::L, UpLo::L, Trans::N, Diag::U, scalar_t(1.), F11, b);
      else if (b.cols() == 1)
        trsv(UpLo::L, Trans::N, Diag::U, F11, b);
      else if (!trsm_narrow(UpLo::L, Diag::U, F11, b,
                            &F11 == &F11_ ? &trsm_cache_[0] : nullptr))
        trsm(Side::L, UpLo::L, Trans::N, Diag::U, scalar_t(1.), F11, b);
      if (this->dim_upd()) {
        if (bitcomp_)
          mult_sub_bitcomp(cF21_, this->dim_upd(), this->dim_sep(), b, bupd);
        else if (b.cols() == 1 && !inverted_L_)
          gemv(Trans::N, scalar_t(-1.), F21, b, scalar_t(1.), bupd);
        else
          gemm(Trans::N, Trans::N, scalar_t(-1.), F21, b, scalar_t(1.), bupd);
      }
    }
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::forward_multifrontal_solve
  (DenseM_t& bloc, DistM_t* bdist, DistM_t& bupd, DenseM_t&,
   int etree_level) const {
    DistM_t CBl, CBr;
    DenseM_t seqCBl, seqCBr;
    if (visit(lchild_))
      lchild_->forward_multifrontal_solve
        (bloc, bdist, CBl, seqCBl, etree_level);
    if (visit(rchild_))
      rchild_->forward_multifrontal_solve
        (bloc, bdist, CBr, seqCBr, etree_level);
    DistM_t& b = bdist[this->sep_];
    bupd = DistM_t(grid(), this->dim_upd(), b.cols());
    bupd.zero();
    this->extend_add_b(b, bupd, CBl, CBr, seqCBl, seqCBr);
#if defined(STRUMPACK_USE_ZFP) || defined(STRUMPACK_USE_SZ3)
    if (compressed_) {
      const auto dupd = this->dim_upd();
      const auto dsep = this->dim_sep();
      DistM_t F11(grid(), dsep, dsep), F12(grid(), dsep, dupd),
        F21(grid(), dupd, dsep);
      decompress(F11, F12, F21);
      fwd_solve_phase2(F11, F12, F21, b, bupd);
    } else
#endif
      if (!this->schur_root_)
        fwd_solve_phase2(F11_, F12_, F21_, b, bupd);
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::bwd_solve_phase1
  (const DistM_t& F11, const DistM_t& F12, const DistM_t& F21,
   DistM_t& y, DistM_t& yupd) const {
    if (!grid()->active()) return;
#if defined(STRUMPACK_USE_SLATE_SCALAPACK) // && (SLATE_VERSION > 20220700)
    if (this->dim_sep()) {
      if (this->dim_upd()) {
#if SLATE_VERSION > 20220700
        auto& slopts = slate_opts_;
#else // run on host
        std::map<slate::Option, slate::Value> slopts;
#endif
        TIMER_TIME(TaskType::SOLVE_UPPER, 0, t_s);
        auto sy = slate_matrix(y);
        auto syupd = slate_matrix(yupd);
        auto slateF12 = slate_matrix(F12);
        slate::gemm
          (scalar_t(-1.), slateF12, syupd, scalar_t(1.), sy, slopts);
        // TODO count flops
      }
    }
#else
    if (this->dim_sep()) {
      TIMER_TIME(TaskType::SOLVE_UPPER, 0, t_s);
      if (this->dim_upd()) {
        if (bitcomp_)
          mult_sub_bitcomp(cF12_, this->dim_sep(), this->dim_upd(), yupd, y);
        else if (y.cols() == 1 && !inverted_U_)
          gemv(Trans::N, scalar_t(-1.), F12, yupd, scalar_t(1.), y);
        else
          gemm(Trans::N, Trans::N, scalar_t(-1.), F12, yupd, scalar_t(1.), y);
      }
      if (inverted_U_)
        trmm(Side::L, UpLo::U, Trans::N, Diag::N, scalar_t(1.), F11, y);
      else if (y.cols() == 1)
        trsv(UpLo::U, Trans::N, Diag::N, F11, y);
      else if (!trsm_narrow(UpLo::U, Diag::N, F11, y,
                            &F11 == &F11_ ? &trsm_cache_[1] : nullptr))
        trsm(Side::L, UpLo::U, Trans::N, Diag::N, scalar_t(1.), F11, y);
    }
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::backward_multifrontal_solve
  (DenseM_t& yloc, DistM_t* ydist, DistM_t& yupd, DenseM_t&,
   int etree_level) const {
    DistM_t& y = ydist[this->sep_];
#if defined(STRUMPACK_USE_ZFP) || defined(STRUMPACK_USE_SZ3)
    if (compressed_) {
      const auto dupd = this->dim_upd();
      const auto dsep = this->dim_sep();
      DistM_t F11(grid(), dsep, dsep), F12(grid(), dsep, dupd),
        F21(grid(), dupd, dsep);
      decompress(F11, F12, F21);
      bwd_solve_phase1(F11, F12, F21, y, yupd);
    } else
#endif
      if (!this->schur_root_)
        bwd_solve_phase1(F11_, F12_, F21_, y, yupd);
    DistM_t CBl, CBr;
    DenseM_t seqCBl, seqCBr;
    this->extract_b(y, yupd, CBl, CBr, seqCBl, seqCBr);
    if (visit(lchild_))
      lchild_->backward_multifrontal_solve
        (yloc, ydist, CBl, seqCBl, etree_level);
    if (visit(rchild_))
      rchild_->backward_multifrontal_solve
        (yloc, ydist, CBr, seqCBr, etree_level);
  }

  /**
   * Note that B should be defined on the same context as used in this
   * front. This simplifies communication.
   */
  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::extract_CB_sub_matrix_2d
  (const VecVec_t& I, const VecVec_t& J, std::vector<DistM_t>& B) const {
    if (Comm().is_null() || !this->dim_upd()) return;
    // TIMER_TIME(TaskType::HSS_EXTRACT_SCHUR, 3, t_ex_schur);
    auto nB = I.size();
    std::vector<std::vector<std::size_t>> lI(nB), lJ(nB), oI(nB), oJ(nB);
    std::vector<std::vector<scalar_t>> sbuf(this->P());
    using ExtAdd = ExtendAdd<scalar_t,integer_t>;
    for (std::size_t i=0; i<nB; i++) {
      this->find_upd_indices(I[i], lI[i], oI[i]);
      this->find_upd_indices(J[i], lJ[i], oJ[i]);
      ExtAdd::extract_copy_to_buffers
        (F22_, lI[i], lJ[i], oI[i], oJ[i], B[i], sbuf);
    }
    std::vector<scalar_t,NoInit<scalar_t>> rbuf;
    std::vector<scalar_t*> pbuf;
    {
      TIMER_TIME(TaskType::GET_SUBMATRIX_2D_A2A, 2, t_a2a);
      Comm().all_to_all_v(sbuf, rbuf, pbuf);
    }
    for (std::size_t i=0; i<nB; i++)
      ExtAdd::extract_copy_from_buffers
        (B[i], lI[i], lJ[i], oI[i], oJ[i], F22_, pbuf);
  }

  /**
   *  Sr = F22 * R
   *  Sc = F22^* * R
   */
  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::sample_CB
  (const DistM_t& R, DistM_t& Sr, DistM_t& Sc, F_t* pa) const {
    if (F11_.active() || F22_.active()) {
      auto b = R.cols();
      Sr = DistM_t(grid(), this->dim_upd(), b);
      Sc = DistM_t(grid(), this->dim_upd(), b);
      gemm(Trans::N, Trans::N, scalar_t(1.), F22_, R, scalar_t(0.), Sr);
      gemm(Trans::C, Trans::N, scalar_t(1.), F22_, R, scalar_t(0.), Sc);
      STRUMPACK_CB_SAMPLE_FLOPS
        (gemm_flops(Trans::N, Trans::N, scalar_t(1.), F22_, R, scalar_t(0.)) +
         gemm_flops(Trans::C, Trans::N, scalar_t(1.), F22_, R, scalar_t(0.)));
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::sample_CB
  (Trans op, const DistM_t& R, DistM_t& S, F_t* pa) const {
    if (F11_.active() || F22_.active()) {
      auto b = R.cols();
      S = DistM_t(grid(), this->dim_upd(), b);
      TIMER_TIME(TaskType::F22_MULT, 1, t_f22mult);
      gemm(op, Trans::N, scalar_t(1.), F22_, R, scalar_t(0.), S);
      TIMER_STOP(t_f22mult);
      STRUMPACK_CB_SAMPLE_FLOPS
        (gemm_flops(op, Trans::N, scalar_t(1.), F22_, R, scalar_t(0.)));
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontDenseMPI<scalar_t,integer_t>::delete_factors() {
    if (visit(lchild_)) lchild_->delete_factors();
    if (visit(rchild_)) rchild_->delete_factors();
    laswp_plan_ = LaswpPlan();
    trsm_cache_[0].reset();
    trsm_cache_[1].reset();
    inverted_L_ = inverted_U_ = false;
    F11_ = DistM_t();
    F12_ = DistM_t();
    F21_ = DistM_t();
    F22_ = DistM_t();
    cF12_ = BitcompPanel<scalar_t>();
    cF21_ = BitcompPanel<scalar_t>();
    bitcomp_ = false;
    piv = std::vector<int>();
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontDenseMPI<scalar_t,integer_t>::matrix_inertia
  (const DistM_t& F, integer_t& neg, integer_t& zero, integer_t& pos) const {
    using real_t = typename RealType<scalar_t>::value_type;
    int prow = F.prow(), pcol = F.pcol();
    for (int i=0; i<F.rows(); i++) {
      int pr = F.rowg2p_fixed(i);
      if (pr != prow) continue;
      int pc = F.colg2p_fixed(i);
      if (pc != pcol) continue;
      if (piv[F.rowg2l(i)] != int(i+1))
        return ReturnCode::INACCURATE_INERTIA;
      real_t Fii = std::real(F.global(i,i));
      if (Fii > real_t(0.)) pos++;
      else if (Fii < real_t(0.)) neg++;
      else if (Fii == real_t(0.)) zero++;
      else std::cerr << "F(" << i << "," << i << ")=" << Fii << std::endl;
    }
    return ReturnCode::SUCCESS;
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontDenseMPI<scalar_t,integer_t>::node_inertia
  (integer_t& neg, integer_t& zero, integer_t& pos) const {
    if (!this->dim_sep() || !grid()->active())
      return ReturnCode::SUCCESS;
#if defined(STRUMPACK_USE_ZFP) || defined(STRUMPACK_USE_SZ3)
    if (compressed_) {
      DistM_t F11(grid(), this->dim_sep(), this->dim_sep());
      auto f = F11.dense_wrapper();
      F11c_.decompress(f);
      return matrix_inertia(F11, neg, zero, pos);
    }
#endif
    return matrix_inertia(F11_, neg, zero, pos);
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontDenseMPI<scalar_t,integer_t>::node_subnormals
  (std::size_t& ns, std::size_t& nz) const {
    const auto dsep = this->dim_sep();
    if (!dsep || !grid()->active())
      return ReturnCode::SUCCESS;
#if defined(STRUMPACK_USE_ZFP) || defined(STRUMPACK_USE_SZ3)
    if (compressed_) {
      if (dsep) {
        DistM_t F11(grid(), dsep, dsep);
        auto wF11 = F11.dense_wrapper();
        F11c_.decompress(wF11);
        ns += wF11.subnormals();
        nz += wF11.zeros();
        const auto dupd = this->dim_upd();
        if (dupd) {
          DistM_t F12(grid(), dsep, dupd), F21(grid(), dupd, dsep);
          auto wF12 = F12.dense_wrapper();
          auto wF21 = F21.dense_wrapper();
          F12c_.decompress(wF12);
          F21c_.decompress(wF21);
          ns += wF12.subnormals() + wF21.subnormals();
          nz += wF12.zeros() + wF21.zeros();
        }
      }
      return ReturnCode::SUCCESS;
    }
#endif
    ns += F11_.subnormals() + F12_.subnormals() + F21_.subnormals();
    nz += F11_.zeros() + F12_.zeros() + F21_.zeros();
    return ReturnCode::SUCCESS;
  }

  // explicit template instantiations
  template class FrontDenseMPI<float,int>;
  template class FrontDenseMPI<double,int>;
  template class FrontDenseMPI<std::complex<float>,int>;
  template class FrontDenseMPI<std::complex<double>,int>;

  template class FrontDenseMPI<float,long int>;
  template class FrontDenseMPI<double,long int>;
  template class FrontDenseMPI<std::complex<float>,long int>;
  template class FrontDenseMPI<std::complex<double>,long int>;

  template class FrontDenseMPI<float,long long int>;
  template class FrontDenseMPI<double,long long int>;
  template class FrontDenseMPI<std::complex<float>,long long int>;
  template class FrontDenseMPI<std::complex<double>,long long int>;

} // end namespace strumpack
