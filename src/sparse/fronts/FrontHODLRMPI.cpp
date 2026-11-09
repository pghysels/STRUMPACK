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
#include "StrumpackParameters.hpp"
#include "FrontHODLRMPI.hpp"
#include "FrontH2Only.hpp"
#include "BPACK/BPACKWrapper.hpp"
#include "FrontHODLR.hpp"
#include "FrontBLRMPI.hpp"
#include "ExtendAdd.hpp"
#include "BLR/BLRExtendAdd.hpp"
#include "FrontHODLRSchurDevice.hpp"

#include <numeric>
#include <sstream>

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
  FrontHODLRMPI<scalar_t,integer_t>::FrontHODLRMPI
  (integer_t sep, integer_t sep_begin, integer_t sep_end,
   std::vector<integer_t>& upd, const MPIComm& comm, int total_procs)
    : FrontMPI<scalar_t,integer_t>
    (sep, sep_begin, sep_end, upd, comm, total_procs) {
  }

  template<typename scalar_t,typename integer_t>
  FrontHODLRMPI<scalar_t,integer_t>::~FrontHODLRMPI() {
#if defined(STRUMPACK_COUNT_FLOPS)
    auto HOD_mem =
      F11_.get_stat("Mem_Fill") + F11_.get_stat("Mem_Factor")
      + F12_.get_stat("Mem_Fill") + F21_.get_stat("Mem_Fill");
    if (F22_) HOD_mem += F22_->get_stat("Mem_Fill");
    STRUMPACK_SUB_MEMORY(HOD_mem*1.e6);
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::release_work_memory() {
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
  FrontHODLRMPI<scalar_t,integer_t>::CB_mult
  (Trans op, const DistM_t& R, DistM_t& S) const {
    F22_->mult(op, R, S);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::CB_extract
  (const VecVec_t& I, const VecVec_t& J, std::vector<DistM_t>& B) const {
    F22_->extract_elements(I, J, B);
  }

  template<typename scalar_t,typename integer_t> DistributedMatrix<scalar_t>
  FrontHODLRMPI<scalar_t,integer_t>::get_dense_CB() const {
    auto dupd = dim_upd();
    DistM_t dF22(grid(), dupd, dupd), eye(grid(), dupd, dupd);
    eye.eye();
    CB_mult(Trans::N, eye, dF22);
    return dF22;
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::extend_add_copy_to_buffers
  (std::vector<std::vector<scalar_t>>& sbuf, const FMPI_t* pa) const {
    if (!dim_upd()) return;
    if (Comm().is_null()) return;
    auto dF22 = get_dense_CB();
    ExtendAdd<scalar_t,integer_t>::extend_add_copy_to_buffers
      (dF22, sbuf, pa, this->upd_to_parent(pa));
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::extadd_blr_copy_to_buffers
  (std::vector<std::vector<scalar_t>>& sbuf, const FBLRMPI_t* pa) const {
    if (!dim_upd()) return;
    if (Comm().is_null()) return;
    auto dF22 = get_dense_CB();
    BLR::BLRExtendAdd<scalar_t,integer_t>::copy_to_buffers
      (dF22, sbuf, pa, this->upd_to_parent(pa));
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::extadd_blr_copy_to_buffers_col
  (std::vector<std::vector<scalar_t>>& sbuf, const FBLRMPI_t* pa,
  integer_t begin_col, integer_t end_col, const SPOptions<scalar_t>& opts) const {
    if (!dim_upd()) return;
    if (Comm().is_null()) return;
    auto dF22 = get_dense_CB();
    BLR::BLRExtendAdd<scalar_t,integer_t>::copy_to_buffers_col
      (dF22, sbuf, pa, this->upd_to_parent(pa), begin_col, end_col);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::extadd_blr_copy_from_buffers
  (BLRMPI_t& F11, BLRMPI_t& F12, BLRMPI_t& F21, BLRMPI_t& F22,
   scalar_t** pbuf, const FBLRMPI_t* pa) const {
    BLR::BLRExtendAdd<scalar_t,integer_t>::copy_from_buffers
      (F11, F12, F21, F22, pbuf, pa, this);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::extadd_blr_copy_from_buffers_col
  (BLRMPI_t& F11, BLRMPI_t& F12, BLRMPI_t& F21, BLRMPI_t& F22,
   scalar_t** pbuf, const FBLRMPI_t* pa,
   integer_t begin_col, integer_t end_col) const {
    BLR::BLRExtendAdd<scalar_t,integer_t>::copy_from_buffers_col
      (F11, F12, F21, F22, pbuf, pa, this, begin_col, end_col);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::sample_CB
  (Trans op, const DistM_t& R, DistM_t& S, F_t* pa) const {
    if (!dim_upd()) return;
    if (Comm().is_null()) return;
    S = DistM_t(grid(), dim_upd(), R.cols());
    TIMER_TIME(TaskType::F22_MULT, 2, t_sprod);
    CB_mult(op, R, S);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::sample_children_CB
  (Trans op, const DistM_t& R, DistM_t& S) {
    if (!lchild_ && !rchild_) return;
    DistM_t Sl, Sr, Rl, Rr;
    DenseM_t seqSl, seqSr, seqRl, seqRr;
    if (lchild_) {
      lchild_->extract_from_R2D(R, Rl, seqRl, this, visit(lchild_));
      seqSl = DenseM_t(seqRl.rows(), seqRl.cols());
      seqSl.zero();
    }
    if (rchild_) {
      rchild_->extract_from_R2D(R, Rr, seqRr, this, visit(rchild_));
      seqSr = DenseM_t(seqRr.rows(), seqRr.cols());
      seqSr.zero();
    }
    if (visit(lchild_)) lchild_->sample_CB(op, Rl, Sl, seqRl, seqSl, this);
    if (visit(rchild_)) rchild_->sample_CB(op, Rr, Sr, seqRr, seqSr, this);
    std::vector<std::vector<scalar_t>> sbuf(this->P());
    if (visit(lchild_)) lchild_->skinny_ea_to_buffers(Sl, seqSl, sbuf, this);
    if (visit(rchild_)) rchild_->skinny_ea_to_buffers(Sr, seqSr, sbuf, this);
    std::vector<scalar_t,NoInit<scalar_t>> rbuf;
    std::vector<scalar_t*> pbuf;
    Comm().all_to_all_v(sbuf, rbuf, pbuf);
    if (lchild_)
      lchild_->skinny_ea_from_buffers(S, pbuf.data(), this);
    if (rchild_)
      rchild_->skinny_ea_from_buffers
        (S, pbuf.data()+this->master(rchild_), this);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::extract_CB_sub_matrix_2d
  (const VecVec_t& I, const VecVec_t& J, std::vector<DistM_t>& B) const {
    if (Comm().is_null() || !dim_upd()) return;
    // TIMER_TIME(TaskType::HSS_EXTRACT_SCHUR, 3, t_ex_schur);
    auto& xp = extract2d_profile();
    double t_xp = MPI_Wtime();
    auto xlap = [&](double& into) {
      const double now = MPI_Wtime();
      into += now - t_xp;
      t_xp = now;
    };
    auto nB = I.size();
    std::vector<std::vector<std::size_t>> lI(nB), lJ(nB), oI(nB), oJ(nB);
    std::vector<DistM_t> Bloc(nB);
    for (std::size_t i=0; i<nB; i++) {
      this->find_upd_indices(I[i], lI[i], oI[i]);
      this->find_upd_indices(J[i], lJ[i], oJ[i]);
#if defined(STRUMPACK_PERMUTE_CB)
      if (CB_perm_.size() == std::size_t(this->dim_upd())) {
        for (auto& li : lI[i]) li = CB_perm_[li];
        for (auto& lj : lJ[i]) lj = CB_perm_[lj];
      }
#endif
      Bloc[i] = DistM_t(grid(), lI[i].size(), lJ[i].size());
      xp.cb_entries += double(lI[i].size()) * lJ[i].size();
    }
    xlap(xp.cb_find);
    {
      TIMER_TIME(TaskType::EXTRACT_ELEMS, 2, t_a2a);
      CB_extract(lI, lJ, Bloc);
    }
    xlap(xp.cb_extract);
    // The repack, batched over the call's blocks: per block,
    // extend_copy_to_buffers allocates destination maps and a count vector
    // and sweeps a reserve over the ranks, and the collective rounds hand
    // over millions of small blocks, so those overheads measured 1057
    // rank-seconds at 200^3 against 12 for serving the entries themselves.
    // One scratch allocation, one count pass, one reserve; the
    // per-destination order (blocks in order, column major within one) is
    // the same, so the receiving side is unchanged.
    const int nP = this->P();
    std::vector<std::vector<scalar_t>> sbuf(nP);
    {
      const auto MB = DistM_t::default_MB;
      std::size_t ndest = 0;
      for (std::size_t i=0; i<nB; i++) {
        const auto& F = Bloc[i];
        if (F.active() && F.lrows() && F.lcols())
          ndest += F.lrows() + F.lcols();
      }
      std::vector<int> dest(ndest);
      std::vector<std::size_t> cnt(nP);
      std::size_t at = 0;
      for (std::size_t i=0; i<nB; i++) {
        const auto& F = Bloc[i];
        if (!(F.active() && F.lrows() && F.lcols())) continue;
        const int lr = F.lrows(), lc = F.lcols();
        int *destr = dest.data() + at, *destc = destr + lr;
        at += lr + lc;
        const int prows = B[i].nprows(), pcols = B[i].npcols();
        for (int r=0; r<lr; r++)
          destr[r] = (oI[i][F.rowl2g_fixed(r)] / MB) % prows;
        for (int c=0; c<lc; c++)
          destc[c] = ((oJ[i][F.coll2g_fixed(c)] / MB) % pcols) * prows;
        for (int c=0; c<lc; c++)
          for (int r=0; r<lr; r++)
            cnt[destr[r]+destc[c]]++;
      }
      for (int p=0; p<nP; p++) sbuf[p].reserve(cnt[p]);
      at = 0;
      for (std::size_t i=0; i<nB; i++) {
        const auto& F = Bloc[i];
        if (!(F.active() && F.lrows() && F.lcols())) continue;
        const int lr = F.lrows(), lc = F.lcols();
        const int *destr = dest.data() + at, *destc = destr + lr;
        at += lr + lc;
        for (int c=0; c<lc; c++)
          for (int r=0; r<lr; r++)
            sbuf[destr[r]+destc[c]].push_back(F(r,c));
      }
    }
    std::vector<scalar_t,NoInit<scalar_t>> rbuf;
    std::vector<scalar_t*> pbuf;
    xlap(xp.cb_repack);
    {
      TIMER_TIME(TaskType::GET_SUBMATRIX_2D_A2A, 2, t_a2a);
      Comm().all_to_all_v(sbuf, rbuf, pbuf);
    }
    xlap(xp.cb_route);
    for (std::size_t i=0; i<nB; i++)
      ExtendAdd<scalar_t,integer_t>::extend_copy_from_buffers
        (B[i], oI[i], oJ[i], Bloc[i], pbuf);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::extract_CB_parts
  (const VecVec_t& I, const VecVec_t& J, const std::vector<int>& lands,
   std::vector<DenseM_t>& B) const {
    B.clear();
    B.resize(I.size());
    if (Comm().is_null() || !dim_upd()) return;
    auto& xp = extract2d_profile();
    double t_xp = MPI_Wtime();
    auto xlap = [&](double& into) {
      const double now = MPI_Wtime();
      into += now - t_xp;
      t_xp = now;
    };
    // the blocks meeting the update set, in it (a thread a block, then
    // those in order)
    const std::size_t nk = I.size();
    VecVec_t li(nk), lj(nk);
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t k=0; k<nk; k++) {
      std::vector<std::size_t> oi, oj;
      this->find_upd_indices(I[k], li[k], oi);
      if (li[k].empty()) continue;
      this->find_upd_indices(J[k], lj[k], oj);
#if defined(STRUMPACK_PERMUTE_CB)
      if (CB_perm_.size() == std::size_t(dim_upd())) {
        for (auto& i : li[k]) i = CB_perm_[i];
        for (auto& j : lj[k]) j = CB_perm_[j];
      }
#endif
    }
    std::vector<std::size_t> of;
    VecVec_t lI, lJ;
    std::vector<int> owner;
    for (std::size_t k=0; k<nk; k++) {
      if (li[k].empty() || lj[k].empty()) continue;
      xp.cb_entries += double(li[k].size()) * lj[k].size();
      of.push_back(k);
      owner.push_back(lands[k]);
      lI.push_back(std::move(li[k]));
      lJ.push_back(std::move(lj[k]));
    }
    xlap(xp.cb_find);
    if (of.empty()) return;
    std::vector<DenseM_t> Y;
    {
      TIMER_TIME(TaskType::EXTRACT_ELEMS, 2, t_a2a);
      // each part straight onto its rank (ButterflyPACK's 1x1 layout):
      // over this front's grid it went to the tiles first, then was
      // repacked and sent over the grid again before the parent sent it on
      F22_->extract_elements_owned(lI, lJ, owner, Y);
    }
    const int rank = Comm().rank();
    for (std::size_t q=0; q<of.size(); q++)
      if (owner[q] == rank) B[of[q]] = std::move(Y[q]);
    xlap(xp.cb_extract);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::extract_sketch_2d
  (const SpMat_t& A, const VecVec_t& I, const VecVec_t& J,
   const std::vector<bpack::SketchOmega>& W, std::vector<DistMW_t>& Y,
   const std::vector<int>& owner, bool transposed) const {
    auto& xp = extract2d_profile();
    xp.sk_calls += 1;
    double t_xp = MPI_Wtime();
    auto xlap = [&](double& into) {
      const double now = MPI_Wtime();
      into += now - t_xp;
      t_xp = now;
    };
    const std::size_t nk = I.size();
    // the blocks: A(I, J), or A(J, I) with W over its columns
    const VecVec_t& R = transposed ? J : I;
    const VecVec_t& C = transposed ? I : J;
    // W[k]'s entries by their position among I[k] (wstart[k][p] to
    // wstart[k][p+1]), and this rank's partial sketches, d x |J[k]|, with
    // the columns its pieces reach
    std::vector<std::vector<int>> wstart(nk), wdest(nk);
    std::vector<std::vector<double>> wval(nk);
    for (std::size_t k=0; k<nk; k++) {
      const auto& w = W[k];
      auto& st = wstart[k];
      st.assign(I[k].size()+1, 0);
      for (int r : w.row) st[r+1]++;
      for (std::size_t p=0; p<I[k].size(); p++) st[p+1] += st[p];
      wdest[k].resize(w.row.size());
      wval[k].resize(w.row.size());
      std::vector<int> fill(st.begin(), st.end()-1);
      for (std::size_t e=0; e<w.row.size(); e++) {
        const int at = fill[w.row[e]]++;
        wdest[k][at] = w.dest[e];
        wval[k][at] = w.val[e];
      }
      xp.sk_entries += double(I[k].size()) * J[k].size();
    }
    xp.sk_requests += nk;
    std::vector<DenseM_t> Yp(nk);
    std::vector<std::vector<char>> hit(nk);
    // values of block k into this rank's partial sketch: each(add) calls
    // add(i, j, x) for its value x at row i and column j of the block
    auto sketch = [&](std::size_t k, const auto& each) {
      if (!W[k].d) return;
      if (hit[k].empty()) {
        Yp[k] = DenseM_t(W[k].d, J[k].size());
        Yp[k].zero();
        hit[k].assign(J[k].size(), 0);
      }
      auto& Yk = Yp[k];
      auto& h = hit[k];
      const auto& st = wstart[k];
      const auto& wd = wdest[k];
      const auto& wv = wval[k];
      // (W is over I: the block's rows, or with transposed its columns)
      each([&](int i, int j, scalar_t x) {
        if (x == scalar_t(0)) return;
        const int p = transposed ? j : i, q = transposed ? i : j;
        if (st[p] == st[p+1]) return;
        h[q] = 1;
        for (int e=st[p]; e<st[p+1]; e++)
          Yk(wd[e], q) += scalar_t(wv[e]) * x;
      });
    };
    // the lr x lc values v(r, c) of block k at its rows rp[r] and columns
    // cp[c]
    auto sketch_piece = [&](std::size_t k, const std::vector<int>& rp,
                            const std::vector<int>& cp, const auto& v) {
      const int lr = rp.size(), lc = cp.size();
      if (!lr || !lc) return;
      sketch(k, [&](const auto& add) {
        for (int c=0; c<lc; c++)
          for (int r=0; r<lr; r++) add(rp[r], cp[c], v(r, c));
      });
    };
    auto local_positions = [](const DistM_t& F, std::vector<int>& rp,
                              std::vector<int>& cp) {
      rp.resize(F.lrows());
      cp.resize(F.lcols());
      for (int r=0; r<F.lrows(); r++) rp[r] = F.rowl2g(r);
      for (int c=0; c<F.lcols(); c++) cp[c] = F.coll2g(c);
    };
    // (one set of pieces: a block's at most once, so in parallel over them)
    auto sketch_pieces = [&](const std::vector<DistM_t>& Bd,
                             const std::vector<DenseM_t>& Bs) {
#pragma omp parallel for schedule(dynamic, 1)
      for (std::size_t k=0; k<Bd.size(); k++) {
        const auto& F = Bd[k];
        if (!F.active() || !F.lrows() || !F.lcols()) continue;
        std::vector<int> rp, cp;
        local_positions(F, rp, cp);
        sketch_piece(k, rp, cp, [&](int r, int c) { return F(r, c); });
      }
#pragma omp parallel for schedule(dynamic, 1)
      for (std::size_t k=0; k<Bs.size(); k++) {
        const auto& F = Bs[k];
        std::vector<int> rp(F.rows()), cp(F.cols());
        std::iota(rp.begin(), rp.end(), 0);
        std::iota(cp.begin(), cp.end(), 0);
        sketch_piece(k, rp, cp, [&](int r, int c) { return F(r, c); });
      }
    };
    for (auto* ch : {lchild_.get(), rchild_.get()}) {
      if (!visit(ch)) continue;
      // an H2 child sketches its contribution where it is, each request's
      // sketch whole on one of its ranks
      auto hc = dynamic_cast<const FrontHODLRMPI<scalar_t,integer_t>*>(ch);
      auto sc = dynamic_cast<const FrontH2Only<scalar_t,integer_t>*>(ch);
      std::vector<CBSketch> sks;
      if ((hc && hc->CB_sketches(I, J, W, transposed, sks)) ||
          (sc && sc->CB_sketches(I, J, W, transposed, sks))) {
        xlap(xp.sk_children);
#pragma omp parallel for schedule(dynamic, 1)
        for (std::size_t q=0; q<sks.size(); q++) {
          const auto& sk = sks[q];
          const std::size_t k = sk.k;
          if (hit[k].empty()) {
            Yp[k] = DenseM_t(W[k].d, J[k].size());
            Yp[k].zero();
            hit[k].assign(J[k].size(), 0);
          }
          for (std::size_t c=0; c<sk.cp.size(); c++) {
            hit[k][sk.cp[c]] = 1;
            for (int i=0; i<W[k].d; i++) Yp[k](i, sk.cp[c]) += sk.Y(i, c);
          }
        }
        xlap(xp.sk_sketch);
        continue;
      }
      // others are sketched in the tiles of their grid (a partial sum a
      // process row)
      std::vector<DistM_t> Bd;
      std::vector<DenseM_t> Bs;
      ch->get_submatrix_2d(R, C, Bd, Bs);
      xlap(xp.sk_children);
      sketch_pieces(Bd, Bs);
      xlap(xp.sk_sketch);
    }
    {
      // the sparse part by its nonzeros, in the order sketch would take
      // them from its block (an ID's rows lie beyond its box's neighbours,
      // so a stencil's block has none)
      std::vector<std::vector<Triplet<scalar_t,int>>> nz(nk);
#pragma omp parallel for schedule(dynamic, 1)
      for (std::size_t k=0; k<nk; k++)
        A.extract_separator_2d_nonzeros
          (this->sep_end_, R[k], C[k], grid(), nz[k]);
      xlap(xp.sk_sparse);
#pragma omp parallel for schedule(dynamic, 1)
      for (std::size_t k=0; k<nk; k++)
        if (!nz[k].empty())
          sketch(k, [&](const auto& add) {
            for (const auto& t : nz[k]) add(t.r, t.c, t.v); });
      xlap(xp.sk_sketch);
    }
    // the sketched columns to the owners: (block, count, columns) and the
    // columns' d values, every list ended by -1
    const int P = this->P();
    std::vector<std::vector<int>> sidx(P);
    std::vector<std::vector<scalar_t>> sval(P);
    for (std::size_t k=0; k<nk; k++) {
      if (hit[k].empty()) continue;
      std::vector<int> cols;
      for (std::size_t q=0; q<hit[k].size(); q++)
        if (hit[k][q]) cols.push_back(q);
      if (cols.empty()) continue;
      const int d = W[k].d;
      auto& si = sidx[owner[k]];
      si.push_back(k);
      si.push_back(cols.size());
      si.insert(si.end(), cols.begin(), cols.end());
      auto& sv = sval[owner[k]];
      for (int q : cols)
        for (int i=0; i<d; i++) sv.push_back(Yp[k](i, q));
      xp.sk_sent += double(d) * cols.size();
    }
    for (auto& si : sidx) si.push_back(-1);
    xlap(xp.sk_sketch);
    std::vector<int> ridx;
    std::vector<int*> pidx;
    Comm().all_to_all_v(sidx, ridx, pidx);
    std::vector<scalar_t,NoInit<scalar_t>> rval;
    std::vector<scalar_t*> pval;
    Comm().all_to_all_v(sval, rval, pval);
    xlap(xp.sk_route);
    for (std::size_t k=0; k<nk; k++)
      if (Y[k].active()) Y[k].zero();
    for (int p=0; p<P; p++) {
      const int* ip = pidx[p];
      const scalar_t* vp = pval[p];
      while (*ip >= 0) {
        const int k = ip[0], n = ip[1], d = W[k].d;
        auto& Yk = Y[k];
        for (int t=0; t<n; t++)
          for (int i=0; i<d; i++) Yk(i, ip[2+t]) += *vp++;
        ip += 2 + n;
      }
    }
    xlap(xp.sk_add);
  }

  template<typename scalar_t,typename integer_t> std::string
  FrontHODLRMPI<scalar_t,integer_t>::sketch_profile(const MPIComm& comm) {
    const auto& xp = extract2d_profile();
    double sum[9] = {xp.sk_children, xp.sk_sparse, xp.sk_sketch, xp.sk_route,
                     xp.sk_add, xp.sk_calls, xp.sk_requests, xp.sk_entries,
                     xp.sk_sent}, mx[9];
    std::copy(sum, sum+9, mx);
    comm.reduce(sum, 9, MPI_SUM);
    comm.reduce(mx, 9, MPI_MAX);
    if (!comm.is_root() || mx[5] == 0) return "";
    std::ostringstream os;
    os << "#   - sketched blocks, all fronts (sum over ranks / max per rank,"
       << " sec):\n";
    const char* nm[5] = {"children", "sparse", "sketch", "route", "add"};
    for (int x=0; x<5; x++)
      os << "#        " << nm[x] << "= " << sum[x] << " / " << mx[x] << "\n";
    os << "#        calls= " << mx[5] << " , requests= " << mx[6]
       << " , their entries= " << mx[7] << " , values sent= " << sum[8]
       << "\n";
    return os.str();
  }


  template<typename scalar_t,typename integer_t> ReturnCode
  FrontHODLRMPI<scalar_t,integer_t>::multifrontal_factorization
  (const SpMat_t& A, const Opts_t& opts, int etree_level, int task_depth) {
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
    if (!dim_blk()) return err_code;
    TaskTimer t("FrontHODLRMPI_factor");
    if (opts.print_compressed_front_stats()) t.start();
    construct_hierarchy(A, opts);
    switch (bpack_options(opts).compression_algorithm()) {
    case bpack::CompressionAlgorithm::RANDOM_SAMPLING:
      compress_sampling(A, opts); break;
    case bpack::CompressionAlgorithm::ELEMENT_EXTRACTION: {
      auto lopts = opts;
      bpack_options(lopts).set_rel_tol
        (bpack_options(lopts).rel_tol() / (etree_level+1));
      compress_extraction(A, lopts);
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
      float tmp[5];
      float& F11nnzH = tmp[0];
      float& F11nnzFactors = tmp[1];
      float& F12nnzH = tmp[2];
      float& F21nnzH = tmp[3];
      float& F22nnzH = tmp[4];
      auto F11rank = F11_.get_stat("Rank_max");
      F11nnzH = F11_.get_stat("Mem_Fill") * perbyte;
      F11nnzFactors = F11_.get_stat("Mem_Factor") * perbyte;
      auto F12rank = F12_.get_stat("Rank_max");
      F12nnzH = F12_.get_stat("Mem_Fill") * perbyte;
      auto F21rank = F21_.get_stat("Rank_max");
      F21nnzH = F21_.get_stat("Mem_Fill") * perbyte;
      int F22rank = 0;
      if (F22_) {
        F22rank = F22_->get_stat("Rank_max");
        F22nnzH = F22_->get_stat("Mem_Fill") * perbyte;
      } else F22nnzH = 0.;
      Comm().reduce(tmp, 5, MPI_SUM);
      double steps[8];
      std::copy(step_time_, step_time_+8, steps);
      Comm().reduce(steps, 8, MPI_MAX);
      // the process-wide profile of serving entries out of compressed H2
      // F22s, read at the root front, after which nothing extracts anymore
      double xsum[12] = {0.}, xmax[12] = {0.};
      double esum[11] = {0.}, emax[11] = {0.};
      // the butterfly blocks' own timers: F12, F21 and the Schur, 7 each
      double bsum[48], bmax[48];
      for (int q=0; q<16; q++) {
        bsum[q]    = F12_.get_stat(kSchurBfStats[q]);
        bsum[16+q]  = F21_.get_stat(kSchurBfStats[q]);
        bsum[32+q] = schur_bf_[q];
      }
      double xfl[3] = {schur_xflops_, f11_inv_time_, f11_inv_calls_};
      std::copy(bsum, bsum+48, bmax);
      Comm().reduce(bsum, 48, MPI_SUM);
      Comm().reduce(bmax, 48, MPI_MAX);
      Comm().reduce(xfl, 3, MPI_SUM);
      if (etree_level == 0) {
        bpack::BPACK_get_extraction_profile<scalar_t>(xsum);
        std::copy(xsum, xsum+12, xmax);
        Comm().reduce(xsum, 12, MPI_SUM);
        Comm().reduce(xmax, 12, MPI_MAX);
        auto& ep = extract2d_profile();
        esum[0] = ep.children; esum[1] = ep.allreduce; esum[2] = ep.sparse;
        esum[3] = ep.pack; esum[4] = ep.a2a; esum[5] = ep.unpack;
        esum[6] = ep.calls;
        esum[7] = ep.cb_find; esum[8] = ep.cb_extract;
        esum[9] = ep.cb_repack; esum[10] = ep.cb_route;
        std::copy(esum, esum+11, emax);
        Comm().reduce(esum, 11, MPI_SUM);
        Comm().reduce(emax, 11, MPI_MAX);
      }
      const std::string sk = etree_level == 0 ? sketch_profile(Comm()) : "";
      if (Comm().is_root()) {
        std::cout << "#   - HODLRMPI front: Nsep= " << dim_sep()
                  << " , Nupd= " << dim_upd()
                  << " level= " << etree_level << "\n#       "
                  << " nnz(F11)= " << F11nnzH << " , nnz(factor(F11))= "
                  << F11nnzFactors << " , rank(F11)= " << F11rank << " ,\n#       "
                  << " nnz(F12)= " << F12nnzH << " , rank(F12)= " << F12rank << " , "
                  << " nnz(F21)= " << F21nnzH << " , rank(F21)= " << F21rank << " ,\n#       "
                  << " nnz(F22)= " << F22nnzH << " , rank(F22)= " << F22rank << " , "
                  << (float(tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4])
                      / (float(dim_blk())*dim_blk()) * 100.)
                  << " %compression, time= " << time
                  << " sec" << std::endl;
        if (bpack_options(opts).compression_algorithm() ==
            bpack::CompressionAlgorithm::ELEMENT_EXTRACTION) {
          std::ostringstream os;
          os << "#   - HODLRMPI front: Nsep= " << dim_sep() << " , Nupd= " << dim_upd()
             << " level= " << etree_level << " time (max over ranks): F11 compress= "
             << steps[0] << " , F11 factor= " << steps[1] << " , F12= " << steps[2]
             << " , F21= " << steps[3] << " , Schur= " << steps[4]
             << " , F22= " << steps[5] << " sec\n";
          os << "#   - HODLRMPI front F22 entries (max over ranks): sparse+CB= "
             << steps[6] << " , Schur= " << steps[7] << " sec\n";
          {
            const char* bn[16] = {"fill", "entry", "entry_traverse", "entry_BF", "entry_comm", "C_extract", "C_mult", "gemm_time", "gemm_cnt", "mvp_leaf", "mvp_kern", "mvp_exch", "mvp_a2a", "mvp_other", "mvp_fl_leaf", "mvp_fl_kern"};
            const char* wh[3] = {"F12", "F21", "S"};
            for (int w=0; w<3; w++) {
              os << "#        " << wh[w] << " butterfly (sum/max):";
              for (int q=0; q<16; q++)
                os << " " << bn[q] << "= " << bsum[16*w+q]
                   << "/" << bmax[16*w+q];
              os << "\n";
            }
            os << "#        F11 inverse in sample_Schur= " << xfl[1]
               << " rank-s over " << xfl[2] << " calls\n";
            os << "#        S serving flops= " << xfl[0]
               << " , F12 fill flops= " << F12_.get_stat("Flop_Fill")
               << " , F21 fill flops= " << F21_.get_stat("Flop_Fill") << "\n";
          }
          if (etree_level == 0) {
            const char* nm[8] = {"resolve", "tasks", "vectors up",
                                 "column side", "compute", "pack",
                                 "route", "unpack"};
            os << "#   - compressed-child extraction profile, all fronts"
               << " (sum over ranks / max per rank, sec):\n";
            for (int x=0; x<8; x++)
              os << "#        " << nm[x] << "= " << xsum[x]
                 << " / " << xmax[x] << "\n";
            os << "#        route MPI= " << xsum[8] << " / " << xmax[8]
               << " , entries= " << xsum[9] << " , bytes routed= " << xsum[10]
               << " , calls= " << xsum[11] << "\n";
            const char* en[6] = {"children", "allreduce", "sparse",
                                 "pack", "a2a", "unpack"};
            os << "#   - extract_2d profile, all fronts"
               << " (sum over ranks / max per rank, sec):\n";
            for (int x=0; x<6; x++)
              os << "#        " << en[x] << "= " << esum[x]
                 << " / " << emax[x] << "\n";
            os << "#        calls= " << esum[6] << "\n";
            os << "#   - of children, the compressed-child CB path"
               << " (sum / max, sec):\n"
               << "#        find+make blocks= " << esum[7] << " / " << emax[7]
               << "\n#        serve F22= " << esum[8] << " / " << emax[8]
               << "\n#        repack= " << esum[9] << " / " << emax[9]
               << "\n#        a2a= " << esum[10] << " / " << emax[10]
               << "\n" << sk;
          }
          std::cout << os.str() << std::flush;
        }
#if defined(STRUMPACK_COUNT_FLOPS)
        std::cout << "#        total memory: "
                  << double(strumpack::params::memory) / 1.0e6 << " MB"
                  << ",   peak memory: "
                  << double(strumpack::params::peak_memory) / 1.0e6
                  << " MB" << std::endl;;
#endif
      }
    }
    // the solve multiplies by F21 forward and F12 backward: on the GPU,
    // their one-time setup (NCCL among the front's ranks) now, in the
    // factorization, rather than in the first solve
    if (dim_upd()) {
      F21_.prepare_mult(Trans::N);
      F12_.prepare_mult(Trans::N);
    } else F11_.prepare_solve();  // (otherwise the Schur update solved with it)
    if (lchild_) lchild_->release_work_memory();
    if (rchild_) rchild_->release_work_memory();
    return err_code;
  }


  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::compress_extraction
  (const SpMat_t& A, const Opts_t& opts) {
    TaskTimer t("");
    t.start();
    double tlast = 0.;
    auto lap = [&]() { double e = t.elapsed(), d = e - tlast; tlast = e; return d; };
    F11_.set_sampling_parameter(1.2);
    auto extract_F11 =
      [&](VecVec_t& I, VecVec_t& J, std::vector<DistMW_t>& B,
          bpack::ExtractionMeta&) {
        for (auto& Ik : I) for (auto& i : Ik) i += sep_begin_;
        for (auto& Jk : J) for (auto& j : Jk) j += sep_begin_;
        this->extract_2d(A, I, J, B);
      };
    // (an H2 F11's ID sketches, as FrontH2OnlyMPI's; a HODLR ignores them)
    auto sketch_F11 =
      [&](VecVec_t& I, VecVec_t& J, const std::vector<bpack::SketchOmega>& W,
          std::vector<DistMW_t>& Y, const std::vector<int>& owner,
          bool transposed) {
        for (auto& Ik : I) for (auto& i : Ik) i += sep_begin_;
        for (auto& Jk : J) for (auto& j : Jk) j += sep_begin_;
        this->extract_sketch_2d(A, I, J, W, Y, owner, transposed);
      };
    { TIMER_TIME(TaskType::HSS_COMPRESS, 0, t_f11_compress);
      F11_.compress(extract_F11, sketch_F11); }
    step_time_[0] = lap();
    { TIMER_TIME(TaskType::HSS_FACTOR, 0, t_fact);
      F11_.factor(); }
    step_time_[1] = lap();
    compress_flops_F11();
    if (dim_upd()) {
      // F12_.set_sampling_parameter(2.0);
      // F21_.set_sampling_parameter(2.0);
      auto extract_F12 =
        [&](VecVec_t& I, VecVec_t& J, std::vector<DistMW_t>& B,
            bpack::ExtractionMeta&) {
          for (auto& Ik : I) for (auto& i : Ik) i += sep_begin_;
#if defined(STRUMPACK_PERMUTE_CB)
          for (auto& Jk : J) for (auto& j : Jk) j = this->upd_[CB_iperm_[j]];
#else
          for (auto& Jk : J) for (auto& j : Jk) j = this->upd_[j];
#endif
          this->extract_2d(A, I, J, B);
        };
      auto extract_F21 =
        [&](VecVec_t& I, VecVec_t& J, std::vector<DistMW_t>& B,
            bpack::ExtractionMeta&) {
#if defined(STRUMPACK_PERMUTE_CB)
          for (auto& Ik : I) for (auto& i : Ik) i = this->upd_[CB_iperm_[i]];
#else
          for (auto& Ik : I) for (auto& i : Ik) i = this->upd_[i];
#endif
          for (auto& Jk : J) for (auto& j : Jk) j += sep_begin_;
          this->extract_2d(A, I, J, B);
        };
      { TIMER_TIME(TaskType::LRBF_COMPRESS, 0, t_lrbf_compress);
        // int bsize = std::min(64.0,ceil(F11_.get_stat("Rank_max")/2.0));
        // F12_.set_BACA_block(bsize);
        F12_.compress(extract_F12);
        step_time_[2] = lap();
        // bsize = std::min(64.0,ceil(F12_.get_stat("Rank_max")/2.0));
        // F21_.set_BACA_block(bsize);
        F21_.compress(extract_F21);
        step_time_[3] = lap(); }
      compress_flops_F12_F21();

      // first construct S=-F21*inv(F11)*F12, then construct F22+S
      // using element extraction
      long long int invf11_mult_flops = 0;
      auto sample_Schur =
        [&](Trans op, scalar_t a, const DenseM_t& R, scalar_t b, DenseM_t& S) {
          TIMER_TIME(TaskType::RANDOM_SAMPLING, 1, t_sampling);
          TIMER_TIME(TaskType::HSS_SCHUR_PRODUCT, 2, t_sprod);
          DenseM_t F12R(F12_.lrows(), R.cols()),
            invF11F12R(F11_.lrows(), R.cols());
          auto& F1 = (op == Trans::N) ? F12_ : F21_;
          auto& F2 = (op == Trans::N) ? F21_ : F12_;
          a = -a; // construct S=b*S-a*F21*inv(F11)*F12
          F1.mult(op, R, F12R);
          if (a != scalar_t(1.))
            F12R.scale(a);
          { TIMER_TIME(TaskType::F11INV_MULT, 3, t_f11invmult);
            invf11_mult_flops = F11_.inv_mult(op, F12R, invF11F12R);
            f11_inv_time_ += F11_.get_stat("Time_C_Mult");
            f11_inv_calls_ += 1;
          }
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
      { TIMER_TIME(TaskType::HSS_COMPUTE_SCHUR, 0, t_schur_compress);
        if (lr) {
          Schur.compress_schur(F21_, F11_, F12_);
          compress_flops_Schur(F11_.get_stat("Flop_C_Mult"));
        } else {
#if defined(STRUMPACK_USE_CUDA)
          // on the GPU, S's samples on the device (FrontHODLRSchurDevice.hpp)
          std::unique_ptr<SchurDeviceBox<scalar_t>> sbox;
          if (opts.compression() == CompressionType::H2 &&
              bpack_options(opts).use_gpu() > 0) {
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
      }
      if (schur_added) Schur.add_to_entries(*F22_);
      step_time_[4] = lap();
      auto extract_F22 =
        [&](VecVec_t& I, VecVec_t& J, std::vector<DistMW_t>& B,
            bpack::ExtractionMeta& e) {
#if defined(STRUMPACK_PERMUTE_CB)
          for (auto& Ik : I) for (auto& i : Ik) i = this->upd_[CB_iperm_[i]];
          for (auto& Jk : J) for (auto& j : Jk) j = this->upd_[CB_iperm_[j]];
#else
          for (auto& Ik : I) for (auto& i : Ik) i = this->upd_[i];
          for (auto& Jk : J) for (auto& j : Jk) j = this->upd_[j];
#endif
          double t0 = MPI_Wtime();
          this->extract_2d(A, I, J, B, true);
          double t1 = MPI_Wtime();
          step_time_[6] += t1 - t0;
          TIMER_TIME(TaskType::HSS_EXTRACT_SCHUR, 3, t_ex_schur);
          if (!schur_added) Schur.extract_add_elements(e, B);
          schur_xflops_ += Schur.get_stat("Flop_C_Extract");
          step_time_[7] += MPI_Wtime() - t1;
        };
      TIMER_TIME(TaskType::HSS_COMPRESS_22, 0, t_f22_compress);
      // int bsize = std::min(64.0,ceil(Schur.get_stat("Rank_max")/2.0));
      // F22_->set_BACA_block(bsize);
      F22_->compress(extract_F22);
      if (schur_added) F22_->clear_entry_addend();
      step_time_[5] = lap();
      for (int q=0; q<16; q++)
        schur_bf_[q] = Schur.get_stat(kSchurBfStats[q]);

      compress_flops_F22();
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::compress_sampling
  (const SpMat_t& A, const Opts_t& opts) {
    const auto dsep = dim_sep();
    const auto dupd = dim_upd();
    auto sample_front = [&](Trans op, const DistM_t& R, DistM_t& S) {
      S.zero();
      TIMER_TIME(TaskType::FRONT_MULTIPLY_2D, 1, t_fmult);
      A.front_multiply_2d(op, sep_begin_, sep_end_, this->upd_, R, S, 0);
      TIMER_STOP(t_fmult);
      TIMER_TIME(TaskType::UUTXR, 1, t_UUtxR);
      sample_children_CB(op, R, S);
      TIMER_STOP(t_UUtxR);
    };
    auto sample_F11 = [&](Trans op, const DenseM_t& R1, DenseM_t& S1) {
      TIMER_TIME(TaskType::RANDOM_SAMPLING, 0, t_sampling);
      auto n = R1.cols();
      DistM_t R(grid(), dsep+dupd, n), S(grid(), dsep+dupd, n);
      DistMW_t R1dist(dsep, n, R, 0, 0);
      DistMW_t(dupd, n, R, dsep, 0).zero();
      F11_.redistribute_1D_to_2D(R1, R1dist);
      sample_front(op, R, S);
      F11_.redistribute_2D_to_1D(DistMW_t(dsep, n, S, 0, 0), S1);
    };
    { TIMER_TIME(TaskType::HSS_COMPRESS, 0, t_f11_compress);
      F11_.compress(sample_F11); }
    { TIMER_TIME(TaskType::HSS_FACTOR, 0, t_fact);
      F11_.factor(); }
    compress_flops_F11();
    if (dupd) {
      auto sample_F12 = [&]
        (Trans op, scalar_t a, const DenseM_t& Rl, scalar_t b, DenseM_t& Sl) {
        TIMER_TIME(TaskType::RANDOM_SAMPLING, 0, t_sampling);
        auto n = Rl.cols();
        DistM_t R(grid(), dsep+dupd, n), S(grid(), dsep+dupd, n);
        if (op == Trans::N) {
          DistMW_t R2dist(dupd, n, R, dsep, 0);
          DistMW_t(dsep, n, R, 0, 0).zero();
          F12_.redistribute_1D_to_2D(Rl, R2dist, F12_.cdist());
          sample_front(op, R, S);
          F12_.redistribute_2D_to_1D
            (a, DistMW_t(dsep, n, S, 0, 0), b, Sl, F12_.rdist());
        } else {
          DistMW_t R1dist(dsep, n, R, 0, 0);
          DistMW_t(dupd, n, R, dsep, 0).zero();
          F12_.redistribute_1D_to_2D(Rl, R1dist, F12_.rdist());
          sample_front(op, R, S);
          F12_.redistribute_2D_to_1D
          (a, DistMW_t(dupd, n, S, dsep, 0), b, Sl, F12_.cdist());
        }
      };
      auto sample_F21 = [&]
        (Trans op, scalar_t a, const DenseM_t& Rl, scalar_t b, DenseM_t& Sl) {
        TIMER_TIME(TaskType::RANDOM_SAMPLING, 0, t_sampling);
        auto n = Rl.cols();
        DistM_t R(grid(), dsep+dupd, n), S(grid(), dsep+dupd, n);
        if (op == Trans::N) {
          DistMW_t R1dist(dsep, n, R, 0, 0);
          DistMW_t(dupd, n, R, dsep, 0).zero();
          F21_.redistribute_1D_to_2D(Rl, R1dist, F21_.cdist());
          sample_front(op, R, S);
          F12_.redistribute_2D_to_1D
            (a, DistMW_t(dupd, n, S, dsep, 0), b, Sl, F21_.rdist());
        } else {
          DistMW_t R2dist(dupd, n, R, dsep, 0);
          DistMW_t(dsep, n, R, 0, 0).zero();
          F21_.redistribute_1D_to_2D(Rl, R2dist, F21_.rdist());
          sample_front(op, R, S);
          F12_.redistribute_2D_to_1D
            (a, DistMW_t(dsep, n, S, 0, 0), b, Sl, F21_.cdist());
        }
      };
      { TIMER_TIME(TaskType::LRBF_COMPRESS, 0, t_lrbf_compress);
        F12_.compress(sample_F12);
        F21_.compress(sample_F21, F12_.get_stat("Rank_max")+10); }
      compress_flops_F12_F21();

      long long int invf11_mult_flops = 0;
      auto sample_F22 = [&](Trans op, const DenseM_t& R2, DenseM_t& S2) {
        TIMER_TIME(TaskType::RANDOM_SAMPLING, 0, t_sampling);
        auto n = R2.cols();
        DistM_t R(grid(), dsep+dupd, n), S(grid(), dsep+dupd, n);
        DistMW_t(dsep, n, R, 0, 0).zero();
        DistMW_t R2dist(dupd, n, R, dsep, 0);
        F22_->redistribute_1D_to_2D(R2, R2dist);
        sample_front(op, R, S);
        F22_->redistribute_2D_to_1D(DistMW_t(dupd, n, S, dsep, 0), S2);
        TIMER_TIME(TaskType::HSS_SCHUR_PRODUCT, 2, t_sprod);
        DenseM_t F12R2(F12_.lrows(), R2.cols()),
        invF11F12R2(F11_.lrows(), R2.cols()), S2tmp(S2.rows(), S2.cols());
        if (op == Trans::N) {
          F12_.mult(op, R2, F12R2);
          invf11_mult_flops = F11_.inv_mult(op, F12R2, invF11F12R2);
          F21_.mult(op, invF11F12R2, S2tmp);
        } else {
          F21_.mult(op, R2, F12R2);
          invf11_mult_flops = F11_.inv_mult(op, F12R2, invF11F12R2);
          F12_.mult(op, invF11F12R2, S2tmp);
        }
        S2.scaled_add(scalar_t(-1.), S2tmp);
        compress_flops_Schur(invf11_mult_flops);
      };
      { TIMER_TIME(TaskType::HSS_COMPRESS, 0, t_f22_compress);
        F22_->compress(sample_F22, std::max(F12_.get_stat("Rank_max"),
                                            F21_.get_stat("Rank_max"))); }
      compress_flops_F22();
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::compress_flops_F11() {
#if defined(STRUMPACK_COUNT_FLOPS)
    long long int f11_fill_flops = F11_.get_stat("Flop_Fill");
    long long int f11_factor_flops = F11_.get_stat("Flop_Factor");
    STRUMPACK_HODLR_F11_FILL_FLOPS(f11_fill_flops);
    STRUMPACK_ULV_FACTOR_FLOPS(f11_factor_flops);
    STRUMPACK_FLOPS(f11_fill_flops + f11_factor_flops);
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::compress_flops_F12_F21() {
#if defined(STRUMPACK_COUNT_FLOPS)
    long long int f12_fill_flops = F12_.get_stat("Flop_Fill");
    long long int f21_fill_flops = F21_.get_stat("Flop_Fill");
    STRUMPACK_HODLR_F12_FILL_FLOPS(f12_fill_flops);
    STRUMPACK_HODLR_F21_FILL_FLOPS(f21_fill_flops);
    STRUMPACK_FLOPS(f12_fill_flops + f21_fill_flops);
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::compress_flops_F22() {
#if defined(STRUMPACK_COUNT_FLOPS)
    long long int f22_fill_flops = F22_->get_stat("Flop_Fill");
    STRUMPACK_HODLR_F22_FILL_FLOPS(f22_fill_flops);
    STRUMPACK_FLOPS(f22_fill_flops);
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::compress_flops_Schur
  (long long int invf11_mult_flops) {
#if defined(STRUMPACK_COUNT_FLOPS)
    long long int f21_mult_flops = F21_.get_stat("Flop_C_Mult"),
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
  FrontHODLRMPI<scalar_t,integer_t>::forward_multifrontal_solve
  (DenseM_t& bloc, DistM_t* bdist, DistM_t& bupd, DenseM_t& seqbupd,
   int etree_level) const {
    DistM_t CBl, CBr;
    DenseM_t seqCBl, seqCBr;
    if (visit(lchild_))
      lchild_->forward_multifrontal_solve
        (bloc, bdist, CBl, seqCBl, etree_level+1);
    if (visit(rchild_))
      rchild_->forward_multifrontal_solve
        (bloc, bdist, CBr, seqCBr, etree_level+1);
    DistM_t& b = bdist[this->sep_];
    bupd = DistM_t(grid(), dim_upd(), b.cols());
    bupd.zero();
    this->extend_add_b(b, bupd, CBl, CBr, seqCBl, seqCBr);
    if (this->dim_sep()) {
      TIMER_TIME(TaskType::SOLVE_LOWER, 0, t_s);
      DistM_t rhs(b);
#if defined(STRUMPACK_COUNT_FLOPS)
      auto solve_flops = F11_.solve(rhs, b);
      STRUMPACK_FLOPS(solve_flops);
#else
      F11_.solve(rhs, b);
#endif
      if (this->dim_upd()) {
        DistM_t tmp(bupd.grid(), bupd.rows(), bupd.cols());
        F21_.mult(Trans::N, b, tmp);
#if defined(STRUMPACK_PERMUTE_CB)
        auto gtmp = tmp.gather();
        DenseM_t gtmp2(gtmp);
        for (std::size_t r=0; r<gtmp.rows(); r++)
          for (std::size_t c=0; c<gtmp.cols(); c++)
            gtmp2(r, c) = gtmp(CB_perm_[r], c);
        tmp.scatter(gtmp2);
#endif
        bupd.scaled_add(scalar_t(-1.), tmp);
        STRUMPACK_FLOPS(F21_.get_stat("Flop_C_Mult") +
                        2*bupd.rows()*bupd.cols());
      }
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::backward_multifrontal_solve
  (DenseM_t& yloc, DistM_t* ydist, DistM_t& yupd, DenseM_t& seqyupd,
   int etree_level) const {
    DistM_t& y = ydist[this->sep_];
    if (this->dim_sep() && this->dim_upd()) {
      TIMER_TIME(TaskType::SOLVE_UPPER, 0, t_s);
      DistM_t tmp(y.grid(), y.rows(), y.cols()),
        tmp2(y.grid(), y.rows(), y.cols());
#if defined(STRUMPACK_PERMUTE_CB)
      auto gyupd = yupd.gather();
      DenseM_t gyupd2(gyupd);
      for (std::size_t r=0; r<gyupd.rows(); r++)
        for (std::size_t c=0; c<gyupd.cols(); c++)
          gyupd2(r, c) = gyupd(CB_iperm_[r], c);
      yupd.scatter(gyupd2);
#endif
      F12_.mult(Trans::N, yupd, tmp);
#if defined(STRUMPACK_COUNT_FLOPS)
      auto solve_flops = F11_.solve(tmp, tmp2);
      STRUMPACK_FLOPS(solve_flops);
#else
      F11_.solve(tmp, tmp2);
#endif
      y.scaled_add(scalar_t(-1.), tmp2);
      STRUMPACK_FLOPS(F12_.get_stat("Flop_C_Mult") +
                      2*yloc.rows()*yloc.cols());
    }
    DistM_t CBl, CBr;
    DenseM_t seqCBl, seqCBr;
    this->extract_b(y, yupd, CBl, CBr, seqCBl, seqCBr);
    if (visit(lchild_))
      lchild_->backward_multifrontal_solve
        (yloc, ydist, CBl, seqCBl, etree_level+1);
    if (visit(rchild_))
      rchild_->backward_multifrontal_solve
        (yloc, ydist, CBr, seqCBr, etree_level+1);
  }

  template<typename scalar_t,typename integer_t> integer_t
  FrontHODLRMPI<scalar_t,integer_t>::front_rank
  (int task_depth) const {
    return std::max(F11_.get_stat("Rank_max"),
                    std::max(F12_.get_stat("Rank_max"),
                             F21_.get_stat("Rank_max")));
  }

  template<typename scalar_t,typename integer_t> long long
  FrontHODLRMPI<scalar_t,integer_t>::node_factor_nonzeros() const {
    return (F11_.get_stat("Mem_Fill") + F11_.get_stat("Mem_Factor")
            + F12_.get_stat("Mem_Fill") + F21_.get_stat("Mem_Fill"))
      * 1.0e6 / sizeof(scalar_t);
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::partition
  (const Opts_t& opts, const SpMat_t& A,
   SepEntries<integer_t> sorder, bool is_root, int task_depth) {
    if (Comm().is_null()) return;
    if (Comm().is_root()) {
      auto g = A.extract_graph
        (opts.separator_ordering_level(), sep_begin_, sep_end_);
      sep_tree_ = g.recursive_bisection
        (bpack_options(opts).leaf_size(), 0,
         sorder+sep_begin_, nullptr, 0, 0, dim_sep());
      for (integer_t i=sep_begin_; i<sep_end_; i++)
        sorder[i] += sep_begin_;
    }
    sep_tree_.broadcast(Comm());
    Comm().broadcast(sorder+sep_begin_, dim_sep());
  }

  template<typename scalar_t,typename integer_t> void
  FrontHODLRMPI<scalar_t,integer_t>::construct_hierarchy
  (const SpMat_t& A, const Opts_t& opts) {
    TIMER_TIME(TaskType::CONSTRUCT_HIERARCHY, 0, t_construct_h);
    TIMER_TIME(TaskType::EXTRACT_GRAPH, 0, t_graph_11);
    // g could be different on different ranks because of the length 2
    // edges, which are not all available on every rank. This is why
    // the sep_tree is broadcast (above in partition). Could this be
    // an issue in the HODLR code if the neighbors are not all the
    // same???
    auto g = A.extract_graph
      (opts.separator_ordering_level(), sep_begin_, sep_end_);
    TIMER_STOP(t_graph_11);
    // the GPU HODLR (--hodlr_use_gpu) for F11 and F22 (a HODLR built
    // from matvecs, by compress_sampling, stays on the CPU)
    F22_gpu_ = bpack_options(opts).use_gpu() > 0;
    // --sp_compression h2: as in the sequential front, F11 and F22 become
    // H2 matrices (ButterflyPACK's format 7) built from geometry rather than
    // the separator tree and the graph, while F12 and F21 stay butterflies
    // on their meshes.  An H2 spanning the front's ranks reaches its
    // entries through the collective rounds (elem_extract 1), which hand
    // every rank the same block list with one owner each, so the extraction
    // callbacks below are called in lockstep and may stay collective.
    const bool h2 = opts.compression() == CompressionType::H2;
    // as in the sequential front: an H2 ignores c_bpack_set_entry_addend,
    // so the Schur complement has to reach F22 through extract_add_elements
    if (h2) F22_gpu_ = false;
    auto h11opts = bpack_options(opts);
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
        (Comm(), int(dim_sep()), points.data(), dk, h11opts);
    } else
      F11_ = bpack::BPACKMatrix<scalar_t>
        (Comm(), sep_tree_, g, bpack_options(opts));
    if (dim_upd()) {
      if (bpack_options(opts).compression_algorithm() ==
          bpack::CompressionAlgorithm::ELEMENT_EXTRACTION) {
        TIMER_TIME(TaskType::EXTRACT_GRAPH, 0, t_graph_22);
        auto gCB = A.extract_graph_CB
          (opts.separator_ordering_level(), this->upd());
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
          auto h22opts = bpack_options(opts);
          h22opts.set_format(7);
          h22opts.set_compression_only(true);
          std::vector<std::size_t> idx22(dim_upd());
          for (integer_t i=0; i<dim_upd(); i++)
            idx22[i] = std::size_t(this->upd_[i]);
          std::vector<typename RealType<scalar_t>::value_type> p22;
          const int d22 = front_points(opts, idx22, p22);
          F22_ = std::unique_ptr<bpack::BPACKMatrix<scalar_t>>
            (new bpack::BPACKMatrix<scalar_t>
             (Comm(), int(dim_upd()), p22.data(), d22, h22opts, &F11_));
        } else
          F22_ = std::unique_ptr<bpack::BPACKMatrix<scalar_t>>
            (new bpack::BPACKMatrix<scalar_t>
             (Comm(), CB_tree, gCB, bpack_options(opts), &F11_));
        // the rows' neighbor searches shared out over the front's ranks
        // (the graphs, so the lists, are the same on every rank): every rank
        // searching every row was 30.6 of the 32.2 s a rank the searches
        // took at Poisson 400^3 on 64 ranks
        auto knn = bpack_options(opts).knn_lrbf();
        auto nns12 = bpack::get_odiag_neighbors(knn, g12, g, gCB, Comm());
        auto nns21 = bpack::get_odiag_neighbors(knn, g21, gCB, g, Comm());
        F12_ = bpack::ButterflyMatrix<scalar_t>
          (F11_, *F22_, nns12, nns21, butterfly_options(opts));
        F21_ = bpack::ButterflyMatrix<scalar_t>
          (*F22_, F11_, nns21, nns12, butterfly_options(opts));
      } else {
        structured::ClusterTree CB_tree(dim_upd());
        CB_tree.refine(bpack_options(opts).leaf_size());
        F22_ = std::unique_ptr<bpack::BPACKMatrix<scalar_t>>
          (new bpack::BPACKMatrix<scalar_t>
           (Comm(), CB_tree, bpack_options(opts), &F11_));
        F12_ = bpack::ButterflyMatrix<scalar_t>(F11_, *F22_);
        F21_ = bpack::ButterflyMatrix<scalar_t>(*F22_, F11_);
      }
    }
  }

  // explicit template instantiations
  template class FrontHODLRMPI<float,int>;
  template class FrontHODLRMPI<double,int>;
  template class FrontHODLRMPI<std::complex<float>,int>;
  template class FrontHODLRMPI<std::complex<double>,int>;

  template class FrontHODLRMPI<float,long int>;
  template class FrontHODLRMPI<double,long int>;
  template class FrontHODLRMPI<std::complex<float>,long int>;
  template class FrontHODLRMPI<std::complex<double>,long int>;

  template class FrontHODLRMPI<float,long long int>;
  template class FrontHODLRMPI<double,long long int>;
  template class FrontHODLRMPI<std::complex<float>,long long int>;
  template class FrontHODLRMPI<std::complex<double>,long long int>;

} // end namespace strumpack
