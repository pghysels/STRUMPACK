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

#include "FrontMPI.hpp"
#include "FrontBLRMPI.hpp"
#include "ExtendAdd.hpp"

namespace strumpack {

  template<typename scalar_t,typename integer_t>
  FrontMPI<scalar_t,integer_t>::FrontMPI
  (integer_t sep, integer_t sep_begin, integer_t sep_end,
   std::vector<integer_t>& upd, const MPIComm& comm, int P)
    : F_t(nullptr, nullptr, sep, sep_begin, sep_end, upd),
      blacs_grid_(comm, P) {
  }

  template<typename scalar_t,typename integer_t> integer_t
  FrontMPI<scalar_t,integer_t>::maximum_rank(int task_depth) const {
    auto mr = this->front_rank();
    if (visit(lchild_))
      mr = std::max(mr, lchild_->maximum_rank(task_depth));
    if (visit(rchild_))
      mr = std::max(mr, rchild_->maximum_rank(task_depth));
    return mr;
  }

  template<typename scalar_t,typename integer_t> void
  FrontMPI<scalar_t,integer_t>::extract_2d
  (const SpMat_t& A, const VecVec_t& I, const VecVec_t& J,
   std::vector<DistMW_t>& B, bool skip_sparse) const {
    TIMER_TIME(TaskType::EXTRACT_2D, 1, t_ex);
    auto& xp = extract2d_profile();
    xp.calls += 1;
    double t_xp = MPI_Wtime();
    auto xlap = [&](double& into) {
      const double now = MPI_Wtime();
      into += now - t_xp;
      t_xp = now;
    };
    const int rank = Comm().rank();
    const std::size_t nB = I.size();
    std::vector<int> bgrid(3*nB, -1);
    for (std::size_t i=0; i<nB; i++)
      if (B[i].grid() && B[i].prow() == 0 && B[i].pcol() == 0) {
        bgrid[3*i] = rank;
        bgrid[3*i+1] = B[i].nprows();
        bgrid[3*i+2] = B[i].npcols();
      }
    Comm().all_reduce(bgrid.data(), bgrid.size(), MPI_MAX);
    xlap(xp.allreduce);
    std::size_t ssize = 0;
    for (std::size_t i=0; i<nB; i++)
      ssize += I[i].size() * J[i].size();
    xp.entries += ssize;
    xp.blocks += nB;
    bool whole = true;
    for (std::size_t i=0; i<nB; i++)
      whole = whole && bgrid[3*i] >= 0 &&
        bgrid[3*i+1] == 1 && bgrid[3*i+2] == 1;
    if (whole) extract_2d_whole(A, I, J, B, bgrid, skip_sparse);
    else extract_2d_tiles(A, I, J, B, bgrid, ssize, skip_sparse);
  }

  // Every block whole on one rank, its owner (as ButterflyPACK's are): the
  // pieces go straight there.  A child with CB_parts() computes its part of
  // block i onto the owner when the owner is one of its ranks, else onto its
  // rank (owner - first) mod P, which sends it on; the sparse matrix's part
  // goes as its nonzeros; other children send their tiles, as
  // extract_2d_tiles does.  B[i] = sparse + left + right, as there.
  template<typename scalar_t,typename integer_t> void
  FrontMPI<scalar_t,integer_t>::extract_2d_whole
  (const SpMat_t& A, const VecVec_t& I, const VecVec_t& J,
   std::vector<DistMW_t>& B, const std::vector<int>& bgrid,
   bool skip_sparse) const {
    auto& xp = extract2d_profile();
    double t_xp = MPI_Wtime();
    auto xlap = [&](double& into) {
      const double now = MPI_Wtime();
      into += now - t_xp;
      t_xp = now;
    };
    const int rank = Comm().rank(), nprocs = P();
    const std::size_t nB = I.size();
    const F_t* chs[2] = {lchild_.get(), rchild_.get()};
    bool parts[2];
    std::vector<int> lands[2];
    std::vector<DenseM_t> Bp[2], Bs[2];
    std::vector<DistM_t> Bd[2];
    for (int s=0; s<2; s++) {
      const auto ch = chs[s];
      parts[s] = ch && ch->CB_parts();
      if (parts[s]) {
        const int m = master(ch), Pc = ch->P();
        lands[s].resize(nB);
        for (std::size_t i=0; i<nB; i++)
          lands[s][i] = ((bgrid[3*i] - m) % Pc + Pc) % Pc;
      }
      if (!visit(ch)) continue;
      if (parts[s]) ch->extract_CB_parts(I, J, lands[s], Bp[s]);
      else ch->get_submatrix_2d(I, J, Bd[s], Bs[s]);
    }
    xlap(xp.children);
    std::vector<std::vector<Triplet<scalar_t,int>>> nz(skip_sparse ? 0 : nB);
#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t i=0; i<nz.size(); i++)
      A.extract_separator_2d_nonzeros
        (this->sep_end_, I[i], J[i], grid(), nz[i]);
    xlap(xp.sparse);
    // the values each owner gets, the sparse part's first
    std::vector<std::size_t> cnt(nprocs, 0);
    for (std::size_t i=0; i<nB; i++) {
      const int o = bgrid[3*i];
      if (!skip_sparse) cnt[o] += nz[i].size();
      for (int s=0; s<2; s++) {
        if (!visit(chs[s])) continue;
        if (parts[s]) {
          if (o != rank) cnt[o] += Bp[s][i].rows() * Bp[s][i].cols();
        } else if (chs[s]->isMPI()) {
          if (Bd[s][i].active())
            cnt[o] += std::size_t(Bd[s][i].lrows()) * Bd[s][i].lcols();
        } else cnt[o] += Bs[s][i].rows() * Bs[s][i].cols();
      }
    }
    std::vector<std::vector<scalar_t>> sbuf(nprocs);
    for (int p=0; p<nprocs; p++) sbuf[p].reserve(cnt[p]);
    // the sparse part's positions: (block, count, rows and columns), -1
    // ended
    std::vector<std::vector<int>> sidx(skip_sparse ? 0 : nprocs);
    for (std::size_t i=0; i<nz.size(); i++) {
      if (nz[i].empty()) continue;
      const int o = bgrid[3*i];
      auto& si = sidx[o];
      si.push_back(int(i));
      si.push_back(int(nz[i].size()));
      for (const auto& t : nz[i]) {
        si.push_back(t.r);
        si.push_back(t.c);
      }
      for (const auto& t : nz[i]) sbuf[o].push_back(t.v);
    }
    for (auto& si : sidx) si.push_back(-1);
    // then the children's, block by block (an owner's own part stays)
    for (std::size_t i=0; i<nB; i++) {
      const int o = bgrid[3*i];
      for (int s=0; s<2; s++) {
        if (!visit(chs[s])) continue;
        if (parts[s]) {
          const auto& F = Bp[s][i];
          if (o == rank) continue;
          for (std::size_t c=0; c<F.cols(); c++)
            for (std::size_t r=0; r<F.rows(); r++)
              sbuf[o].push_back(F(r, c));
        } else if (chs[s]->isMPI())
          subgrid_copy_to_buffers(Bd[s][i], B[i], o, 1, 1, sbuf);
        else subproc_copy_to_buffers(Bs[s][i], B[i], o, 1, 1, sbuf);
      }
    }
    std::vector<int> ridx;
    std::vector<int*> pidx;
    std::vector<scalar_t,NoInit<scalar_t>> rbuf;
    std::vector<scalar_t*> pbuf;
    xlap(xp.pack);
    {
      TIMER_TIME(TaskType::EXTRACT_2D_A2A, 1, t_a2a);
      if (!skip_sparse) Comm().all_to_all_v(sidx, ridx, pidx);
      Comm().all_to_all_v(sbuf, rbuf, pbuf);
    }
    xlap(xp.a2a);
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t i=0; i<nB; i++)
      if (B[i].active()) B[i].zero();
    if (!skip_sparse)
      for (int p=0; p<nprocs; p++)
        for (const int* ip=pidx[p]; *ip>=0; ip+=2+2*ip[1]) {
          auto& Bi = B[ip[0]];
          for (int t=0; t<ip[1]; t++)
            Bi(ip[2+2*t], ip[3+2*t]) += *pbuf[p]++;
        }
    // the parts' positions in their blocks, a thread a block (the adds
    // below stay in order: the buffers are read in it)
    VecVec_t oI[2], oJ[2];
    for (int s=0; s<2; s++) {
      if (!chs[s] || !parts[s]) continue;
      oI[s].resize(nB);
      oJ[s].resize(nB);
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
      for (std::size_t i=0; i<nB; i++) {
        if (!B[i].active()) continue;
        std::vector<std::size_t> li, lj;
        chs[s]->find_upd_indices(I[i], li, oI[s][i]);
        if (oI[s][i].empty()) continue;
        chs[s]->find_upd_indices(J[i], lj, oJ[s][i]);
      }
    }
    // When every child serves parts, where each block's values start in
    // the buffers is known up front, and the blocks add a thread a block:
    // each entry still gets the sparse part, then child 0's, then child 1's
    // (serially this was 0.45-1.0 s of the slowest rank's F22 entries at the
    // lower distributed levels, Poisson 400^3 on 64 ranks).
    const bool all_parts = (!chs[0] || parts[0]) && (!chs[1] || parts[1]);
    if (all_parts) {
      std::vector<const scalar_t*> from[2];
      for (int s=0; s<2; s++) {
        const auto ch = chs[s];
        if (!ch) continue;
        from[s].assign(nB, nullptr);
        for (std::size_t i=0; i<nB; i++) {
          if (!B[i].active()) continue;
          const auto& oi = oI[s][i];
          const auto& oj = oJ[s][i];
          if (oi.empty() || oj.empty()) continue;
          const int q = master(ch) + lands[s][i];
          if (q == rank) from[s][i] = Bp[s][i].data();
          else {
            from[s][i] = pbuf[q];
            pbuf[q] += oi.size() * oj.size();
          }
        }
      }
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
      for (std::size_t i=0; i<nB; i++) {
        auto& Bi = B[i];
        if (!Bi.active()) continue;
        for (int s=0; s<2; s++) {
          if (!chs[s]) continue;
          const scalar_t* v = from[s][i];
          if (!v) continue;
          for (auto c : oJ[s][i])
            for (auto r : oI[s][i]) Bi(r, c) += *v++;
        }
      }
    } else
      for (std::size_t i=0; i<nB; i++) {
        auto& Bi = B[i];
        if (!Bi.active()) continue;
        for (int s=0; s<2; s++) {
          const auto ch = chs[s];
          if (!ch) continue;
          if (!parts[s]) {
            subgrid_add_from_buffers(ch->grid(), master(ch), Bi, pbuf);
            continue;
          }
          const auto& oi = oI[s][i];
          const auto& oj = oJ[s][i];
          if (oi.empty() || oj.empty()) continue;
          const int q = master(ch) + lands[s][i];
          const scalar_t* v = (q == rank) ? Bp[s][i].data() : pbuf[q];
          for (auto c : oj)
            for (auto r : oi) Bi(r, c) += *v++;
          if (q != rank) pbuf[q] += oi.size() * oj.size();
        }
      }
    xlap(xp.unpack);
  }

  // Blocks over 2D grids: each piece in the tiles of its grid, sent on to
  // the tiles of B's.
  template<typename scalar_t,typename integer_t> void
  FrontMPI<scalar_t,integer_t>::extract_2d_tiles
  (const SpMat_t& A, const VecVec_t& I, const VecVec_t& J,
   std::vector<DistMW_t>& B, const std::vector<int>& bgrid,
   std::size_t ssize, bool skip_sparse) const {
    auto& xp = extract2d_profile();
    double t_xp = MPI_Wtime();
    auto xlap = [&](double& into) {
      const double now = MPI_Wtime();
      into += now - t_xp;
      t_xp = now;
    };
    const int nprocs = P();
    std::vector<DistM_t> Bl, Br;
    std::vector<DenseM_t> Blseq, Brseq;
    if (visit(lchild_)) lchild_->get_submatrix_2d(I, J, Bl, Blseq);
    if (visit(rchild_)) rchild_->get_submatrix_2d(I, J, Br, Brseq);
    xlap(xp.children);
    std::vector<std::vector<scalar_t>> sbuf(nprocs);
    for (int p=0; p<nprocs; p++)
      sbuf[p].reserve(std::round(1.2*float(ssize)/nprocs));
    bool vl = visit(lchild_), vr = visit(rchild_);
    for (std::size_t i=0; i<I.size(); i++) {
      if (!skip_sparse) {
        TIMER_TIME(TaskType::EXTRACT_SEP_2D, 2, t_ex_sep);
        xlap(xp.pack);
        DistM_t tmp(grid(), I[i].size(), J[i].size());
        A.extract_separator_2d(this->sep_end_, I[i], J[i], tmp);
        xlap(xp.sparse);
        subgrid_copy_to_buffers
          (tmp, B[i], bgrid[3*i], bgrid[3*i+1], bgrid[3*i+2], sbuf);
      }
      if (vl) {
        if (lchild_->isMPI())
          subgrid_copy_to_buffers
            (Bl[i], B[i], bgrid[3*i], bgrid[3*i+1], bgrid[3*i+2], sbuf);
        else
          subproc_copy_to_buffers
            (Blseq[i], B[i], bgrid[3*i], bgrid[3*i+1], bgrid[3*i+2], sbuf);
      }
      if (vr) {
        if (rchild_->isMPI())
          subgrid_copy_to_buffers
            (Br[i], B[i], bgrid[3*i], bgrid[3*i+1], bgrid[3*i+2], sbuf);
        else
          subproc_copy_to_buffers
            (Brseq[i], B[i], bgrid[3*i], bgrid[3*i+1], bgrid[3*i+2], sbuf);
      }
    }
    std::vector<scalar_t,NoInit<scalar_t>> rbuf;
    std::vector<scalar_t*> pbuf;
    xlap(xp.pack);
    {
      TIMER_TIME(TaskType::EXTRACT_2D_A2A, 1, t_a2a);
      Comm().all_to_all_v(sbuf, rbuf, pbuf);
    }
    xlap(xp.a2a);
    BLACSGrid *gl = nullptr, *gr = nullptr;
    if (lchild_) gl = lchild_->grid();
    if (rchild_) gr = rchild_->grid();
    int ml = master(lchild_), mr = master(rchild_);
    for (std::size_t i=0; i<I.size(); i++) {
      if (!B[i].active()) continue;
      B[i].zero();
      if (!skip_sparse) subgrid_add_from_buffers(grid(), 0, B[i], pbuf);
      if (lchild_) subgrid_add_from_buffers(gl, ml, B[i], pbuf);
      if (rchild_) subgrid_add_from_buffers(gr, mr, B[i], pbuf);
    }
    xlap(xp.unpack);
  }

  template<typename scalar_t,typename integer_t> void
  FrontMPI<scalar_t,integer_t>::get_submatrix_2d
  (const VecVec_t& I, const VecVec_t& J,
   std::vector<DistM_t>& Bdist, std::vector<DenseM_t>&) const {
    TIMER_TIME(TaskType::GET_SUBMATRIX_2D, 3, t_ex_schur);
    for (std::size_t i=0; i<I.size(); i++) {
      Bdist.emplace_back(grid(), I[i].size(), J[i].size());
      Bdist.back().zero();
    }
    extract_CB_sub_matrix_2d(I, J, Bdist);
  }

  template<typename scalar_t,typename integer_t> void
  FrontMPI<scalar_t,integer_t>::extract_CB_sub_matrix_2d
  (const VecVec_t& I, const VecVec_t& J, std::vector<DistM_t>& B) const {
    for (std::size_t i=0; i<I.size(); i++)
      extract_CB_sub_matrix_2d(I[i], J[i], B[i]);
  }

  /**
   * Check if the child needs to be visited. Not necessary when this
   * rank is not part of the processes assigned to the child.
   */
  template<typename scalar_t,typename integer_t> bool
  FrontMPI<scalar_t,integer_t>::visit
  (const F_t* ch) const {
    if (!ch) return false;
    // TODO do this differently!!
    if (auto mpi_child = dynamic_cast<const FMPI_t*>(ch)) {
      if (mpi_child->Comm().is_null())
        return false; // child is MPI
    } else if (Comm().rank() != master(ch))
      return false; // child is sequential
    return true;
  }

  template<typename scalar_t,typename integer_t> bool
  FrontMPI<scalar_t,integer_t>::visit
  (const std::unique_ptr<F_t>& ch) const {
    return visit(ch.get());
  }

  template<typename scalar_t,typename integer_t> int
  FrontMPI<scalar_t,integer_t>::master
  (const std::unique_ptr<F_t>& ch) const {
    return master(ch.get());
  }

  template<typename scalar_t,typename integer_t> int
  FrontMPI<scalar_t,integer_t>::master(const F_t* ch) const {
    return (ch == lchild_.get()) ? 0 : P() - ch->P();
  }

  template<typename scalar_t,typename integer_t> void
  FrontMPI<scalar_t,integer_t>::extend_add_b
  (DistM_t& b, DistM_t& bupd, const DistM_t& CBl, const DistM_t& CBr,
   const DenseM_t& seqCBl, const DenseM_t& seqCBr) const {
    if (Comm().is_root()) {
      STRUMPACK_FLOPS(static_cast<long long int>(CBl.rows()*b.cols()));
      STRUMPACK_FLOPS(static_cast<long long int>(CBr.rows()*b.cols()));
    }
    std::vector<std::vector<scalar_t>> sbuf(P());
    if (visit(lchild_))
      lchild_->extend_add_column_copy_to_buffers(CBl, seqCBl, sbuf, this);
    if (visit(rchild_))
      rchild_->extend_add_column_copy_to_buffers(CBr, seqCBr, sbuf, this);
    std::vector<scalar_t,NoInit<scalar_t>> rbuf;
    std::vector<scalar_t*> pbuf;
    Comm().all_to_all_v(sbuf, rbuf, pbuf, ea_b_rsizes_[b.cols()]);
    for (auto& ch : {lchild_.get(), rchild_.get()})
      if (ch) ch->extend_add_column_copy_from_buffers
                (b, bupd, pbuf.data()+master(ch), this);
  }

  template<typename scalar_t,typename integer_t> void
  FrontMPI<scalar_t,integer_t>::extract_from_R2D
  (const DistM_t& R, DistM_t& cR, DenseM_t& seqcR,
   const FMPI_t* pa, bool visit) const {
    auto I = this->upd_to_parent(pa);
    cR = DistM_t(grid(), I.size(), R.cols(),
                 R.extract_rows(I), pa->grid()->ctxt_all());
  }

  template<typename scalar_t,typename integer_t> void
  FrontMPI<scalar_t,integer_t>::extract_b
  (const DistM_t& b, const DistM_t& bupd, DistM_t& CBl, DistM_t& CBr,
   DenseM_t& seqCBl, DenseM_t& seqCBr) const {
    std::vector<std::vector<scalar_t>> sbuf(P());
    for (auto ch : {lchild_.get(), rchild_.get()})
      if (ch) ch->extract_column_copy_to_buffers
                (b, bupd, master(ch), sbuf, this);
    std::vector<scalar_t,NoInit<scalar_t>> rbuf;
    std::vector<scalar_t*> pbuf;
    Comm().all_to_all_v(sbuf, rbuf, pbuf, ex_b_rsizes_[b.cols()]);
    if (visit(lchild_))
      lchild_->extract_column_copy_from_buffers(b, CBl, seqCBl, pbuf, this);
    if (visit(rchild_))
      rchild_->extract_column_copy_from_buffers(b, CBr, seqCBr, pbuf, this);
  }

  template<typename scalar_t,typename integer_t> long long
  FrontMPI<scalar_t,integer_t>::dense_factor_nonzeros
  (int task_depth) const {
    long long nnz = 0;
    if (!Comm().is_null() && Comm().is_root()) {
      long long dsep = this->dim_sep();
      long long dupd = this->dim_upd();
      nnz = dsep * (dsep + 2 * dupd);
    }
    if (visit(lchild_))
      nnz += lchild_->dense_factor_nonzeros(task_depth);
    if (visit(rchild_))
      nnz += rchild_->dense_factor_nonzeros(task_depth);
    return nnz;
  }

  template<typename scalar_t,typename integer_t> long long
  FrontMPI<scalar_t,integer_t>::factor_nonzeros
  (int task_depth) const {
    long long nnz = node_factor_nonzeros();
    if (visit(lchild_))
      nnz += lchild_->factor_nonzeros(task_depth);
    if (visit(rchild_))
      nnz += rchild_->factor_nonzeros(task_depth);
    return nnz;
  }

  template<typename scalar_t,typename integer_t> long long
  FrontMPI<scalar_t,integer_t>::node_factor_nonzeros() const {
    long long dsep = this->dim_sep();
    long long dupd = this->dim_upd();
    return Comm().is_root() ? dsep * (dsep + 2 * dupd) : 0;
  }

  template<typename scalar_t,typename integer_t> void
  FrontMPI<scalar_t,integer_t>::partition_fronts
  (const Opts_t& opts, const SpMat_t& A, IndexWindow<integer_t>& sorder,
   bool is_root, int task_depth) {
    if (visit(lchild_))
      lchild_->partition_fronts(opts, A, sorder, false, task_depth+1);
    if (visit(rchild_))
      rchild_->partition_fronts(opts, A, sorder, false, task_depth+1);
    this->partition(opts, A, SepEntries<integer_t>
                    {sorder.span(this->sep_begin_, this->sep_end_),
                     this->sep_begin_}, is_root, task_depth);
  }

  template<typename scalar_t,typename integer_t> void
  FrontMPI<scalar_t,integer_t>::extend_add_copy_from_buffers
  (DistM_t& F11, DistM_t& F12, DistM_t& F21, DistM_t& F22, scalar_t** pbuf,
   const FrontMPI<scalar_t,integer_t>* pa) const {
    ExtendAdd<scalar_t,integer_t>::extend_add_copy_from_buffers
      (F11, F12, F21, F22, pbuf, pa, this);
  }

  template<typename scalar_t,typename integer_t> void
  FrontMPI<scalar_t,integer_t>::extend_add_column_copy_to_buffers
  (const DistM_t& CB, const DenseM_t& seqCB,
   std::vector<std::vector<scalar_t>>& sbuf, const FMPI_t* pa) const {
    ExtendAdd<scalar_t,integer_t>::extend_add_column_copy_to_buffers
      (CB, sbuf, pa, this->upd_to_parent(pa));
  }

  template<typename scalar_t,typename integer_t> void
  FrontMPI<scalar_t,integer_t>::extend_add_column_copy_from_buffers
  (DistM_t& B, DistM_t& Bupd, scalar_t** pbuf,
   const FrontMPI<scalar_t,integer_t>* pa) const {
    ExtendAdd<scalar_t,integer_t>::extend_add_column_copy_from_buffers
      (B, Bupd, pbuf, pa, this);
  }

  template<typename scalar_t,typename integer_t> void
  FrontMPI<scalar_t,integer_t>::extract_column_copy_to_buffers
  (const DistM_t& b, const DistM_t& bupd, int ch_master,
   std::vector<std::vector<scalar_t>>& sbuf, const FMPI_t* pa) const {
    ExtendAdd<scalar_t,integer_t>::extract_column_copy_to_buffers
      (b, bupd, sbuf, pa, this);
  }

  template<typename scalar_t,typename integer_t> void
  FrontMPI<scalar_t,integer_t>::extract_column_copy_from_buffers
  (const DistM_t& b, DistM_t& CB, DenseM_t& seqCB,
   std::vector<scalar_t*>& pbuf, const FMPI_t* pa) const {
    CB = DistM_t(grid(), this->dim_upd(), b.cols());
    ExtendAdd<scalar_t,integer_t>::extract_column_copy_from_buffers
      (CB, pbuf, pa, this);
  }

  template<typename scalar_t,typename integer_t> void
  FrontMPI<scalar_t,integer_t>::skinny_ea_to_buffers
  (const DistM_t& S, const DenseM_t& seqS,
   std::vector<std::vector<scalar_t>>& sbuf, const FMPI_t* pa) const {
    ExtendAdd<scalar_t,integer_t>::skinny_extend_add_copy_to_buffers
      (S, sbuf, pa, this->upd_to_parent(pa));
  }

  template<typename scalar_t,typename integer_t> void
  FrontMPI<scalar_t,integer_t>::skinny_ea_from_buffers
  (DistM_t& S, scalar_t** pbuf, const FMPI_t* pa) const {
    ExtendAdd<scalar_t,integer_t>::skinny_extend_add_copy_from_buffers
      (S, pbuf, pa, this);
  }

  // explicit template instantiations
  template class FrontMPI<float,int>;
  template class FrontMPI<double,int>;
  template class FrontMPI<std::complex<float>,int>;
  template class FrontMPI<std::complex<double>,int>;

  template class FrontMPI<float,long int>;
  template class FrontMPI<double,long int>;
  template class FrontMPI<std::complex<float>,long int>;
  template class FrontMPI<std::complex<double>,long int>;

  template class FrontMPI<float,long long int>;
  template class FrontMPI<double,long long int>;
  template class FrontMPI<std::complex<float>,long long int>;
  template class FrontMPI<std::complex<double>,long long int>;

} // end namespace strumpack
