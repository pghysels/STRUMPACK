/*
 * STRUMPACK -- STRUctured Matrices PACKage.
 * See the license in the other files of this directory.
 */
#include <iostream>
#include <stdexcept>
#include "StrumpackParameters.hpp"
#include "FrontH2OnlyMPI.hpp"
#include "FrontHODLR.hpp"
#include "BPACK/BPACKWrapper.hpp"

#include <algorithm>
#include <numeric>

namespace strumpack {

  template<typename scalar_t,typename integer_t>
  FrontH2OnlyMPI<scalar_t,integer_t>::FrontH2OnlyMPI
  (integer_t sep, integer_t sep_begin, integer_t sep_end,
   std::vector<integer_t>& upd, const MPIComm& comm, int total_procs)
    : FrontHODLRMPI<scalar_t,integer_t>
    (sep, sep_begin, sep_end, upd, comm, total_procs) {}

  template<typename scalar_t,typename integer_t>
  FrontH2OnlyMPI<scalar_t,integer_t>::~FrontH2OnlyMPI() {
#if defined(STRUMPACK_COUNT_FLOPS)
    if (H_)
      STRUMPACK_SUB_MEMORY((H_->get_stat("Mem_Fill") +
                            H_->get_stat("Mem_Factor")) * 1.e6);
#endif
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontH2OnlyMPI<scalar_t,integer_t>::multifrontal_factorization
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
    TaskTimer t("FrontH2OnlyMPI_factor");
    if (opts.print_compressed_front_stats()) t.start();
    const int dsep = dim_sep(), dupd = dim_upd(), n = dsep + dupd;

    auto h2opts = opts.H2_options();
    // as FrontHODLRMPI does, the tolerance tightens with the level
    h2opts.set_rel_tol(h2opts.rel_tol() / (etree_level + 1));
    h2opts.set_format(7);
    // Only the separator is eliminated; the update set is retained and its
    // Schur complement served to the parent.  A front with nothing to
    // retain (the root) is an ordinary H2 factorization.
    const bool cb_whole = dupd && !dsep;
    /*
     * n11 == 0: a front that eliminates NOTHING (dim_sep()==0).  The
     * separator tree carries such nodes -- EliminationTree::setup_tree names
     * the dim_sep==0 padding -- and they are pure merge nodes: their update
     * set is their children's, and their contribution block IS their whole
     * matrix.  There is no F11 to factor and no Schur complement to form.
     *
     * So: compress, do NOT factor, and serve the CB out of the unfactored
     * H2.  Factoring would be wrong twice over -- it would factor a matrix
     * the parent still has to read, and a factored H2 can no longer serve
     * its own entries at all.
     *
     * H2_partial is deliberately left unset: BPACKMatrix only passes it to
     * ButterflyPACK when it is > 0, so the H2 is built as an ordinary one
     * over the whole front, which is what we want.  cb_whole then says "that
     * H2 is the contribution block" -- the thing h2_partial_ == 0 could not
     * express, since it also means "a full factorization", and that
     * ambiguity is why these fronts used to hand their parent ZEROS.
     */
    if (dupd && dsep) h2opts.set_H2_partial(dsep);
    // A cb_whole front only has to serve its entries and its products, and
    // that is what compression-only (ButterflyPACK's precon 2) is for -- the
    // four-block front's F22 already uses it.  It is NOT the same as merely
    // skipping factor(): for an H2 the entries are read, and the compression
    // actually done, inside c_bpack_factor, and that pass is also the only
    // one that fills the rank statistics.  Skipping it left
    // stats%rankmax_of_level_global unallocated, and get_stat("Rank_max")
    // takes maxval of it with no allocated() guard, so the front segfaulted
    // in z_c_bpack_getstats right after printing its own breadcrumb (jobs
    // 61077808, 61080117/8).  compress() runs the precon-2 pass itself and
    // keeps the element callbacks alive, which a factored H2 does not.
    if (cb_whole) h2opts.set_compression_only(true);
    // Compress a cb_whole joiner on the HOST, not the GPU -- the same move as
    // in FrontH2Only, for the multi-rank join nodes.  On NSTX-U order 3 these
    // disconnected-subdomain join fronts carry the compressed-H2 memory and
    // overflow the 40 GB GPU heap at the distributed levels; they eliminate
    // nothing and the solve never touches them, so a host H2 serves just as
    // well, and host memory is ample.  A multi-rank front STAYS multi-rank --
    // only its compute moves to the CPU -- so the distributed entry/sketch
    // rounds its parent reads through are unchanged, and no collective or
    // serving path is altered (a globally CPU run already has use_gpu false
    // here, so this is a no-op there).
    if (cb_whole && h2opts.use_gpu()) h2opts.set_use_gpu(false);
    if (cb_whole) {
      // TEMPORARY (2026-11-10): is a dim_sep==0 node a pass-through?  Its CB
      // is the extend-add of its children's, so if exactly ONE child has any
      // rows and its update set is IDENTICAL to this front's, then this
      // front's CB *is* that child's and compressing a dupd x dupd H2 here is
      // pure waste -- on NSTX order 3 that is 34866^2, and it is what
      // exhausted the GPU heap in job 61081848.  If instead two children must
      // be merged, the compression is necessary.  Measure, do not guess.
      std::ostringstream pr;
      pr << "[cb_whole-probe] dsep= 0 dupd= " << dupd
         << " level= " << etree_level << " children:";
      int nonempty = 0; bool identical = false;
      for (auto* ch : {lchild_.get(), rchild_.get()}) {
        if (!ch) { pr << " (none)"; continue; }
        pr << " {" << ch->type() << " dsep= " << ch->dim_sep()
           << " dupd= " << ch->dim_upd() << "}";
        if (ch->dim_blk() > 0) {
          nonempty++;
          if (ch->upd() == this->upd()) identical = true;
        }
      }
      pr << "  nonempty_children= " << nonempty
         << "  one_child_upd_identical= " << (nonempty == 1 && identical)
         << (nonempty == 1 && identical ? "  => PASS-THROUGH (could forward)"
                                        : "  => must merge/compress");
      std::cout << pr.str() << std::endl;
    }

    const bool synth = use_synthetic_points(opts);
    if (!synth && !opts.coordinates())
      throw std::invalid_argument
        ("--h2_only needs the coordinates of the degrees of freedom: the "
         "sparse solver sets them itself after a GEOMETRIC reordering; with "
         "any other ordering the application passes them with "
         "set_coordinates, or --sp_synthetic_coords 1 computes them from "
         "the front's own graph");
    std::vector<typename RealType<scalar_t>::value_type> points;
    int d = 0;
    if (synth) {
      // collective: all of this front's ranks share the eigensolve and
      // all of them come out with the whole cloud.  The broadcast after it
      // is belt and braces -- they agree by construction, since every
      // number a branch is taken on comes out of a reduction -- but a
      // cloud differing in the last bit between two ranks gives them
      // different Morton trees, and that shows up as a hang inside
      // ButterflyPACK rather than as a wrong answer, so a megabyte a front
      // is a cheap thing to pay for certainty
      std::vector<int> lab;
      d = synthetic_front_points(*this, A, opts, Comm().rank() == 0, points,
                                 etree_level, &lab, &Comm());
      Comm().broadcast(points.data(), points.size());
      if (Comm().rank() == 0 && std::getenv("STRUMPACK_DUMP_CLOUD")) {
        std::vector<std::size_t> idx(n);
        for (int i=0; i<n; i++) idx[i] = front_to_global(i);
        dump_front_clouds(opts, idx, points, d, dsep, etree_level, 0, &lab);
      }
    } else {
      std::vector<std::size_t> idx(n);
      for (int i=0; i<n; i++) idx[i] = front_to_global(i);
      d = front_points(opts, idx, points);
    }
    H_.reset(new bpack::BPACKMatrix<scalar_t>
             (Comm(), n, points.data(), d, h2opts));
    if (cb_whole) H_->set_cb_whole();

    // The front's entries, over its own index space: the sparse matrix's
    // separator part and both children's contribution blocks, which is what
    // FrontMPI's extract_2d serves once the indices are global.  An H2 over
    // the front's ranks reaches its entries through the collective rounds
    // (elem_extract 1), which hand every rank the same block list, so this
    // callback is called in lockstep and may stay collective.
    auto Aelem = [&](VecVec_t& I, VecVec_t& J, std::vector<DistMW_t>& B,
                     bpack::ExtractionMeta&) {
      for (auto& Ik : I) for (auto& i : Ik) i = front_to_global(i);
      for (auto& Jk : J) for (auto& j : Jk) j = front_to_global(j);
      this->extract_2d(A, I, J, B);
    };
    // The ID's sketches of its kernel rows, Omega A(rows, B) and Omega A(B,
    // rows)^T, sketched where the pieces of those blocks lie, so that only
    // d x |B| values a block travel instead of the rows' entries.
    auto Asketch = [&](VecVec_t& I, VecVec_t& J,
                       const std::vector<bpack::SketchOmega>& W,
                       std::vector<DistMW_t>& Y, const std::vector<int>& owner,
                       bool transposed) {
      for (auto& Ik : I) for (auto& i : Ik) i = front_to_global(i);
      for (auto& Jk : J) for (auto& j : Jk) j = front_to_global(j);
      this->extract_sketch_2d(A, I, J, W, Y, owner, transposed);
    };
    { TIMER_TIME(TaskType::HSS_COMPRESS, 0, t_compress);
      if (cb_whole) std::cout << "[cb_whole] front dsep= " << dsep
        << " dupd= " << dupd << " level= " << etree_level
        << ": compressing (not factored; H2 serves as the CB)"
        << std::endl;
      H_->compress(Aelem, Asketch); }
      if (cb_whole) std::cout << "[cb_whole] front dupd= " << dupd
        << " level= " << etree_level << ": compressed OK"
        << std::endl;
    { TIMER_TIME(TaskType::HSS_FACTOR, 0, t_fact);
      // nothing to eliminate, and factoring would destroy the entries the
      // parent still has to read
      if (!cb_whole) H_->factor(); }

#if defined(STRUMPACK_COUNT_FLOPS)
    auto peak_mem = H_->get_stat("Mem_Peak");
    STRUMPACK_ADD_MEMORY(peak_mem*1.e6);
    STRUMPACK_SUB_MEMORY(peak_mem*1.e6);
    STRUMPACK_ADD_MEMORY((H_->get_stat("Mem_Fill") +
                          H_->get_stat("Mem_Factor")) * 1.e6);
#endif
    if (opts.print_compressed_front_stats()) {
      auto time = t.elapsed();
      const float perbyte = 1.0e6 / sizeof(scalar_t);
      float nnz[2] = {float(H_->get_stat("Mem_Fill") * perbyte),
                      float(H_->get_stat("Mem_Factor") * perbyte)};
      double rank = H_->get_stat("Rank_max");
      Comm().reduce(nnz, 2, MPI_SUM);
      Comm().reduce(&rank, 1, MPI_MAX);
      if (Comm().is_root())
        std::cout << "#   - H2OnlyMPI front: Nsep= " << dsep
                  << " , Nupd= " << dupd << " level= " << etree_level
                  << "\n#        nnz(H2)= " << nnz[0]
                  << " , nnz(factor)= " << nnz[1]
                  << " , rank= " << rank << " , "
                  << (float(nnz[0]+nnz[1]) / (float(n)*n) * 100.)
                  << " %compression, time= " << time << " sec" << std::endl;
      if (etree_level == 0) {
        // the entry callbacks of every distributed front (FrontMPI.hpp)
        auto& ep = extract2d_profile();
        double esum[14] = {ep.children, ep.allreduce, ep.sparse, ep.pack,
                           ep.a2a, ep.unpack, ep.calls, ep.cb_find,
                           ep.cb_extract, ep.cb_repack, ep.cb_route,
                           ep.entries, ep.blocks, ep.cb_entries}, emax[14];
        std::copy(esum, esum+14, emax);
        Comm().reduce(esum, 14, MPI_SUM);
        Comm().reduce(emax, 14, MPI_MAX);
        if (Comm().is_root()) {
          const char* en[6] = {"children", "allreduce", "sparse",
                               "pack", "a2a", "unpack"};
          std::cout << "#   - extract_2d profile, all fronts"
                    << " (sum over ranks / max per rank, sec):\n";
          for (int x=0; x<6; x++)
            std::cout << "#        " << en[x] << "= " << esum[x]
                      << " / " << emax[x] << "\n";
          std::cout << "#        calls= " << esum[6] << " / " << emax[6]
                    << " , entries= " << esum[11] << " / " << emax[11]
                    << " , blocks= " << esum[12] << " / " << emax[12] << "\n"
                    << "#   - of children, the compressed-child CB path"
                    << " (sum / max, sec):\n"
                    << "#        find+make blocks= " << esum[7] << " / " << emax[7]
                    << "\n#        serve CB= " << esum[8] << " / " << emax[8]
                    << "\n#        repack= " << esum[9] << " / " << emax[9]
                    << "\n#        a2a= " << esum[10] << " / " << emax[10]
                    << "\n#        CB entries= " << esum[13] << " / " << emax[13]
                    << std::endl;
        }
        const auto sk = FHOD_t::sketch_profile(Comm());
        if (!sk.empty()) std::cout << sk << std::flush;
      }
    }
    // on the GPU, the first solve's setup now, in the factorization
    if (H_ && !cb_whole) H_->prepare_solve();
    if (lchild_) lchild_->release_work_memory();
    if (rchild_) rchild_->release_work_memory();
    return err_code;
  }

  template<typename scalar_t,typename integer_t> void
  FrontH2OnlyMPI<scalar_t,integer_t>::CB_mult
  (Trans op, const DistM_t& R, DistM_t& S) const {
    if (!H_ || !H_->cb_available()) { S.zero(); return; }
    // The Schur complement's own product, over all of the update set.  It is
    // symmetric in shape but not in value, so a transpose would need its own
    // call; nothing asks for one yet.
    if (op != Trans::N)
      throw std::invalid_argument
        ("FrontH2OnlyMPI: the Schur complement is applied untransposed only");
    if (H_->cb_whole()) {
      // the whole H2 is the CB, so the distributed product applies straight
      // to it and nothing has to be replicated
      H_->mult(Trans::N, R, S);
      return;
    }
    // the partial factorization's vectors are replicated, over all of F22
    DenseM_t X2(R.all_gather()), Y2(X2.rows(), X2.cols());
    H_->partial_schur_mult(X2, Y2);
    S.scatter(Y2);
  }

  template<typename scalar_t,typename integer_t> void
  FrontH2OnlyMPI<scalar_t,integer_t>::CB_extract
  (const VecVec_t& I, const VecVec_t& J, std::vector<DistM_t>& B) const {
    if (!H_ || !H_->cb_available()) {
      for (auto& Bk : B) Bk.zero();
      return;
    }
    // On a partial factorization ButterflyPACK's block extraction serves
    // the Schur complement's blocks, each whole onto one rank and then
    // spread over the destination's grid, so the indices are positions in
    // the update set and nothing is replicated.
    H_->extract_elements(I, J, B);
  }

  template<typename scalar_t,typename integer_t> bool
  FrontH2OnlyMPI<scalar_t,integer_t>::CB_sketches
  (const VecVec_t& I, const VecVec_t& J,
   const std::vector<bpack::SketchOmega>& W, bool transposed,
   std::vector<CBSketch>& sketches) const {
    if (!H_ || !H_->cb_available()) return true;  // (no contribution block)
    // each request's part in the update set
    VecVec_t lW, lO;
    std::vector<bpack::SketchOmega> lw;
    std::vector<std::size_t> of;
    std::vector<std::vector<std::size_t>> oO;
    CB_sketch_requests(*this, I, J, W, of, lW, lO, oO, lw);
#if defined(STRUMPACK_PERMUTE_CB)
    if (this->CB_perm_.size() == std::size_t(this->dim_upd()))
      for (auto* L : {&lW, &lO})
        for (auto& l : *L)
          for (auto& x : l) x = this->CB_perm_[x];
#endif
    // each sketch whole on the rank with the fewest values so far, the
    // largest first (the same choice on every rank)
    const int P = Comm().size(), rank = Comm().rank();
    std::vector<std::size_t> order(of.size());
    std::iota(order.begin(), order.end(), 0);
    auto size = [&](std::size_t q) { return double(lw[q].d) * lO[q].size(); };
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) { return size(a) > size(b); });
    std::vector<int> owner(of.size());
    std::vector<double> load(P, 0.);
    for (auto q : order) {
      const int p = std::min_element(load.begin(), load.end()) - load.begin();
      owner[q] = p;
      load[p] += size(q);
    }
    std::vector<DenseM_t> Y;
    H_->extract_sketches_owned(lW, lO, lw, owner, transposed, Y);
    for (std::size_t q=0; q<of.size(); q++) {
      if (owner[q] != rank) continue;
      sketches.push_back(CBSketch{of[q], std::vector<int>(oO[q].begin(), oO[q].end()),
                                  std::move(Y[q])});
    }
    return true;
  }

  template<typename scalar_t,typename integer_t> void
  FrontH2OnlyMPI<scalar_t,integer_t>::extract_CB_parts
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
      if (this->CB_perm_.size() == std::size_t(dim_upd())) {
        for (auto& i : li[k]) i = this->CB_perm_[i];
        for (auto& j : lj[k]) j = this->CB_perm_[j];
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
    const int rank = Comm().rank();
    std::vector<DenseM_t> Y;
    if (!H_ || !H_->cb_available()) {
      Y.resize(of.size());
      for (std::size_t q=0; q<of.size(); q++)
        if (owner[q] == rank) {
          Y[q] = DenseM_t(lI[q].size(), lJ[q].size());
          Y[q].zero();
        }
    } else {
      TIMER_TIME(TaskType::EXTRACT_ELEMS, 2, t_a2a);
      // each part summed straight onto its rank: ButterflyPACK's own 1x1
      // layout, no spread over this front's grid
      H_->extract_elements_owned(lI, lJ, owner, Y);
    }
    for (std::size_t q=0; q<of.size(); q++)
      if (owner[q] == rank) B[of[q]] = std::move(Y[q]);
    xlap(xp.cb_extract);
  }

  template<typename scalar_t,typename integer_t> DistributedMatrix<scalar_t>
  FrontH2OnlyMPI<scalar_t,integer_t>::get_dense_CB() const {
    const int dupd = dim_upd();
    DistM_t CB(grid(), dupd, dupd);
    if (!dupd || !H_ || !H_->cb_available()) { CB.zero(); return CB; }
    // The whole Schur complement, in the update set's own order, as one
    // strip of columns per grid rank: a strip is served whole onto one rank
    // before it is spread over the grid, so no rank holds the whole block.
    const int ngrid = std::max(grid() ? grid()->npactives() : 1, 1);
    /*
     * A strip at a time, and no strip wider than STRIP_COLS.
     *
     * This used to size the strips by the grid (cw = dupd/ngrid) and hold
     * ALL of them at once, so the peak was CB plus a second full dupd x dupd
     * worth of strips.  On a front with dim_upd 34866 sitting on a 2-rank
     * grid that is 19.5 GB twice over, ~20 GB a rank, and it is why three
     * arms of NSTX-U order 3 (job 61067496) were OOM-killed at 96-103 GB a
     * rank.  Extracting and copying one strip at a time drops the peak to CB
     * plus one strip; capping the width keeps that strip small even when the
     * grid is tiny, which is exactly the case that hurt.
     *
     * The strip count must be identical on every rank of the front or the
     * extraction rounds deadlock (ButterflyPACK syncs before its
     * collectives), so it is derived only from dupd, the cap and npactives
     * -- all of which are front-wide.  It is never smaller than the old
     * ngrid, so no strip is ever wider than it used to be.
     *
     * This does NOT remove the dupd x dupd CB itself: the extend-add packer
     * hands the parent one dense DistM_t and its send order is a contract
     * shared with the other front types.  Removing it means packing strip by
     * strip in the packer's own block order, which is a separate change.
     */
    const int STRIP_COLS = 8192;
    const int nstrip = std::max(std::min(ngrid, dupd),
                                (dupd + STRIP_COLS - 1) / STRIP_COLS);
    const int cw = (dupd + nstrip - 1) / nstrip;
    for (int q=0; q<nstrip; q++) {
      const int c0 = std::min(q*cw, dupd), c1 = std::min(c0+cw, dupd);
      VecVec_t I(1), J(1);
      std::vector<DistM_t> S(1);
      I[0].resize(dupd);
      for (int i=0; i<dupd; i++) I[0][i] = i;
      J[0].resize(c1-c0);
      for (int c=c0; c<c1; c++) J[0][c-c0] = c;
      S[0] = DistM_t(grid(), dupd, c1-c0);
      H_->extract_elements(I, J, S);
      if (S[0].cols())
        copy(dupd, S[0].cols(), S[0], 0, 0, CB, 0, c0, grid()->ctxt_all());
    }
    return CB;
  }

  template<typename scalar_t,typename integer_t> void
  FrontH2OnlyMPI<scalar_t,integer_t>::forward_multifrontal_solve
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
    if (!dim_sep() || !H_ || Comm().is_null()) return;
    TIMER_TIME(TaskType::SOLVE_LOWER, 0, t_s);
    const int dsep = dim_sep(), dupd = dim_upd();
    if (!dupd) {               // the root: an ordinary H2 solve
      DistM_t rhs(b);
      H_->solve(rhs, b);
      return;
    }
    // The front's right-hand side, the separator's rows then the update
    // set's, in the H2's own 1D row distribution: one call then gives the
    // update set's right-hand side, b2 - F21 F11^-1 b1, and leaves the
    // state the backward solve reads.
    DistM_t rhs(grid(), dsep + dupd, b.cols());
    copy(dsep, b.cols(), b, 0, 0, rhs, 0, 0, grid()->ctxt_all());
    copy(dupd, b.cols(), bupd, 0, 0, rhs, dsep, 0, grid()->ctxt_all());
    DenseM_t B1D(H_->lrows(), b.cols());
    H_->redistribute_2D_to_1D(rhs, B1D);
    DenseM_t out2(dupd, b.cols());
    H_->partial_forward(B1D, out2);
    bupd.scatter(out2);
  }

  template<typename scalar_t,typename integer_t> void
  FrontH2OnlyMPI<scalar_t,integer_t>::backward_multifrontal_solve
  (DenseM_t& yloc, DistM_t* ydist, DistM_t& yupd, DenseM_t& seqyupd,
   int etree_level) const {
    DistM_t& y = ydist[this->sep_];
    // With no update set the forward solve already left F11^-1 b1 in place,
    // which is the answer: solving again here would apply the inverse twice,
    // as FrontHODLRMPI's backward also does nothing for the node in that
    // case.
    if (dim_sep() && dim_upd() && H_ && !Comm().is_null()) {
      TIMER_TIME(TaskType::SOLVE_UPPER, 0, t_s);
      const int dsep = dim_sep(), dupd = dim_upd();
      // the separator's part of the solution, from the update set's
      DenseM_t X2(yupd.all_gather());
      DenseM_t X1D(H_->lrows(), y.cols());
      X1D.zero();
      H_->partial_backward(X1D, X2);
      DistM_t x(grid(), dsep + dupd, y.cols());
      H_->redistribute_1D_to_2D(X1D, x);
      copy(dsep, y.cols(), x, 0, 0, y, 0, 0, grid()->ctxt_all());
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

  template<typename scalar_t,typename integer_t> void
  FrontH2OnlyMPI<scalar_t,integer_t>::release_work_memory() {
    if (H_ && H_->cb_whole()) {
      /*
       * A cb_whole front eliminates nothing, so the solve never touches it:
       * forward_multifrontal_solve returns on !dim_sep() after assembling
       * bupd, and the backward sweep is gated on dim_sep() too.  Its parent
       * has consumed the contribution block by the time release_work_memory
       * runs (the parent calls it at the end of its own factorization, after
       * compressing).  So the WHOLE H2 goes here, not just a Schur
       * complement -- otherwise every padding node would hold a compressed
       * dim_upd x dim_upd for the rest of the run, which is the memory this
       * change exists to reclaim.
       */
      H_.reset();
      return;
    }
    if (H_ && H_->partial()) H_->partial_schur_release();
  }

  template<typename scalar_t,typename integer_t> integer_t
  FrontH2OnlyMPI<scalar_t,integer_t>::front_rank(int task_depth) const {
    return H_ ? integer_t(H_->get_stat("Rank_max")) : 0;
  }

  template<typename scalar_t,typename integer_t> long long
  FrontH2OnlyMPI<scalar_t,integer_t>::node_factor_nonzeros() const {
    if (!H_) return 0;
    return (H_->get_stat("Mem_Fill") + H_->get_stat("Mem_Factor"))
      * 1.e6 / sizeof(scalar_t);
  }

  // explicit template instantiations
  template class FrontH2OnlyMPI<float,int>;
  template class FrontH2OnlyMPI<double,int>;
  template class FrontH2OnlyMPI<std::complex<float>,int>;
  template class FrontH2OnlyMPI<std::complex<double>,int>;

  template class FrontH2OnlyMPI<float,long int>;
  template class FrontH2OnlyMPI<double,long int>;
  template class FrontH2OnlyMPI<std::complex<float>,long int>;
  template class FrontH2OnlyMPI<std::complex<double>,long int>;

  template class FrontH2OnlyMPI<float,long long int>;
  template class FrontH2OnlyMPI<double,long long int>;
  template class FrontH2OnlyMPI<std::complex<float>,long long int>;
  template class FrontH2OnlyMPI<std::complex<double>,long long int>;

} // end namespace strumpack
