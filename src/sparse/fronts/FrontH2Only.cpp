/*
 * STRUMPACK -- STRUctured Matrices PACKage.
 * See the license in the other files of this directory.
 */
#include <iostream>
#include "FrontH2Only.hpp"
#include "BPACK/BPACKWrapper.hpp"
#if defined(STRUMPACK_USE_CUDA)
#include "FrontGPUKernels.hpp"
#endif

#include <array>

#include <cstdio>
#include <sstream>

namespace strumpack {

  template<typename scalar_t,typename integer_t>
  FrontH2Only<scalar_t,integer_t>::FrontH2Only
  (integer_t sep, integer_t sep_begin, integer_t sep_end,
   std::vector<integer_t>& upd)
    : FrontHODLR<scalar_t,integer_t>(sep, sep_begin, sep_end, upd) {}

  template<typename scalar_t,typename integer_t>
  FrontH2Only<scalar_t,integer_t>::~FrontH2Only() {
#if defined(STRUMPACK_COUNT_FLOPS)
    if (H_)
      STRUMPACK_SUB_MEMORY((H_->get_stat("Mem_Fill") +
                            H_->get_stat("Mem_Factor")) * 1.e6);
#endif
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontH2Only<scalar_t,integer_t>::multifrontal_factorization
  (const SpMat_t& A, const Opts_t& opts, int etree_level, int task_depth) {
    ReturnCode err_code = ReturnCode::SUCCESS;
    // On the GPU this front reads a dense child's contribution block where
    // a FrontGPU child leaves it, on the device (extract_sketch, and the
    // entries through extract_CB_sub_matrix_blocks): 0.6 GB a subtree root
    // came to the host, and the host sketched it.
    // A cb_whole joiner reads its children's contribution blocks on the host
    // (it compresses on the host, see below), so it does not pin them on the
    // device -- which also keeps those child CBs out of the GPU peak.
    const bool cb_whole_front = this->dim_upd() && !this->dim_sep();
    if (opts.H2_options().use_gpu() && this->dim_blk() && !cb_whole_front)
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
    t.start();
    double t_entries = 0.;
    const int dsep = this->dim_sep(), dupd = this->dim_upd();
    const int n = dsep + dupd;

    // TEMPORARY (crash hunt, job 61077808): the compressed-parent closure
    // compresses fronts the size gate declined, and one of them segfaults
    // inside z_c_bpack_getstats.  The library carries no usable DWARF, so
    // gdb cannot name the step; these breadcrumbs do.  Only fronts the gate
    // would have declined print, and to stderr, which is unbuffered -- the
    // last line out is the step that died.  REMOVE once the bug is fixed.
    const bool crumb = dsep < opts.compression_min_sep_size(etree_level);
    auto step = [&](const char* what) {
      if (crumb)
        std::fprintf(stderr, "[crumb] dsep= %d dupd= %d level= %d"
                     " sep_begin= %lld sep_end= %lld : %s\n", dsep, dupd,
                     etree_level, (long long)this->sep_begin(),
                     (long long)this->sep_end(), what);
    };
    step("entering");

    auto h2opts = opts.H2_options();
    // as FrontHODLR does, the tolerance tightens with the level
    h2opts.set_rel_tol(h2opts.rel_tol() / (etree_level + 1));
    h2opts.set_format(7);
    // Only the separator is eliminated; the update set is retained and its
    // Schur complement served to the parent.  A front with nothing to
    // retain (the root) is an ordinary H2 factorization.
    // n11 == 0: this front eliminates NOTHING, so its contribution block is
    // its whole matrix.  Compress it WITHOUT factoring (a factored H2 can no longer
    // serve its own entries), and serve the CB straight out of it.
    // H2_partial stays unset so ButterflyPACK builds an ordinary H2 over the
    // whole front; cb_whole records that the H2 *is* the CB, which
    // h2_partial_ == 0 could not say -- it also means "fully factored", and
    // that ambiguity is what made these fronts hand their parent ZEROS.
    const bool cb_whole = dupd && !dsep;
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
    // Compress a cb_whole joiner on the HOST, not the GPU.  These join nodes
    // (on NSTX-U order 3 they are the roots of disconnected ParMETIS
    // subdomains stitched into the tree) are every byte of the compressed-H2
    // memory, and their device compression -- the working set plus the kept
    // H2 plus the partial-CB setup -- is what exhausted the 40 GB GPU heap at
    // level 6.  They eliminate nothing and the solve never touches them, so a
    // host H2 serves exactly as well; host memory is ample (256 GB a node).
    // This moves the peak off the GPU without changing any serving protocol:
    // cb_host_ makes the device-CB fast paths decline so the GPU parent reads
    // the CB through the host fallback it already has.  (A run that is CPU to
    // begin with keeps compressing these on the host as before; cb_host_ then
    // stays false because its device-CB methods are never called.)
    if (cb_whole && h2opts.use_gpu()) {
      h2opts.set_use_gpu(false);
      cb_host_ = true;
    }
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
      // this front is one rank's alone, so it computes its own
      std::vector<int> lab;
      d = synthetic_front_points(*this, A, opts, true, points, etree_level,
                                 &lab);
      if (std::getenv("STRUMPACK_DUMP_CLOUD")) {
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
             (commself_, n, points.data(), d, h2opts));
    if (cb_whole) H_->set_cb_whole();

    // The front's entries, over its own index space: the sparse matrix's
    // separator part and both children's contribution blocks, which is what
    // FrontHODLR's element_extraction serves once the indices are global.
    // (The callbacks' loops take the rank's threads; ButterflyPACK calls
    // them from outside its parallel regions, and they call it back from
    // outside theirs.)
    auto to_global = [&](std::vector<std::vector<std::size_t>>& I,
                         std::vector<std::vector<std::size_t>>& J) {
#pragma omp parallel for schedule(dynamic, 16) if(!omp_in_parallel())
      for (std::size_t k=0; k<I.size(); k++) {
        for (auto& i : I[k]) i = front_to_global(i);
        for (auto& j : J[k]) j = front_to_global(j);
      }
    };
    auto Aelem_seq = [&](std::vector<std::vector<std::size_t>>& I,
                         std::vector<std::vector<std::size_t>>& J,
                         std::vector<DenseMW_t>& B, bpack::ExtractionMeta&) {
      to_global(I, J);
      const double t0 = t.elapsed();
      this->element_extraction(A, I, J, B, task_depth);
      t_entries += t.elapsed() - t0;
    };
    // On the GPU, through the distributed callbacks instead, whose blocks
    // lie whole on this rank (1 x 1 grids), so that the H2's ID asks for
    // the sketches of its kernel rows (d values a column) rather than the
    // rows' entries: a front of a few levels has rings spanning much of it,
    // their entries were half its dense size, and sketching them was most
    // of the device path's host time.  On the CPU the H2 children's own
    // sketches cost more than that host sketching saves (Poisson 200^3, 16
    // ranks, sequential fronts: GPU 279 -> 212 rank-s, CPU 301 -> 323).
    // (the [cb_whole] trace used to sit in this branch only, so a GPU run
    // printed nothing and looked as though no such front was ever reached)
    if (cb_whole) std::cout << "[cb_whole] front dsep= " << dsep
      << " dupd= " << dupd << " level= " << etree_level
      << ": compressing (not factored; H2 serves as the CB)"
      << std::endl;
    if (!h2opts.use_gpu()) {
      step("compress (host)");
      H_->compress(Aelem_seq);
      step("compressed");
      if (!cb_whole) { step("factor"); H_->factor(); }   // nothing to elim.
    } else {
      using DistMW_t = DistributedMatrixWrapper<scalar_t>;
      auto local = [](std::vector<DistMW_t>& B) {
        std::vector<DenseMW_t> Bl;
        Bl.reserve(B.size());
        for (auto& Bk : B)
          Bl.emplace_back(Bk.rows(), Bk.cols(), Bk.data(),
                          std::max(1, Bk.ld()));
        return Bl;
      };
      auto Aelem = [&](std::vector<std::vector<std::size_t>>& I,
                       std::vector<std::vector<std::size_t>>& J,
                       std::vector<DistMW_t>& B, bpack::ExtractionMeta&) {
        to_global(I, J);
        const double t0 = t.elapsed();
        auto Bl = local(B);
        this->element_extraction(A, I, J, Bl, task_depth);
        t_entries += t.elapsed() - t0;
      };
      auto Asketch = [&](std::vector<std::vector<std::size_t>>& I,
                         std::vector<std::vector<std::size_t>>& J,
                         const std::vector<bpack::SketchOmega>& W,
                         std::vector<DistMW_t>& Y, const std::vector<int>&,
                         bool transposed) {
        to_global(I, J);
        const double t0 = t.elapsed();
        auto Yl = local(Y);
        extract_sketch(A, I, J, W, Yl, transposed, task_depth);
        t_entries += t.elapsed() - t0;
      };
      // (one rank: the sketches straight into the H2's device outputs,
      // the children's there too)
      auto Asketch_device = [&](std::vector<std::vector<std::size_t>>& I,
                                std::vector<std::vector<std::size_t>>& J,
                                const std::vector<bpack::SketchOmega>& W,
                                bool transposed,
                                const std::vector<bpack::SketchTarget>& Y,
                                void* stream) {
        to_global(I, J);
        const double t0 = t.elapsed();
        std::vector<DenseMW_t> none;
        const bool done = extract_sketch
          (A, I, J, W, none, transposed, task_depth, &Y, stream);
        t_entries += t.elapsed() - t0;
        return done;
      };
      auto Aelem_device = [&](std::vector<std::vector<std::size_t>>& I,
                              std::vector<std::vector<std::size_t>>& J,
                              const std::vector<bpack::SketchTarget>& B,
                              void* stream) {
        to_global(I, J);
        const double t0 = t.elapsed();
        const bool done = element_extraction_device(A, I, J, B, stream);
        t_entries += t.elapsed() - t0;
        return done;
      };
      step("compress (device)");
      H_->compress(Aelem, Asketch, Asketch_device, Aelem_device);
      step("compressed");
      if (!cb_whole) { step("factor"); H_->factor(); }   // nothing to elim.
    }
    if (cb_whole) std::cout << "[cb_whole] front dupd= " << dupd
      << " level= " << etree_level << ": compressed OK" << std::endl;

    step("get_stat(Mem_Peak)");
#if defined(STRUMPACK_COUNT_FLOPS)
    auto peak_mem = H_->get_stat("Mem_Peak");
    STRUMPACK_ADD_MEMORY(peak_mem*1.e6);
    STRUMPACK_SUB_MEMORY(peak_mem*1.e6);
    STRUMPACK_ADD_MEMORY((H_->get_stat("Mem_Fill") +
                          H_->get_stat("Mem_Factor")) * 1.e6);
#endif
    step("get_stat done");
    if (opts.print_compressed_front_stats()) {
      // as FrontH2OnlyMPI prints, with the share of the entry and sketch
      // callbacks
      auto time = t.elapsed();
      const float perbyte = 1.0e6 / sizeof(scalar_t);
      float nnz[2] = {float(H_->get_stat("Mem_Fill") * perbyte),
                      float(H_->get_stat("Mem_Factor") * perbyte)};
      std::ostringstream os;
      os << "#   - H2Only front: Nsep= " << dsep << " , Nupd= " << dupd
         << " level= " << etree_level
         << "\n#        nnz(H2)= " << nnz[0] << " , nnz(factor)= " << nnz[1]
         << " , rank= " << H_->get_stat("Rank_max") << " , "
         << (float(nnz[0]+nnz[1]) / (float(n)*n) * 100.)
         << " %compression, time= " << time << " sec (callbacks "
         << t_entries << " sec)" << std::endl;
      std::cout << os.str();
    }

    // on the GPU, the first solve's setup now, in the factorization
    step("prepare_solve");
    if (H_ && !cb_whole) H_->prepare_solve();
    step("release children");
    if (lchild_) lchild_->release_work_memory();
    if (rchild_) rchild_->release_work_memory();
    step("done");
    return err_code;
  }

  template<typename scalar_t,typename integer_t> void
  FrontH2Only<scalar_t,integer_t>::CB_mult
  (Trans op, const DenseM_t& R, DenseM_t& S) const {
    if (!H_ || !H_->cb_available()) { S.zero(); return; }
    // The Schur complement's own product, over all of the update set.  It is
    // symmetric in shape but not in value, so a transpose would need its own
    // call; nothing asks for one yet.
    if (op != Trans::N)
      throw std::invalid_argument
        ("FrontH2Only: the Schur complement is applied untransposed only");
    if (H_->cb_whole()) H_->mult(Trans::N, R, S);
    else H_->partial_schur_mult(R, S);
  }

  template<typename scalar_t,typename integer_t> void
  FrontH2Only<scalar_t,integer_t>::CB_extract
  (const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   std::vector<DenseM_t>& B) const {
    if (!H_ || !H_->cb_available()) {
      for (auto& Bk : B) Bk.zero();
      return;
    }
    // All the blocks in one call, as FrontHODLR::CB_extract does:
    // ButterflyPACK's block extraction (extract_elements on a partial
    // factorization) plans the request once, where a call a block paid the
    // planning, and on the GPU a device round trip, for every block.
    H_->extract_elements(I, J, B);
  }

  template<typename scalar_t,typename integer_t> void
  FrontH2Only<scalar_t,integer_t>::CB_extract
  (const std::vector<std::size_t>& I, const std::vector<std::size_t>& J,
   DenseM_t& B) const {
    if (!H_ || !H_->cb_available()) { B.zero(); return; }
    // partial_schur_extract is 0-based into the N22 x N22 Schur complement;
    // extract_elements is 0-based into the matrix too (it adds the Fortran 1
    // itself), and for a cb_whole front those index spaces coincide
    if (H_->cb_whole()) H_->extract_elements(I, J, B);
    else H_->partial_schur_extract(I, J, B);
  }

  template<typename scalar_t,typename integer_t> bool
  FrontH2Only<scalar_t,integer_t>::CB_sketches
  (const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   const std::vector<bpack::SketchOmega>& W, bool transposed,
   std::vector<CBSketch<scalar_t>>& sketches) const {
    if (!H_ || !H_->cb_available()) return true;  // (no contribution block)
    std::vector<std::vector<std::size_t>> lW, lO, oO;
    std::vector<bpack::SketchOmega> lw;
    std::vector<std::size_t> of;
    CB_sketch_requests(*this, I, J, W, of, lW, lO, oO, lw);
#if defined(STRUMPACK_PERMUTE_CB)
    if (this->CB_perm_.size() == std::size_t(this->dim_upd()))
      for (auto* L : {&lW, &lO})
        for (auto& l : *L)
          for (auto& x : l) x = this->CB_perm_[x];
#endif
    std::vector<DenseM_t> Y;
    H_->extract_sketches_owned(lW, lO, lw, std::vector<int>(of.size(), 0),
                               transposed, Y);
    for (std::size_t q=0; q<of.size(); q++)
      sketches.push_back(CBSketch<scalar_t>{of[q], std::vector<int>(oO[q].begin(), oO[q].end()),
                                            std::move(Y[q])});
    return true;
  }

  template<typename scalar_t,typename integer_t> bool
  FrontH2Only<scalar_t,integer_t>::CB_extract_device
  (const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   const std::vector<CBBlockTarget>& B, void* stream) const {
    // Compressed on the host (a cb_whole joiner): decline so the parent reads
    // the CB through the host extraction path.
    if (cb_host_) return false;
    if (!H_ || !H_->cb_available() || !this->dim_upd()) return true;
    // (as FrontHODLR::extract_CB_sub_matrix_blocks: each block's rows and
    // columns in the update set, and their places in the parent's block)
    const std::size_t nB = I.size();
    std::vector<std::vector<std::size_t>> lI(nB), lJ(nB), oI(nB), oJ(nB);
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t b=0; b<nB; b++) {
      this->find_upd_indices(I[b], lI[b], oI[b]);
      this->find_upd_indices(J[b], lJ[b], oJ[b]);
#if defined(STRUMPACK_PERMUTE_CB)
      if (this->CB_perm_.size() == std::size_t(this->dim_upd())) {
        for (auto& li : lI[b]) li = this->CB_perm_[li];
        for (auto& lj : lJ[b]) lj = this->CB_perm_[lj];
      }
#endif
    }
    std::vector<std::vector<std::size_t>> LI, LJ;
    std::vector<bpack::SketchTarget> tg;
    std::vector<std::vector<int>> rows, cols;
    for (std::size_t b=0; b<nB; b++) {
      if (lI[b].empty() || lJ[b].empty()) continue;
      LI.push_back(std::move(lI[b]));
      LJ.push_back(std::move(lJ[b]));
      tg.push_back({B[b].p, B[b].ld});
      rows.emplace_back(oI[b].begin(), oI[b].end());
      cols.emplace_back(oJ[b].begin(), oJ[b].end());
    }
    if (LI.empty()) return true;
    return H_->extract_elements_device(LI, LJ, tg, rows, cols, stream);
  }

  template<typename scalar_t,typename integer_t> bool
  FrontH2Only<scalar_t,integer_t>::element_extraction_device
  (const SpMat_t& A, const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   const std::vector<bpack::SketchTarget>& B, void* stream) const {
#if defined(STRUMPACK_USE_CUDA)
    // (a child whose CB is on the host only would send all its entries as
    // adds: the host's blocks are asked for instead)
    for (auto* ch : {lchild_.get(), rchild_.get()})
      if (ch && !dynamic_cast<const FrontH2Only<scalar_t,integer_t>*>(ch) &&
          (ch->host_CB() || !ch->has_device_CB()))
        return false;
    const std::size_t nk = I.size();
    std::vector<CBBlockTarget> tg(nk);
    for (std::size_t k=0; k<nk; k++) tg[k] = {B[k].p, B[k].ld};
    // the host's part as entries (k, i, j, value), added on the device at
    // the end: the sparse matrix's nonzeros, and a child that could not
    // add its blocks there (no device memory) by its host copy
    std::vector<int> ek, ei, ej;
    std::vector<scalar_t> ev;
    for (auto* ch : {lchild_.get(), rchild_.get()}) {
      if (!ch) continue;
      auto sc = dynamic_cast<const FrontH2Only<scalar_t,integer_t>*>(ch);
      if (sc ? sc->CB_extract_device(I, J, tg, stream)
          : ch->extract_CB_sub_matrix_blocks_into(I, J, tg))
        continue;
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
    std::vector<std::vector<Triplet<scalar_t,int>>> nz(nk);
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t k=0; k<nk; k++)
      A.extract_separator_nonzeros(this->sep_end_, I[k], J[k], nz[k]);
    for (std::size_t k=0; k<nk; k++)
      for (const auto& t : nz[k]) {
        ek.push_back(int(k));
        ei.push_back(t.r);
        ej.push_back(t.c);
        ev.push_back(t.v);
      }
    std::vector<void*> dst(nk);
    std::vector<std::int64_t> ld(nk);
    for (std::size_t k=0; k<nk; k++) {
      dst[k] = B[k].p;
      ld[k] = B[k].ld;
    }
    gpu::add_entries(dst, ld, ek, ei, ej, ev, static_cast<cudaStream_t>(stream));
    return true;
#else
    return false;
#endif
  }

  template<typename scalar_t,typename integer_t> bool
  FrontH2Only<scalar_t,integer_t>::CB_sketches_device
  (const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   const std::vector<bpack::SketchOmega>& W, bool transposed,
   const std::vector<bpack::SketchTarget>& Y, void* stream) const {
    // Compressed on the host (a cb_whole joiner): decline so the parent
    // sketches the CB through the host CB_sketches path.
    if (cb_host_) return false;
    if (!H_ || !H_->cb_available()) return true;  // (no contribution block)
    std::vector<std::vector<std::size_t>> lW, lO, oO;
    std::vector<bpack::SketchOmega> lw;
    std::vector<std::size_t> of;
    CB_sketch_requests(*this, I, J, W, of, lW, lO, oO, lw);
#if defined(STRUMPACK_PERMUTE_CB)
    if (this->CB_perm_.size() == std::size_t(this->dim_upd()))
      for (auto* L : {&lW, &lO})
        for (auto& l : *L)
          for (auto& x : l) x = this->CB_perm_[x];
#endif
    // request q's columns go to columns oO[q] of its parent request's
    std::vector<bpack::SketchTarget> tg(of.size());
    std::vector<std::vector<int>> cols(of.size());
    for (std::size_t q=0; q<of.size(); q++) {
      tg[q] = Y[of[q]];
      cols[q].assign(oO[q].begin(), oO[q].end());
    }
    return H_->extract_sketches_device(lW, lO, lw, transposed, tg, cols, stream);
  }

  template<typename scalar_t,typename integer_t> bool
  FrontH2Only<scalar_t,integer_t>::extract_sketch
  (const SpMat_t& A, const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   const std::vector<bpack::SketchOmega>& W, std::vector<DenseMW_t>& Y,
   bool transposed, int task_depth,
   const std::vector<bpack::SketchTarget>* ydev, void* stream) const {
#if !defined(STRUMPACK_USE_CUDA)
    if (ydev) return false;
#endif
    // (on the device: a child whose CB is on the host only would send all
    // its entries as adds, so the host's sketches are asked for instead)
    if (ydev)
      for (auto* ch : {lchild_.get(), rchild_.get()})
        if (ch && !dynamic_cast<const FrontH2Only<scalar_t,integer_t>*>(ch) &&
            (ch->host_CB() || !ch->has_device_CB()))
          return false;
    const std::size_t nk = I.size();
    // the blocks: A(I, J), or A(J, I) with W over its columns
    const auto& R = transposed ? J : I;
    const auto& C = transposed ? I : J;
    // W[k]'s entries by their position among I[k] (wstart[k][p] to
    // wstart[k][p+1])
    std::vector<std::vector<int>> wstart(nk), wdest(nk);
    std::vector<std::vector<double>> wval(nk);
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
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
      if (!ydev) Y[k].zero();
    }
    // x into entry (i, q) of request k's sketch: on the host Y[k], with
    // ydev a thread's list of adds, added on the device at the end
    struct Adds {
      std::vector<int> k, i, q;
      std::vector<scalar_t> v;
    };
#if defined(_OPENMP)
    const int nthreads = omp_get_max_threads();
#else
    const int nthreads = 1;
#endif
    std::vector<Adds> adds(ydev ? nthreads : 0);
    auto addY = [&](std::size_t k, int i, int q, scalar_t x) {
      if (!ydev) {
        Y[k](i, q) += x;
        return;
      }
#if defined(_OPENMP)
      auto& a = adds[omp_get_thread_num()];
#else
      auto& a = adds[0];
#endif
      a.k.push_back(int(k));
      a.i.push_back(i);
      a.q.push_back(q);
      a.v.push_back(x);
    };
    // values of block k into its sketch: each(add) calls add(i, j, x) for
    // its value x at row i and column j of the block
    auto sketch = [&](std::size_t k, const auto& each) {
      if (!W[k].d) return;
      const auto& st = wstart[k];
      const auto& wd = wdest[k];
      const auto& wv = wval[k];
      // (W is over I: the block's rows, or with transposed its columns)
      each([&](int i, int j, scalar_t x) {
        if (x == scalar_t(0)) return;
        const int p = transposed ? j : i, q = transposed ? i : j;
        for (int e=st[p]; e<st[p+1]; e++)
          addY(k, wd[e], q, scalar_t(wv[e]) * x);
      });
    };
    for (auto* ch : {lchild_.get(), rchild_.get()}) {
      if (!ch) continue;
      // an H2 child sketches its contribution itself (with ydev into the
      // device outputs)
      auto sc = dynamic_cast<const FrontH2Only<scalar_t,integer_t>*>(ch);
      if (sc && ydev && sc->CB_sketches_device(I, J, W, transposed, *ydev, stream))
        continue;
      std::vector<CBSketch<scalar_t>> sks;
      if (sc && sc->CB_sketches(I, J, W, transposed, sks)) {
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
        for (std::size_t q=0; q<sks.size(); q++) {
          const auto& sk = sks[q];
          for (std::size_t c=0; c<sk.cp.size(); c++)
            for (int i=0; i<W[sk.k].d; i++) addY(sk.k, i, sk.cp[c], sk.Y(i, c));
        }
        continue;
      }
      // the others by their contribution blocks' values, on the rows and
      // columns in their update set only (of the side W is over, those W
      // has entries on): oR/oC their positions in the block, gR/gC their
      // indices, or with the child's CB on the host their positions in it
      // (read there in place); else a batch of blocks at a time, up to 2^25
      // entries
      std::vector<std::vector<std::size_t>> oR(nk), oC(nk), gR(nk), gC(nk);
      const auto& cu = ch->upd();
      const DenseM_t* CB = ch->host_CB();
      const bool dev = !CB && ch->has_device_CB();
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
      for (std::size_t k=0; k<nk; k++) {
        std::vector<std::size_t> lR, lC, o;
        ch->find_upd_indices(R[k], lR, o);
        const auto& st = wstart[k];
        for (std::size_t q=0; q<lR.size(); q++)
          if (transposed || st[o[q]] < st[o[q]+1]) {
            oR[k].push_back(o[q]);
            gR[k].push_back(CB || dev ? lR[q] : cu[lR[q]]);
          }
        if (oR[k].empty()) continue;
        o.clear();
        ch->find_upd_indices(C[k], lC, o);
        for (std::size_t q=0; q<lC.size(); q++)
          if (!transposed || st[o[q]] < st[o[q]+1]) {
            oC[k].push_back(o[q]);
            gC[k].push_back(CB || dev ? lC[q] : cu[lC[q]]);
          }
        if (oC[k].empty()) oR[k].clear();
      }
      std::vector<std::size_t> hit;
      for (std::size_t k=0; k<nk; k++) if (!oR[k].empty()) hit.push_back(k);
      if (dev) {
        // the CB on the device: each hit block's part (the output's
        // columns and W's side as CB positions, W's entries by their row
        // of the sketch) sketched there, then added into its columns of Y
        std::vector<CBSketchPart> parts(hit.size());
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
        for (std::size_t h=0; h<hit.size(); h++) {
          const auto k = hit[h];
          auto& p = parts[h];
          const auto& yo = transposed ? gR[k] : gC[k];
          const auto& wo = transposed ? gC[k] : gR[k];
          const auto& wpos = transposed ? oC[k] : oR[k];
          const auto& st = wstart[k];
          p.d = W[k].d;
          p.yidx.assign(yo.begin(), yo.end());
          p.widx.assign(wo.begin(), wo.end());
          p.wptr.assign(p.d+1, 0);
          for (auto q : wpos)
            for (int e=st[q]; e<st[q+1]; e++) p.wptr[wdest[k][e]+1]++;
          for (int j=0; j<p.d; j++) p.wptr[j+1] += p.wptr[j];
          p.witem.resize(p.wptr[p.d]);
          p.wval.resize(p.wptr[p.d]);
          std::vector<int> fill(p.wptr.begin(), p.wptr.end()-1);
          for (std::size_t i=0; i<wpos.size(); i++)
            for (int e=st[wpos[i]]; e<st[wpos[i]+1]; e++) {
              const int at = fill[wdest[k][e]]++;
              p.witem[at] = int(i);
              p.wval[at] = wval[k][e];
            }
        }
        if (ydev) {
          // (each part straight into its request's device output, its
          // columns at their positions there)
          std::vector<CBSketchTarget> tg(hit.size());
          for (std::size_t h=0; h<hit.size(); h++) {
            const auto k = hit[h];
            const auto& yc = transposed ? oR[k] : oC[k];
            tg[h].p = (*ydev)[k].p;
            tg[h].ld = (*ydev)[k].ld;
            tg[h].cols.assign(yc.begin(), yc.end());
          }
          if (ch->sketch_device_CB_into(transposed, parts, tg)) continue;
        }
        std::vector<scalar_t> ys;
        std::vector<std::size_t> yoff;
        if (ch->sketch_device_CB(transposed, parts, ys, yoff)) {
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
          for (std::size_t h=0; h<hit.size(); h++) {
            const auto k = hit[h];
            const auto& yc = transposed ? oR[k] : oC[k];
            const int d = W[k].d;
            const scalar_t* v = ys.data() + yoff[h];
            for (std::size_t y=0; y<yc.size(); y++)
              for (int j=0; j<d; j++) addY(k, j, yc[y], v[j + y*d]);
          }
          continue;
        }
        // (no device memory for the batch: the blocks by entries below)
        for (auto k : hit) {
          for (auto& g : gR[k]) g = cu[g];
          for (auto& g : gC[k]) g = cu[g];
        }
      }
      if (CB) {
        // a range of a block's sketch columns a thread (as below)
        std::vector<std::array<std::size_t,3>> items;
        for (auto k : hit) {
          const std::size_t nq = transposed ? oR[k].size() : oC[k].size(),
            w = std::max(std::size_t(1),
                         (std::size_t(1) << 16) /
                         (transposed ? oC[k].size() : oR[k].size()));
          for (std::size_t a=0; a<nq; a+=w)
            items.push_back({k, a, std::min(nq, a+w)});
        }
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
        for (std::size_t t=0; t<items.size(); t++) {
          const auto k = items[t][0], a0 = items[t][1], a1 = items[t][2];
          const auto &rp = oR[k], &cp = oC[k], &lr = gR[k], &lc = gC[k];
          sketch(k, [&](const auto& add) {
            const std::size_t c0 = transposed ? 0 : a0,
              c1 = transposed ? cp.size() : a1,
              r0 = transposed ? a0 : 0, r1 = transposed ? a1 : rp.size();
            for (std::size_t c=c0; c<c1; c++)
              for (std::size_t r=r0; r<r1; r++)
                add(rp[r], cp[c], (*CB)(lr[r], lc[c]));
          });
        }
        continue;
      }
      // (the batches' blocks in one buffer, kept over the batches: a new
      // one a batch faulted its pages in again)
      std::unique_ptr<scalar_t[]> buf;
      std::size_t cap = 0;
      for (std::size_t h0=0; h0<hit.size();) {
        std::size_t h1 = h0, entries = 0;
        while (h1 < hit.size() &&
               (h1 == h0 || entries + gR[hit[h1]].size()*gC[hit[h1]].size()
                <= (std::size_t(1) << 25))) {
          entries += gR[hit[h1]].size() * gC[hit[h1]].size();
          h1++;
        }
        if (entries > cap) {
          buf.reset(new scalar_t[entries]);
          cap = entries;
        }
        std::vector<std::vector<std::size_t>> Rb, Cb;
        std::vector<DenseMW_t> Bs;
        Bs.reserve(h1 - h0);
        for (std::size_t h=h0, off=0; h<h1; h++) {
          const auto k = hit[h];
          const std::size_t m = gR[k].size(), n = gC[k].size();
          Bs.emplace_back(m, n, buf.get()+off, std::max(std::size_t(1), m));
          off += m * n;
          Rb.push_back(std::move(gR[k]));
          Cb.push_back(std::move(gC[k]));
        }
        {
          const std::size_t piece = std::size_t(1) << 16;
          const std::size_t npieces = (entries + piece - 1) / piece;
#pragma omp parallel for schedule(static) if(!omp_in_parallel())
          for (std::size_t t=0; t<npieces; t++)
            std::fill(buf.get() + t*piece,
                      buf.get() + std::min(entries, (t+1)*piece), scalar_t(0));
        }
        ch->extract_CB_sub_matrix_blocks(Rb, Cb, Bs, task_depth);
        // a range of a block's sketch columns a thread, about 2^16 entries
        // (the block's columns, or with transposed its rows); a thread a
        // block waited on the largest
        std::vector<std::array<std::size_t,3>> items;
        for (std::size_t h=h0; h<h1; h++) {
          const auto& F = Bs[h-h0];
          const std::size_t nq = transposed ? F.rows() : F.cols(),
            w = std::max(std::size_t(1),
                         (std::size_t(1) << 16) /
                         std::max(std::size_t(1), transposed ? F.cols() : F.rows()));
          for (std::size_t a=0; a<nq; a+=w)
            items.push_back({h, a, std::min(nq, a+w)});
        }
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
        for (std::size_t t=0; t<items.size(); t++) {
          const auto h = items[t][0], a0 = items[t][1], a1 = items[t][2];
          const auto k = hit[h];
          const auto& F = Bs[h-h0];
          const auto& rp = oR[k];
          const auto& cp = oC[k];
          sketch(k, [&](const auto& add) {
            const std::size_t c0 = transposed ? 0 : a0,
              c1 = transposed ? F.cols() : a1,
              r0 = transposed ? a0 : 0, r1 = transposed ? a1 : F.rows();
            for (std::size_t c=c0; c<c1; c++)
              for (std::size_t r=r0; r<r1; r++)
                add(rp[r], cp[c], F(r, c));
          });
        }
        h0 = h1;
      }
    }
    // the sparse part by its nonzeros (an ID's rows lie beyond its box's
    // neighbours, so a stencil's block has few)
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t k=0; k<nk; k++) {
      std::vector<Triplet<scalar_t,int>> nz;
      A.extract_separator_nonzeros(this->sep_end_, R[k], C[k], nz);
      if (!nz.empty())
        sketch(k, [&](const auto& add) {
          for (const auto& t : nz) add(t.r, t.c, t.v); });
    }
#if defined(STRUMPACK_USE_CUDA)
    if (ydev) {
      // the host's adds, all threads' lists, on the device in one call
      Adds all;
      std::size_t n = 0;
      for (const auto& a : adds) n += a.v.size();
      all.k.reserve(n);
      all.i.reserve(n);
      all.q.reserve(n);
      all.v.reserve(n);
      for (const auto& a : adds) {
        all.k.insert(all.k.end(), a.k.begin(), a.k.end());
        all.i.insert(all.i.end(), a.i.begin(), a.i.end());
        all.q.insert(all.q.end(), a.q.begin(), a.q.end());
        all.v.insert(all.v.end(), a.v.begin(), a.v.end());
      }
      std::vector<void*> dst(nk);
      std::vector<std::int64_t> ld(nk);
      for (std::size_t k=0; k<nk; k++) {
        dst[k] = (*ydev)[k].p;
        ld[k] = (*ydev)[k].ld;
      }
      gpu::add_entries(dst, ld, all.k, all.i, all.q, all.v,
                       static_cast<cudaStream_t>(stream));
    }
#endif
    return true;
  }

  template<typename scalar_t,typename integer_t> long long
  FrontH2Only<scalar_t,integer_t>::CB_mult_flops() const {
    return H_ ? (long long)H_->get_stat("Flop_C_Mult") : 0;
  }

  template<typename scalar_t,typename integer_t>
  DenseMatrix<scalar_t>
  FrontH2Only<scalar_t,integer_t>::get_dense_CB() const {
    const std::size_t dupd = this->dim_upd();
    DenseM_t CB(dupd, dupd);
    if (!dupd || !H_) return CB;
    // the whole Schur complement by entries, in the update set's own order
    std::vector<std::size_t> I(dupd);
    for (std::size_t i=0; i<dupd; i++) I[i] = i;
    if (H_->cb_whole()) H_->extract_elements(I, I, CB);
    else H_->partial_schur_extract(I, I, CB);
    return CB;
  }

  template<typename scalar_t,typename integer_t> void
  FrontH2Only<scalar_t,integer_t>::forward_multifrontal_solve
  (DenseM_t& b, DenseM_t* work, int etree_level, int task_depth) const {
    DenseMW_t bupd(this->dim_upd(), b.cols(), work[0], 0, 0);
    bupd.zero();
    if (lchild_) {
      lchild_->forward_multifrontal_solve(b, work+1, etree_level+1, task_depth);
      DenseMW_t CBch(lchild_->dim_upd(), b.cols(), work[1], 0, 0);
      lchild_->extend_add_b(b, bupd, CBch, this);
    }
    if (rchild_) {
      rchild_->forward_multifrontal_solve(b, work+1, etree_level+1, task_depth);
      DenseMW_t CBch(rchild_->dim_upd(), b.cols(), work[1], 0, 0);
      rchild_->extend_add_b(b, bupd, CBch, this);
    }
    if (!this->dim_sep() || !H_) return;
    const int dsep = this->dim_sep(), dupd = this->dim_upd();
    DenseMW_t bloc(dsep, b.cols(), b, this->sep_begin_, 0);
    if (!dupd) {           // the root: an ordinary H2 solve
      DenseM_t rhs(bloc);
      H_->solve(rhs, bloc);
      return;
    }
    // One call gives the update set's right-hand side, b2 - F21 F11^-1 b1,
    // and leaves the state the backward solve reads.
    DenseM_t rhs(dsep + dupd, b.cols());
    for (std::size_t j=0; j<b.cols(); j++) {
      for (int i=0; i<dsep; i++) rhs(i, j) = bloc(i, j);
      for (int i=0; i<dupd; i++) rhs(dsep + i, j) = bupd(i, j);
    }
    DenseM_t out2(dupd, b.cols());
    H_->partial_forward(rhs, out2);
    bupd.copy(out2);
  }

  template<typename scalar_t,typename integer_t> void
  FrontH2Only<scalar_t,integer_t>::backward_multifrontal_solve
  (DenseM_t& y, DenseM_t* work, int etree_level, int task_depth) const {
    DenseMW_t yupd(this->dim_upd(), y.cols(), work[0], 0, 0);
    // With no update set the forward solve already left F11^-1 b1 in place,
    // which is the answer: solving again here would apply the inverse twice,
    // as FrontHODLR's backward also does nothing for the node in that case.
    if (this->dim_sep() && this->dim_upd() && H_) {
      const int dsep = this->dim_sep(), dupd = this->dim_upd();
      DenseMW_t yloc(dsep, y.cols(), y, this->sep_begin_, 0);
      {
        // the separator's part of the solution, from the update set's
        DenseM_t x2(dupd, y.cols()), x(dsep + dupd, y.cols());
        x2.copy(yupd);
        x.zero();
        H_->partial_backward(x, x2);
        for (std::size_t j=0; j<y.cols(); j++)
          for (int i=0; i<dsep; i++) yloc(i, j) = x(i, j);
      }
    }
    if (lchild_) {
      DenseMW_t CBch(lchild_->dim_upd(), y.cols(), work[1], 0, 0);
      lchild_->extract_b(y, yupd, CBch, this);
      lchild_->backward_multifrontal_solve(y, work+1, etree_level+1, task_depth);
    }
    if (rchild_) {
      DenseMW_t CBch(rchild_->dim_upd(), y.cols(), work[1], 0, 0);
      rchild_->extract_b(y, yupd, CBch, this);
      rchild_->backward_multifrontal_solve(y, work+1, etree_level+1, task_depth);
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontH2Only<scalar_t,integer_t>::release_work_memory() {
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

  template<typename scalar_t,typename integer_t> void
  FrontH2Only<scalar_t,integer_t>::release_work_memory
  (VectorPool<scalar_t>& workspace) {
    release_work_memory();
  }

  template<typename scalar_t,typename integer_t> integer_t
  FrontH2Only<scalar_t,integer_t>::front_rank(int task_depth) const {
    return H_ ? integer_t(H_->get_stat("Rank_max")) : 0;
  }

  template<typename scalar_t,typename integer_t> void
  FrontH2Only<scalar_t,integer_t>::print_rank_statistics
  (std::ostream& out) const {
    if (!H_) return;
    out << "# FrontH2Only: Nsep= " << this->dim_sep()
        << " Nupd= " << this->dim_upd()
        << " rank= " << H_->get_stat("Rank_max") << std::endl;
  }

  template<typename scalar_t,typename integer_t> long long
  FrontH2Only<scalar_t,integer_t>::node_factor_nonzeros() const {
    if (!H_) return 0;
    return (H_->get_stat("Mem_Fill") + H_->get_stat("Mem_Factor"))
      * 1.e6 / sizeof(scalar_t);
  }

  template class FrontH2Only<float,int>;
  template class FrontH2Only<double,int>;
  template class FrontH2Only<std::complex<float>,int>;
  template class FrontH2Only<std::complex<double>,int>;

  template class FrontH2Only<float,long int>;
  template class FrontH2Only<double,long int>;
  template class FrontH2Only<std::complex<float>,long int>;
  template class FrontH2Only<std::complex<double>,long int>;

  template class FrontH2Only<float,long long int>;
  template class FrontH2Only<double,long long int>;
  template class FrontH2Only<std::complex<float>,long long int>;
  template class FrontH2Only<std::complex<double>,long long int>;

} // end namespace strumpack
