/*
 * STRUMPACK -- STRUctured Matrices PACKage.
 * See the license in the other files of this directory.
 */
#include "FrontH2Only.hpp"
#include "BPACK/BPACKWrapper.hpp"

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

    auto h2opts = opts.H2_options();
    // as FrontHODLR does, the tolerance tightens with the level
    h2opts.set_rel_tol(h2opts.rel_tol() / (etree_level + 1));
    h2opts.set_format(7);
    // Only the separator is eliminated; the update set is retained and its
    // Schur complement served to the parent.  A front with nothing to
    // retain (the root) is an ordinary H2 factorization.
    if (dupd) h2opts.set_H2_partial(dsep);

    if (!opts.coordinates())
      throw std::invalid_argument
        ("--h2_only needs the coordinates of the degrees of freedom: the "
         "sparse solver sets them itself after a GEOMETRIC reordering, and "
         "an application can set its own with SPOptions::set_coordinates");
    std::vector<std::size_t> idx(n);
    for (int i=0; i<n; i++) idx[i] = front_to_global(i);
    std::vector<typename RealType<scalar_t>::value_type> points;
    const int d = front_points(opts, idx, points);
    H_.reset(new bpack::BPACKMatrix<scalar_t>
             (commself_, n, points.data(), d, h2opts));

    // The front's entries, over its own index space: the sparse matrix's
    // separator part and both children's contribution blocks, which is what
    // FrontHODLR's element_extraction serves once the indices are global.
    auto Aelem = [&](std::vector<std::vector<std::size_t>>& I,
                     std::vector<std::vector<std::size_t>>& J,
                     std::vector<DenseMW_t>& B,
                     bpack::ExtractionMeta&) {
      for (auto& Ik : I) for (auto& i : Ik) i = front_to_global(i);
      for (auto& Jk : J) for (auto& j : Jk) j = front_to_global(j);
      const double t0 = t.elapsed();
      this->element_extraction(A, I, J, B, task_depth);
      t_entries += t.elapsed() - t0;
    };
    H_->compress(Aelem);
    H_->factor();

#if defined(STRUMPACK_COUNT_FLOPS)
    auto peak_mem = H_->get_stat("Mem_Peak");
    STRUMPACK_ADD_MEMORY(peak_mem*1.e6);
    STRUMPACK_SUB_MEMORY(peak_mem*1.e6);
    STRUMPACK_ADD_MEMORY((H_->get_stat("Mem_Fill") +
                          H_->get_stat("Mem_Factor")) * 1.e6);
#endif
    if (opts.print_compressed_front_stats()) {
      // as FrontH2OnlyMPI prints, with the share of the entries' callback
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
         << " %compression, time= " << time << " sec (entries "
         << t_entries << " sec)" << std::endl;
      std::cout << os.str();
    }

    if (lchild_) lchild_->release_work_memory();
    if (rchild_) rchild_->release_work_memory();
    return err_code;
  }

  template<typename scalar_t,typename integer_t> void
  FrontH2Only<scalar_t,integer_t>::CB_mult
  (Trans op, const DenseM_t& R, DenseM_t& S) const {
    if (!H_ || !H_->partial()) { S.zero(); return; }
    // The Schur complement's own product, over all of the update set.  It is
    // symmetric in shape but not in value, so a transpose would need its own
    // call; nothing asks for one yet.
    if (op != Trans::N)
      throw std::invalid_argument
        ("FrontH2Only: the Schur complement is applied untransposed only");
    H_->partial_schur_mult(R, S);
  }

  template<typename scalar_t,typename integer_t> void
  FrontH2Only<scalar_t,integer_t>::CB_extract
  (const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   std::vector<DenseM_t>& B) const {
    if (!H_ || !H_->partial()) {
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
    if (!H_ || !H_->partial()) { B.zero(); return; }
    H_->partial_schur_extract(I, J, B);
  }

  template<typename scalar_t,typename integer_t> bool
  FrontH2Only<scalar_t,integer_t>::CB_sketches
  (const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   const std::vector<bpack::SketchOmega>& W, bool transposed,
   std::vector<CBSketch<scalar_t>>& sketches) const {
    if (!H_ || !H_->partial()) return true;  // (no contribution block)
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
    H_->partial_schur_extract(I, I, CB);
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
