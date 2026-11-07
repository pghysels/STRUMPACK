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
#ifndef FRONTAL_MATRIX_HODLR_HPP
#define FRONTAL_MATRIX_HODLR_HPP

#include "Front.hpp"
#include "FrontBLRMPI.hpp"
#include "BPACK/BPACKMatrix.hpp"
#include "BPACK/ButterflyMatrix.hpp"

// #define STRUMPACK_PERMUTE_CB

namespace strumpack {

  // An H2 front's sketch of its contribution to a parent's sketch request k
  // (CB_sketches): Y (d x |cp|) at the sketch's columns cp (positions in
  // J[k]).
  template<typename scalar_t> struct CBSketch {
    std::size_t k;
    std::vector<int> cp;
    DenseMatrix<scalar_t> Y;
  };

  // A parent's sketch requests W[k] A(I[k], J[k]) on a front's update set:
  // of[q] the requests whose rows and columns both meet it and whose W[k]
  // has entries on those rows, lW[q] and lO[q] the update-set indices of
  // the rows and the columns, oO[q] the columns' positions in J[k], w[q]
  // W[k]'s entries on lW[q], renumbered.
  template<typename scalar_t,typename integer_t> void CB_sketch_requests
  (const Front<scalar_t,integer_t>& f,
   const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   const std::vector<bpack::SketchOmega>& W, std::vector<std::size_t>& of,
   std::vector<std::vector<std::size_t>>& lW,
   std::vector<std::vector<std::size_t>>& lO,
   std::vector<std::vector<std::size_t>>& oO,
   std::vector<bpack::SketchOmega>& w) {
    // a thread a request (one when called from a parallel region), then
    // the ones that meet the update set in order
    const std::size_t nk = I.size();
    std::vector<std::vector<std::size_t>> li(nk), lj(nk), oj(nk);
    std::vector<bpack::SketchOmega> wk(nk);
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t k=0; k<nk; k++) {
      if (!W[k].d) continue;
      std::vector<std::size_t> oi;
      f.find_upd_indices(I[k], li[k], oi);
      if (li[k].empty()) continue;
      f.find_upd_indices(J[k], lj[k], oj[k]);
      if (lj[k].empty()) continue;
      std::vector<int> at(I[k].size(), -1);
      for (std::size_t t=0; t<oi.size(); t++) at[oi[t]] = t;
      wk[k].d = W[k].d;
      for (std::size_t e=0; e<W[k].row.size(); e++) {
        const int t = at[W[k].row[e]];
        if (t < 0) continue;
        wk[k].row.push_back(t);
        wk[k].dest.push_back(W[k].dest[e]);
        wk[k].val.push_back(W[k].val[e]);
      }
    }
    for (std::size_t k=0; k<nk; k++) {
      if (wk[k].row.empty() || lj[k].empty()) continue;
      of.push_back(k);
      lW.push_back(std::move(li[k]));
      lO.push_back(std::move(lj[k]));
      oO.push_back(std::move(oj[k]));
      w.push_back(std::move(wk[k]));
    }
  }

  template<typename scalar_t,typename integer_t> class FrontHODLR
    : public Front<scalar_t,integer_t> {
    using F_t = Front<scalar_t,integer_t>;
    using DenseM_t = DenseMatrix<scalar_t>;
    using DenseMW_t = DenseMatrixWrapper<scalar_t>;
    using SpMat_t = CompressedSparseMatrix<scalar_t,integer_t>;
    using VecVec_t = std::vector<std::vector<std::size_t>>;
    using Opts_t = SPOptions<scalar_t>;
    using FMPI_t = FrontMPI<scalar_t,integer_t>;
    using BLRM_t = BLR::BLRMatrix<scalar_t>;

  public:
    FrontHODLR(integer_t sep, integer_t sep_begin, integer_t sep_end,
               std::vector<integer_t>& upd);

    ~FrontHODLR();

    FrontHODLR(const FrontHODLR&) = delete;

    FrontHODLR& operator=(FrontHODLR const&) = delete;

    void extend_add_to_dense(DenseM_t& paF11, DenseM_t& paF12,
                             DenseM_t& paF21, DenseM_t& paF22,
                             const F_t* p, int task_depth) override;

    void extend_add_to_blr(BLRM_t& paF11, BLRM_t& paF12, BLRM_t& paF21,
                           BLRM_t& paF22, const F_t* p,
                           VectorPool<scalar_t>& workspace, int task_depth,
                           const Opts_t& opts) override;
    void extend_add_to_blr_col(BLRM_t& paF11, BLRM_t& paF12, BLRM_t& paF21,
                               BLRM_t& paF22, const F_t* p,
                               integer_t begin_col, integer_t end_col,
                               int task_depth, const Opts_t& opts) override;

    void
    extend_add_copy_to_buffers(std::vector<std::vector<scalar_t>>& sbuf,
                               const FMPI_t* pa) const override;
    void
    extadd_blr_copy_to_buffers(std::vector<std::vector<scalar_t>>& sbuf,
                               const FrontBLRMPI<scalar_t,integer_t>* pa)
      const override;
    void
    extadd_blr_copy_to_buffers_col(std::vector<std::vector<scalar_t>>& sbuf,
                                   const FrontBLRMPI<scalar_t,integer_t>* pa,
                                   integer_t begin_col, integer_t end_col,
                                   const Opts_t& opts)
      const override;

    void sample_CB(Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa,
                   int task_depth=0) const override;
    void sample_CB_to_F11(Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa,
                          int task_depth=0) const override;
    void sample_CB_to_F12(Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa,
                          int task_depth=0) const override;
    void sample_CB_to_F21(Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa,
                          int task_depth=0) const override;
    void sample_CB_to_F22(Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa,
                          int task_depth=0) const override;

    void element_extraction(const SpMat_t& A,
                            const VecVec_t& I, const VecVec_t& J,
                            std::vector<DenseMW_t>& B, int task_depth,
                            bool skip_sparse=false);

    void extract_CB_sub_matrix(const std::vector<std::size_t>& I,
                               const std::vector<std::size_t>& J,
                               DenseM_t& B, int task_depth) const override;
    void extract_CB_sub_matrix_blocks(const VecVec_t& I, const VecVec_t& J,
                                      std::vector<DenseM_t>& Bseq,
                                      int task_depth) const override;
    void extract_CB_sub_matrix_blocks(const VecVec_t& I, const VecVec_t& J,
                                      std::vector<DenseMW_t>& Bseq,
                                      int task_depth) const override;
    bool CB_parts() const override { return this->dim_upd() > 0; }
    void extract_CB_parts(const VecVec_t& I, const VecVec_t& J,
                          const std::vector<int>& lands,
                          std::vector<DenseM_t>& B) const override;
    // A four-block front whose F22 is an H2 built on the GPU serves a
    // parent that keeps its blocks on the device from there: F22's own
    // device blocks, added into the parent's (nothing downloaded).
    bool has_device_CB() const override { return F22_h2_gpu_; }
    bool extract_CB_sub_matrix_blocks_into
    (const VecVec_t& I, const VecVec_t& J,
     const std::vector<CBBlockTarget>& targets) const override;

    void release_work_memory() override;
    void release_work_memory(VectorPool<scalar_t>& workspace) override;

    void random_sampling(const SpMat_t& A, const Opts_t& opts, DenseM_t& Rr,
                         DenseM_t& Rc, DenseM_t& Sr, DenseM_t& Sc,
                         int etree_level, int task_depth); // TODO const?

    ReturnCode multifrontal_factorization(const SpMat_t& A, const Opts_t& opts,
                                          int etree_level=0, int task_depth=0)
      override;

    void forward_multifrontal_solve(DenseM_t& b, DenseM_t* work,
                                    int etree_level=0, int task_depth=0)
      const override;

    void backward_multifrontal_solve(DenseM_t& y, DenseM_t* work,
                                     int etree_level=0, int task_depth=0)
      const override;

    integer_t front_rank(int task_depth=0) const override;
    void print_rank_statistics(std::ostream &out) const override;
    std::string type() const override { return "FrontHODLR"; }

    // F11's points and F22's (FrontH2Only: the whole front's), under H2
    void coordinate_indices(const Opts_t& opts,
                            std::vector<integer_t>& idx) const override {
      if (opts.compression() == CompressionType::H2)
        this->append_front_indices(idx);
      F_t::coordinate_indices(opts, idx);
    }

    void partition(const Opts_t& opts, const SpMat_t& A, integer_t* sorder,
                   bool is_root=true, int task_depth=0) override;

    // protected, not private: FrontH2Only derives from this front and
    // reuses everything that moves data to and from the parent
  protected:
    bpack::BPACKMatrix<scalar_t> F11_;
    bpack::ButterflyMatrix<scalar_t> F12_, F21_;
    std::unique_ptr<bpack::BPACKMatrix<scalar_t>> F22_;
    bool F22_gpu_ = false;  // F22 built by the GPU HODLR
    // --sp_compression h2 on the GPU (one rank, not inside a dense
    // ancestor's task): F11 and F22 are H2s built on the device, which
    // take their entries there (four_block_extraction_device), and F22
    // then serves the parent's device blocks
    bool h2_gpu_ = false;
    bool F22_h2_gpu_ = false;
    // seconds spent by compress_extraction in the compression of F11,
    // its factorization, F12, F21, the Schur update and F22
    // 0-5: F11 compress/factor, F12, F21, Schur, F22; 6-7: the parts of
    // the F22 entry callback (sparse + children's blocks; the Schur's
    // entries), so F22 minus them is the H2's own compression work
    double step_time_[8] = {0., 0., 0., 0., 0., 0., 0., 0.};
    // the Schur butterfly's own timers, captured before it goes out of
    // scope: construction, then the serving breakdown its
    // extract_add_elements accumulates inside BF_ExtractElement
    // (traverse = intersections mapped to blocks and sorted, BF = the
    // butterfly entry evaluation, comm = the all-to-all)
    double schur_bf_[16] = {0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.};
    // Flop_C_Extract is reset per call inside ButterflyPACK, so the
    // Schur's serving flops are accumulated here, call by call
    double schur_xflops_ = 0.;
    // F11's inverse inside sample_Schur: ButterflyPACK sets Time_C_Mult
    // per call rather than accumulating, so it is summed here, to tell
    // S's own randomized algebra from the inverse it samples through
    double f11_inv_time_ = 0.;
    double f11_inv_calls_ = 0.;

    MPIComm commself_;
    structured::ClusterTree sep_tree_;
#if defined(STRUMPACK_PERMUTE_CB)
    std::vector<integer_t> CB_perm_, CB_iperm_;
#endif

    void draw_node(std::ostream& of, bool is_root) const override;

    // ReturnCode multifrontal_factorization_node(const SpMat_t& A, const Opts_t& opts,
    //                                            int etree_level, int task_depth);

    void fwd_solve_node(DenseM_t& b, DenseM_t* work,
                        int etree_level, int task_depth) const;
    void bwd_solve_node(DenseM_t& y, DenseM_t* work,
                        int etree_level, int task_depth) const;

    long long node_factor_nonzeros() const override;

    void construct_hierarchy(const SpMat_t& A, const Opts_t& opts,
                             int task_depth);
    void compress_sampling(const SpMat_t& A, const Opts_t& opts,
                           int task_depth);
    void compress_extraction(const SpMat_t& A, const Opts_t& opts,
                             int task_depth);
    // The front's blocks A(I[k], J[k]) (global indices) added into an
    // H2's device blocks B[k], zeroed by the caller: the children's
    // contribution blocks from their device copies, and unless skip_sparse
    // the sparse matrix's separator part, as entries.  False, nothing
    // written, when a child keeps its contribution block on the host only
    // (the host callback then serves the call).
    bool four_block_extraction_device
    (const SpMat_t& A, const VecVec_t& I, const VecVec_t& J,
     const std::vector<bpack::SketchTarget>& B, bool skip_sparse,
     void* stream) const;
    void compress_flops_F11();
    void compress_flops_F12_F21();
    void compress_flops_F22();
    void compress_flops_Schur(long long int invf11_mult_flops);

    // Every path that hands this front's contribution block to the parent
    // goes through these three -- the extend-adds and get_dense_CB, the CB
    // samples, the CB extractions -- so a front that stores the block
    // differently (FrontH2Only holds it inside one partially factored H2)
    // overrides them instead of every caller.
    virtual void CB_mult(Trans op, const DenseM_t& R, DenseM_t& S) const;
    virtual void CB_extract(const VecVec_t& I, const VecVec_t& J,
                            std::vector<DenseM_t>& B) const;
    virtual void CB_extract(const std::vector<std::size_t>& I,
                            const std::vector<std::size_t>& J,
                            DenseM_t& B) const;
    virtual long long CB_mult_flops() const;

    virtual DenseM_t get_dense_CB() const;

    using F_t::lchild_;
    using F_t::rchild_;
    using F_t::dim_sep;
    using F_t::dim_upd;
    using F_t::dim_blk;
    using F_t::sep_begin_;
    using F_t::sep_end_;
  };

  // The coordinates of a set of reordered indices, for an H2 block, in the
  // dimension the coordinates themselves have.  The reordering that produced
  // them is geometric, so an H2 clusters in the same space it used, and F11
  // and F22 of one front agree -- a separator is a slab and spreads over
  // fewer directions than the update set, but dropping the direction it is
  // flat in would give the two blocks different dimensions.
  template<typename scalar_t> int
  front_points(const SPOptions<scalar_t>& opts,
               const std::vector<std::size_t>& idx,
               std::vector<typename RealType<scalar_t>::value_type>& points) {
    const int d = opts.coordinate_dim();
    std::vector<double> xyz(std::size_t(d) * idx.size());
    opts.coordinates()(idx.size(), idx.data(), xyz.data());
    points.resize(std::size_t(d) * idx.size());
    for (std::size_t k=0; k<idx.size(); k++)
      for (int c=0; c<d; c++)
        points[d*k + c] = xyz[d*k + c];
    return d;
  }

} // end namespace strumpack

#endif //FRONTAL_MATRIX_HODLR_HPP
