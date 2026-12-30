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

#include <sstream>
#include <fstream>
#include <iomanip>
#include <cstdlib>
#include <limits>
#include <unistd.h>

#include "Front.hpp"
#include "FrontBLRMPI.hpp"
#include "SyntheticCoords.hpp"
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
    bool compressed_CB() const override { return true; }

    // F11's points and F22's (FrontH2Only: the whole front's), under H2
    void coordinate_indices(const Opts_t& opts,
                            std::vector<integer_t>& idx) const override {
      if (opts.compression() == CompressionType::H2)
        this->append_front_indices(idx);
      F_t::coordinate_indices(opts, idx);
    }

    void partition(const Opts_t& opts, const SpMat_t& A, SepEntries<integer_t> sorder,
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

  // Whether this front's coordinates are to be computed from its own graph
  // rather than taken from the options' callback.
  template<typename scalar_t> inline bool
  use_synthetic_points(const SPOptions<scalar_t>& opts) {
    return opts.synthetic_coordinates() == 2 ||
      (opts.synthetic_coordinates() == 1 && !opts.coordinates());
  }

  // Diagnostic only, and off unless STRUMPACK_DUMP_CLOUD names a writable
  // directory: write a front's two clouds side by side, the coordinates the
  // embedding produced and the ones the mesh has for the same indices, so
  // they can be looked at instead of summarized.  No scalar statistic shows
  // a warp; the slope, the Spearman and the admissibility counts all missed
  // what a picture makes obvious.  Top of the tree only (level at or below
  // STRUMPACK_DUMP_CLOUD_LEVELS, default 2) and strided to at most 15000
  // points, which is already more than a plot can use.
  template<typename scalar_t> void
  dump_front_clouds(const SPOptions<scalar_t>& opts,
                    const std::vector<std::size_t>& idx,
                    const std::vector<typename RealType<scalar_t>::value_type>& emb,
                    int d_emb, int dsep, int etree_level, int tag,
                    const std::vector<int>* comp = nullptr) {
    static const char* dir = std::getenv("STRUMPACK_DUMP_CLOUD");
    if (!dir || !opts.coordinates()) return;
    static const int maxlvl = []() {
      const char* s = std::getenv("STRUMPACK_DUMP_CLOUD_LEVELS");
      return s ? std::atoi(s) : 2;
    }();
    const int n = int(idx.size());
    if (etree_level > maxlvl || n < 64) return;
    std::vector<typename RealType<scalar_t>::value_type> tru;
    const int d_t = front_points(opts, idx, tru);
    const int stride = std::max(1, n / 15000);
    // unique even when two ranks each hold a serial front of the same
    // size at the same level, which Poisson does at every level
    static int seq = 0;
    std::ostringstream fn;
    fn << dir << "/cloud_lvl" << etree_level << "_N" << n << "_s" << dsep
       << "_p" << int(getpid()) << "_" << seq++ << "_t" << tag << ".txt";
    std::ofstream os(fn.str());
    if (!os) return;
    os << "# N= " << n << " dsep= " << dsep << " dupd= " << (n - dsep)
       << " level= " << etree_level << " d_true= " << d_t
       << " d_emb= " << d_emb << " stride= " << stride << "\n"
       << "# gidx sep comp true[d_true] emb[d_emb]\n" << std::setprecision(10);
    for (int i=0; i<n; i+=stride) {
      os << idx[i] << ' ' << (i < dsep ? 1 : 0) << ' '
         << ((comp && int(comp->size()) == n) ? (*comp)[i] : -1);
      for (int c=0; c<d_t; c++) os << ' ' << tru[std::size_t(d_t)*i + c];
      for (int c=0; c<d_emb; c++) os << ' ' << emb[std::size_t(d_emb)*i + c];
      os << '\n';
    }
  }

  // G3: the front's coordinates computed from its own filled graph, over
  // the front's whole index space -- the separator first, then the update
  // set, which is the order front_to_global uses.
  //
  // Collective on the front's ranks, all of which take part in the
  // eigensolve and all of which come out with the whole embedding.  Only
  // the rank with compute set prints it, and it is still that rank's copy
  // the caller broadcasts: the ranks agree by construction -- every number
  // a branch is taken on comes out of a reduction -- and a broadcast of a
  // megabyte a front is a cheap way to be certain, because coordinates
  // differing in the last bit give different Morton trees and the symptom
  // is a hang inside ButterflyPACK rather than a wrong answer.
  template<typename scalar_t,typename integer_t> int
  synthetic_front_points
  (const Front<scalar_t,integer_t>& f,
   const CompressedSparseMatrix<scalar_t,integer_t>& A,
   const SPOptions<scalar_t>& opts, bool compute,
   std::vector<typename RealType<scalar_t>::value_type>& points,
   int etree_level,
   std::vector<int>* comp_label = nullptr
#if defined(STRUMPACK_USE_MPI)
   , const MPIComm* comm = nullptr
#endif
   ) {
    const int d = std::max(1, opts.synthetic_coordinate_dim());
    const std::size_t n = f.dim_sep() + f.dim_upd();
    points.assign(std::size_t(d) * n, 0.);
    FrontGraph g;
    // Every rank of the front contributes the edges whose row it holds and
    // the root puts them together: the proportional mapping does not give
    // one rank the whole front, and a root that assembled the graph from
    // its own rows alone would silently get a graph in pieces -- the root
    // front of 100^3 under METIS on 64 ranks came out as 2630 components
    // where one rank with the whole matrix sees one.  The embedding itself
    // stays on the root, because that is what makes every rank of the
    // front agree on it bit for bit.
    std::vector<std::pair<int,int>> e;
    f.front_edges(A, e);
#if defined(STRUMPACK_USE_MPI)
    if (comm && comm->size() > 1) {
      const int P = comm->size(), pr = comm->rank();
      std::vector<int> cnts(P, 0), displs(P, 0);
      cnts[pr] = int(2*e.size());
      comm->all_gather(cnts.data(), 1);
      std::size_t tot = 0;
      for (int p=0; p<P; p++) {
        displs[p] = int(tot);
        tot += cnts[p];
      }
      std::vector<int> all(tot);
      for (std::size_t k=0; k<e.size(); k++) {
        all[displs[pr] + 2*k] = e[k].first;
        all[displs[pr] + 2*k+1] = e[k].second;
      }
      comm->all_gather_v(all.data(), cnts.data(), displs.data());
      e.resize(tot/2);
      for (std::size_t k=0; k<e.size(); k++)
        e[k] = {all[2*k], all[2*k+1]};
    }
#else
    if (!compute) return d;
#endif
    f.assemble_front_graph(e, g);
#if defined(STRUMPACK_USE_MPI)
    // The cliques now decide which components get joined, so they have to
    // be the same on every rank of the front: a rank holds a child object
    // only where it took part in that child, and a rank that saw one child
    // would join differently from a rank that saw both.  Gather them the
    // way the edges were gathered, flattened as a length and its members,
    // then sort and unique, which makes the set identical whatever each
    // rank could see.  Small beside the edges -- it is the children's
    // update sets, which the edge list already spans.
    if (comm && comm->size() > 1) {
      std::vector<int> flat;
      for (const auto& cq : g.cliques) {
        flat.push_back(int(cq.size()));
        flat.insert(flat.end(), cq.begin(), cq.end());
      }
      const int P = comm->size(), pr = comm->rank();
      std::vector<int> cnts(P, 0), displs(P, 0);
      cnts[pr] = int(flat.size());
      comm->all_gather(cnts.data(), 1);
      std::size_t tot = 0;
      for (int p=0; p<P; p++) {
        displs[p] = int(tot);
        tot += cnts[p];
      }
      std::vector<int> all(tot);
      std::copy(flat.begin(), flat.end(), all.begin() + displs[pr]);
      comm->all_gather_v(all.data(), cnts.data(), displs.data());
      std::vector<std::vector<int>> cq;
      for (std::size_t k=0; k<all.size(); ) {
        const int len = all[k++];
        if (len <= 0 || k + std::size_t(len) > all.size()) break;
        cq.emplace_back(all.begin()+k, all.begin()+k+len);
        k += std::size_t(len);
      }
      std::sort(cq.begin(), cq.end());
      cq.erase(std::unique(cq.begin(), cq.end()), cq.end());
      g.cliques.swap(cq);
    }
#endif
    JoinInfo ji;
    const int cb_joins =
      connect_components(g, &ji, opts.print_compressed_front_stats());
    SynthCoordOptions so;
    so.dim = d;
    so.alpha = double(opts.synthetic_coordinate_alpha());
    SynthCoordStats st;
    std::vector<double> p;
#if defined(STRUMPACK_USE_MPI)
    synthetic_coordinates(g, so, p, st, comm);
#else
    synthetic_coordinates(g, so, p, st);
#endif
    // Bridge modes.  When a front came apart into pieces of comparable,
    // large volume and the join put one edge between them, lambda2 is
    // cut/volume and so near zero, its eigenvector is a piecewise-constant
    // indicator of the pieces rather than geometry, and 1/sqrt(lambda) then
    // makes that indicator the longest axis of the cloud: each piece
    // collapses to a segment and the H2 tree cannot subdivide it.  The
    // largest consecutive ratio never passes 7 over the 1017 fronts of
    // Poisson 200^3, MFEM ex1 and ex3, and runs 288-348 on the ex2 fronts
    // that never finish, so 20 sits clear of both.  A one-node piece has
    // volume 1 and an O(1) mode, which is why many components are harmless
    // and only few bridge edges between big ones are not.
    auto worst_gap = [](const std::vector<double>& l) {
      double w = 1.;
      for (std::size_t k=0; k+1<l.size(); k++)
        if (l[k] > 0.) w = std::max(w, l[k+1] / l[k]);
      return w;
    };
    int widened = 0;
    if (ji.comps > 1 && st.lambda.size() >= 2 && st.lambda[0] > 0. &&
        worst_gap(st.lambda) >= 20.) {
      // lambda2 grows about linearly in the cut, so ask each bridge for as
      // many more pairs as the deficit; what the cliques hold caps it
      int k_each = int(std::min(4096., std::max(2.,
        std::ceil(worst_gap(st.lambda)))));
#if defined(STRUMPACK_USE_MPI)
      // they agree by construction -- the eigensolve is collective -- but a
      // rank that widened differently would build a different graph, and
      // that shows up as a hang rather than a wrong answer
      if (comm && comm->size() > 1) comm->broadcast(&k_each, 1);
#endif
      widened = widen_join(g, ji.label, k_each);
      if (widened > 0) {
        SynthCoordStats st2;
        std::vector<double> p2;
#if defined(STRUMPACK_USE_MPI)
        synthetic_coordinates(g, so, p2, st2, comm);
#else
        synthetic_coordinates(g, so, p2, st2);
#endif
        if (worst_gap(st2.lambda) < worst_gap(st.lambda)) {
          p.swap(p2);
          st = st2;
        } else widened = -widened;   // kept the first one
      }
    }
    // A component of at most d+1 points carries no geometry of its own:
    // the eigensolve has nothing to place it by, so it is placed by the one
    // join edge that attaches it, and that puts it outside everything.
    // Measured on the N=4899 level-5 front of ex2, whose graph comes apart
    // into one body of 4697 and 196 single points: those land at 7x the
    // body's own radius, in 19 distinct positions, and stretch one axis of
    // the bounding box from 0.0695 to 1.0915 -- 15.7x -- so the body gets
    // 6.4% of that axis and the equal-cube tree cannot subdivide it.  In
    // the mesh the same points are ordinary interior dofs, 0.031 from their
    // nearest neighbour against a body radius of 0.779.
    //
    // So place them the way step 3 of synthetic_coordinates already places
    // the strays it meets on the packing path: along the diagonal of what
    // the rest of the cloud occupies.  That path is unreachable once the
    // graph has been joined, which is why this is here and not there.
    if (ji.comps > 1 && int(ji.label.size()) == int(n)) {
      // Which pieces are mis-placed, rather than which are small.  A piece
      // joined by one edge has no say in where it goes, and the eigensolve
      // puts it outside everything: on the N=4899 level-5 front of ex2 the
      // 196 single points land at 7x the body's radius and a piece of 6
      // lands at 7.8x, together stretching one axis of the bounding box
      // 15.7x, so the body gets 6.4% of that axis and the equal-cube tree
      // cannot subdivide it.  In the mesh they are ordinary interior dofs.
      //
      // Sizing the test by d+1 -- "too small to embed at all" -- misses the
      // piece of 6 and leaves the box inflated, and it relocates pieces on
      // fronts where the placement was fine (129,038 points on ex1, to no
      // effect).  So test the placement: a piece whose centroid sits beyond
      // twice the body's own radius is outside the cloud it belongs to.
      // Anything big enough to carry its own geometry is left alone; a
      // bridge that wide is widen_join's business, not this one.
      std::vector<int> csize(ji.comps, 0);
      for (int v : ji.label) csize[v]++;
      const int big =
        int(std::max_element(csize.begin(), csize.end()) - csize.begin());
      const int max_absorb = std::max(d + 1, int(n) / 100);
      std::vector<double> ctr(std::size_t(d)*ji.comps, 0.);
      for (std::size_t i=0; i<n; i++)
        for (int k=0; k<d; k++)
          ctr[std::size_t(d)*ji.label[i] + k] += p[std::size_t(d)*i + k];
      for (int c=0; c<ji.comps; c++)
        if (csize[c])
          for (int k=0; k<d; k++) ctr[std::size_t(d)*c + k] /= csize[c];
      double rad = 0.;
      for (std::size_t i=0; i<n; i++)
        if (ji.label[i] == big) {
          double r = 0.;
          for (int k=0; k<d; k++) {
            const double e = p[std::size_t(d)*i + k] - ctr[std::size_t(d)*big + k];
            r += e * e;
          }
          rad = std::max(rad, std::sqrt(r));
        }
      std::vector<char> drop(ji.comps, 0);
      if (rad > 0.)
        for (int c=0; c<ji.comps; c++) {
          if (c == big || !csize[c] || csize[c] > max_absorb) continue;
          double dd = 0.;
          for (int k=0; k<d; k++) {
            const double e = ctr[std::size_t(d)*c + k] - ctr[std::size_t(d)*big + k];
            dd += e * e;
          }
          if (std::sqrt(dd) > 2. * rad) drop[c] = 1;
        }
      std::vector<int> absorb;
      for (std::size_t i=0; i<n; i++)
        if (drop[ji.label[i]]) absorb.push_back(int(i));
      if (!absorb.empty() && int(absorb.size()) < int(n)) {
        // along the diagonal of what the rest of the cloud occupies, which
        // is what step 3 of synthetic_coordinates does with its own strays
        std::vector<char> is_abs(n, 0);
        for (int i : absorb) is_abs[i] = 1;
        std::vector<double> lo(d, std::numeric_limits<double>::max()),
          hi(d, std::numeric_limits<double>::lowest());
        for (std::size_t i=0; i<n; i++)
          if (!is_abs[i])
            for (int k=0; k<d; k++) {
              const double v = p[std::size_t(d)*i + k];
              lo[k] = std::min(lo[k], v);
              hi[k] = std::max(hi[k], v);
            }
        int j = 0;
        for (int i : absorb) {
          const double tt = (double(j++) + 0.5) / double(absorb.size());
          for (int k=0; k<d; k++)
            p[std::size_t(d)*i + k] = lo[k] + (hi[k] - lo[k]) * tt;
        }
        st.absorbed += int(absorb.size());
      }
    }
    const bool stats = opts.print_compressed_front_stats();
    // the diagnostic is a breadth-first search and serial, so it stays on
    // the one rank that prints it
    EmbedProfile prof;
    if (compute && stats)
      st.spearman = embedding_spearman(g, p.data(), d, 4, 4000, &prof);
    points.resize(p.size());
    for (std::size_t i=0; i<p.size(); i++)
      points[i] = typename RealType<scalar_t>::value_type(p[i]);
    if (compute && (stats || !st.converged || st.cb_spans > 1)) {
      std::ostringstream os;
      os << "#   - synthetic coords: N= " << n << " level= " << etree_level
         << " comps= " << st.comps << " (biggest " << st.big_comp << ")"
         << " matvecs= " << st.matvecs << " ranks= " << st.ranks
         << " edges= " << g.ind.size()/2 << " sep-upd= " << g.cross
         << " cb-joins= " << cb_joins
         << (widened ? (widened > 0 ? " widened= " : " widen-rejected= ") : "")
         << (widened ? std::to_string(std::abs(widened)) : std::string())
         << " absorbed= " << st.absorbed
         << " time= " << st.time << " sec";
      if (!st.lambda.empty()) {
        os << "\n#        lambda=";
        for (auto l : st.lambda) os << " " << l;
      }
      if (st.spearman <= 1.) os << " , spearman= " << st.spearman;
      if (ji.comps > 1) {
        // what a wider bridge could be drawn from: a pair of pieces joined
        // by one edge leaves a near-zero eigenvalue whose eigenvector is
        // their indicator, and 1/sqrt(lambda) makes it the cloud's longest
        // axis.  matching-available is how many distinct node pairs the
        // cliques hold for each pair of pieces the join bridges.
        os << "\n#        join: comps= " << ji.comps
           << " biggest= " << ji.biggest
           << " sizes[1|2-4|5-64|>64]= " << ji.hist[0] << '|' << ji.hist[1]
           << '|' << ji.hist[2] << '|' << ji.hist[3];
        if (ji.detailed) {
          os << " sizes=";
          for (auto v : ji.comp_size) os << ' ' << v;
          os << " spanning-cliques= " << ji.spanning_cliques
             << " largest= " << ji.max_clique << " matching-available=";
          for (const auto& b : ji.avail)
            os << ' ' << b[0] << '-' << b[1] << ':' << b[2];
        }
      }
      if (!prof.hops.empty()) {
        // the scale reading: 1 is faithful, well under 1 means the far
        // pairs are relatively too close and admissibility is being
        // refused where the mesh grants it
        os << "\n#        dist-profile slope= " << prof.slope
           << " far= " << prof.far_slope << " r2= " << prof.r2 << " hops=";
        for (std::size_t b=0; b<prof.hops.size(); b++)
          os << " " << prof.hops[b] << ":" << prof.mean[b]
             << "+-" << prof.sd[b] << "(" << prof.count[b] << ")";
      }
      if (st.cb_spans > 1)
        os << "\n#        WARNING a child's contribution block reaches "
           << "across " << st.cb_spans << " of the " << st.comps
           << " components, which the packing has called mutually "
           << "admissible";
      if (st.degenerate)
        os << "\n#        WARNING a degenerate eigenvalue cluster straddles"
           << " the cut: the retained coordinates are an arbitrary slice"
           << " of it";
      if (!st.converged)
        os << "\n#        WARNING the eigensolver stopped at residual "
           << st.resid << ", above the tolerance " << so.tol;
      os << std::endl;
      std::cout << os.str();
    }
    if (comp_label) *comp_label = ji.label;
    return d;
  }

} // end namespace strumpack

#endif //FRONTAL_MATRIX_HODLR_HPP
