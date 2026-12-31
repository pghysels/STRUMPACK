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
#ifndef FRONTAL_MATRIX_HODLR_MPI_HPP
#define FRONTAL_MATRIX_HODLR_MPI_HPP

#include "FrontMPI.hpp"
#include "FrontHODLR.hpp"
#include "BPACK/BPACKMatrix.hpp"
#include "BPACK/ButterflyMatrix.hpp"

// #define STRUMPACK_PERMUTE_CB

namespace strumpack {

  template<typename scalar_t,typename integer_t>
  class FrontHODLRMPI : public FrontMPI<scalar_t,integer_t> {
    using SpMat_t = CompressedSparseMatrix<scalar_t,integer_t>;
    using F_t = Front<scalar_t,integer_t>;
    using FMPI_t = FrontMPI<scalar_t,integer_t>;
    using FBLRMPI_t = FrontBLRMPI<scalar_t,integer_t>;
    using DenseM_t = DenseMatrix<scalar_t>;
    using DistM_t = DistributedMatrix<scalar_t>;
    using DistMW_t = DistributedMatrixWrapper<scalar_t>;
    using BLRMPI_t = BLR::BLRMatrixMPI<scalar_t>;
    using Opts_t = SPOptions<scalar_t>;
    using VecVec_t = std::vector<std::vector<std::size_t>>;

  public:
    FrontHODLRMPI(integer_t sep, integer_t sep_begin,
                  integer_t sep_end, std::vector<integer_t>& upd,
                  const MPIComm& comm, int _total_procs);

    ~FrontHODLRMPI();

    FrontHODLRMPI(const FrontHODLRMPI&) = delete;

    FrontHODLRMPI& operator=(FrontHODLRMPI const&) = delete;

    void release_work_memory() override;

    void sample_CB(Trans op, const DistM_t& R, DistM_t& S,
                   F_t* pa) const override;
    void sample_children_CB(Trans op, const DistM_t& R, DistM_t& S);

    void skinny_extend_add(DistM_t& cSl, DistM_t& cSr, DistM_t& S);

    void extend_add_copy_to_buffers(std::vector<std::vector<scalar_t>>& sbuf,
                                    const FMPI_t* pa) const override;

    void
    extadd_blr_copy_to_buffers(std::vector<std::vector<scalar_t>>& sbuf,
                               const FBLRMPI_t* pa) const override;
    void
    extadd_blr_copy_to_buffers_col(std::vector<std::vector<scalar_t>>& sbuf,
                                   const FBLRMPI_t* pa, integer_t begin_col,
                                   integer_t end_col,
                                   const SPOptions<scalar_t>& opts)
      const override;
    void
    extadd_blr_copy_from_buffers(BLRMPI_t& F11, BLRMPI_t& F12,
                                 BLRMPI_t& F21, BLRMPI_t& F22,
                                 scalar_t** pbuf, const FBLRMPI_t* pa)
      const override;
    void
    extadd_blr_copy_from_buffers_col(BLRMPI_t& F11, BLRMPI_t& F12,
                                     BLRMPI_t& F21, BLRMPI_t& F22,
                                     scalar_t** pbuf, const FBLRMPI_t* pa,
                                     integer_t begin_col, integer_t end_col)
      const override;

    ReturnCode multifrontal_factorization(const SpMat_t& A, const Opts_t& opts,
                                          int etree_level=0, int task_depth=0)
      override;

    void forward_multifrontal_solve(DenseM_t& bloc, DistM_t* bdist,
                                    DistM_t& bupd, DenseM_t& seqbupd,
                                    int etree_level=0) const override;
    void backward_multifrontal_solve(DenseM_t& yloc, DistM_t* ydist,
                                     DistM_t& yupd, DenseM_t& seqyupd,
                                     int etree_level=0) const override;

    long long node_factor_nonzeros() const override;
    integer_t front_rank(int task_depth=0) const override;
    std::string type() const override { return "FrontHODLRMPI"; }
    bool compressed_CB() const override { return true; }

    // F11's points and F22's (FrontH2OnlyMPI: the whole front's), under
    // H2; every rank of the front builds with all of them
    void coordinate_indices(const Opts_t& opts,
                            std::vector<integer_t>& idx) const override {
      if (opts.compression() == CompressionType::H2)
        this->append_front_indices(idx);
      FMPI_t::coordinate_indices(opts, idx);
    }

    void extract_CB_sub_matrix_2d(const VecVec_t& I, const VecVec_t& J,
                                  std::vector<DistM_t>& B) const override;

    // F22 an H2 (--sp_compression h2 with element extraction; set by the
    // factory, so on every rank storing this front, where a parent asks
    // CB_parts): the parts of a parent's blocks are then served whole onto
    // one rank each (extract_CB_parts) instead of over this front's grid
    void set_H2_F22(bool h2) { H2_F22_ = h2; }
    bool CB_parts() const override { return H2_F22_ && dim_upd() > 0; }
    void extract_CB_parts(const VecVec_t& I, const VecVec_t& J,
                          const std::vector<int>& lands,
                          std::vector<DenseM_t>& B) const override;

    // This front's part of a parent's sketch W[k] A(I[k], J[k]) (or with
    // transposed W[k] A(J[k], I[k])^T), whole on one of its ranks.
    using CBSketch = strumpack::CBSketch<scalar_t>;
    // As a child of a front whose H2 asks for sketches, the sketches of
    // its contribution block computed where it is (sketches holds this
    // rank's), never forming the blocks.  Collective over this front's
    // ranks.  False: not served so (the parent sketches the tiles of
    // get_submatrix_2d).
    virtual bool CB_sketches(const VecVec_t& I, const VecVec_t& J,
                             const std::vector<bpack::SketchOmega>& W,
                             bool transposed,
                             std::vector<CBSketch>& sketches) const {
      return false;
    }

    void partition(const Opts_t& opts, const SpMat_t& A, SepEntries<integer_t> sorder,
                   bool is_root=true, int task_depth=0) override;

  protected:
    bpack::BPACKMatrix<scalar_t> F11_;
    bpack::ButterflyMatrix<scalar_t> F12_, F21_;
    std::unique_ptr<bpack::BPACKMatrix<scalar_t>> F22_;
    bool F22_gpu_ = false;  // F22 built by the GPU HODLR
    bool H2_F22_ = false;   // F22 an H2 (set_H2_F22)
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

    structured::ClusterTree sep_tree_;
#if defined(STRUMPACK_PERMUTE_CB)
    std::vector<integer_t> CB_perm_, CB_iperm_;
#endif

    void construct_hierarchy(const SpMat_t& A, const Opts_t& opts);
    void compress_sampling(const SpMat_t& A, const Opts_t& opts);
    void compress_extraction(const SpMat_t& A, const Opts_t& opts);
    void compress_flops_F11();
    void compress_flops_F12_F21();
    void compress_flops_F22();
    void compress_flops_Schur(long long int invf11_mult_flops);

    // Every path that hands this front's contribution block to the parent
    // goes through these three -- the extend-adds and get_dense_CB, the CB
    // samples, the CB extractions -- so a front that stores the block
    // differently (FrontH2OnlyMPI holds it inside one partially factored
    // H2) overrides them instead of every caller.
    virtual void CB_mult(Trans op, const DistM_t& R, DistM_t& S) const;
    virtual void CB_extract(const VecVec_t& I, const VecVec_t& J,
                            std::vector<DistM_t>& B) const;

    virtual DistM_t get_dense_CB() const;

    // The sketched blocks of an H2 over this front's entries (BPACKMatrix's
    // delem_sketch_t; I and J global indices): Y[k] = W[k] A(I[k], J[k]),
    // or with transposed W[k] A(J[k], I[k])^T, on rank owner[k].  The
    // blocks' pieces are those extract_2d gathers, each sketched where it
    // lies; only the sketched columns travel, to the owner, which adds
    // them up.
    void extract_sketch_2d(const SpMat_t& A, const VecVec_t& I,
                           const VecVec_t& J,
                           const std::vector<bpack::SketchOmega>& W,
                           std::vector<DistMW_t>& Y,
                           const std::vector<int>& owner,
                           bool transposed) const;
    // (the sketches' part of extract2d_profile, summed and maxed over
    // comm, for the root's stats; empty except on comm's root)
    static std::string sketch_profile(const MPIComm& comm);

    using F_t::lchild_;
    using F_t::rchild_;
    using F_t::sep_begin_;
    using F_t::sep_end_;
    using F_t::dim_sep;
    using F_t::dim_upd;
    using F_t::dim_blk;
    using FMPI_t::visit;
    using FMPI_t::grid;
    using FMPI_t::Comm;
    template<typename _scalar_t,typename _integer_t> friend class ExtendAdd;
  };

} // end namespace strumpack

#endif // FRONTAL_MATRIX_HODLR_MPI_HPP
