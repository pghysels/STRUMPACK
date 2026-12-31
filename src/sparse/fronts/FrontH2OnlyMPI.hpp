/*
 * STRUMPACK -- STRUctured Matrices PACKage.
 * See the license in the other files of this directory.
 */
/*! \file FrontH2OnlyMPI.hpp
 * \brief One distributed H2 over the whole front, with no butterfly blocks.
 */
#ifndef FRONTAL_MATRIX_H2_ONLY_MPI_HPP
#define FRONTAL_MATRIX_H2_ONLY_MPI_HPP

#include "FrontHODLRMPI.hpp"

namespace strumpack {

  /**
   * \class FrontH2OnlyMPI
   *
   * \brief A distributed front held as a single H2, factored partially.
   *
   * The distributed counterpart of FrontH2Only, selected the same way
   * (--sp_compression h2 --h2_only 1).  One H2 spans the front's ranks over
   * the separator points followed by the update ones, and ButterflyPACK's
   * H2_partial eliminates only the separator degrees of freedom; the same
   * object then serves the Schur complement the parent needs, so no
   * butterfly blocks and no sampled Schur complement are ever built.
   *
   * It derives from FrontHODLRMPI and keeps everything that moves data
   * between this front and its parent: those paths reach the contribution
   * block through CB_mult, CB_extract and get_dense_CB, which are
   * overridden here to come out of the partial factorization.
   *
   * \tparam scalar_t  the front's scalar type
   * \tparam integer_t the sparse matrix's integer type
   */
  template<typename scalar_t,typename integer_t>
  class FrontH2OnlyMPI : public FrontHODLRMPI<scalar_t,integer_t> {
    using F_t = Front<scalar_t,integer_t>;
    using FHOD_t = FrontHODLRMPI<scalar_t,integer_t>;
    using SpMat_t = CompressedSparseMatrix<scalar_t,integer_t>;
    using DenseM_t = DenseMatrix<scalar_t>;
    using DistM_t = DistributedMatrix<scalar_t>;
    using DistMW_t = DistributedMatrixWrapper<scalar_t>;
    using Opts_t = SPOptions<scalar_t>;
    using VecVec_t = std::vector<std::vector<std::size_t>>;

  public:
    FrontH2OnlyMPI(integer_t sep, integer_t sep_begin, integer_t sep_end,
                   std::vector<integer_t>& upd, const MPIComm& comm,
                   int total_procs);

    ~FrontH2OnlyMPI();

    FrontH2OnlyMPI(const FrontH2OnlyMPI&) = delete;
    FrontH2OnlyMPI& operator=(FrontH2OnlyMPI const&) = delete;

    std::string type() const override { return "FrontH2OnlyMPI"; }

    ReturnCode multifrontal_factorization(const SpMat_t& A, const Opts_t& opts,
                                          int etree_level=0, int task_depth=0)
      override;

    void forward_multifrontal_solve(DenseM_t& bloc, DistM_t* bdist,
                                    DistM_t& bupd, DenseM_t& seqbupd,
                                    int etree_level=0) const override;
    void backward_multifrontal_solve(DenseM_t& yloc, DistM_t* ydist,
                                     DistM_t& yupd, DenseM_t& seqyupd,
                                     int etree_level=0) const override;

    void release_work_memory() override;

    long long node_factor_nonzeros() const override;
    integer_t front_rank(int task_depth=0) const override;

    using CBSketch = typename FHOD_t::CBSketch;
    bool CB_sketches(const VecVec_t& I, const VecVec_t& J,
                     const std::vector<bpack::SketchOmega>& W,
                     bool transposed,
                     std::vector<CBSketch>& sketches) const override;

    bool CB_parts() const override { return dim_upd() > 0; }
    void extract_CB_parts(const VecVec_t& I, const VecVec_t& J,
                          const std::vector<int>& lands,
                          std::vector<DenseM_t>& B) const override;

  protected:
    // the contribution block, served out of the partial factorization
    void CB_mult(Trans op, const DistM_t& R, DistM_t& S) const override;
    void CB_extract(const VecVec_t& I, const VecVec_t& J,
                    std::vector<DistM_t>& B) const override;
    DistM_t get_dense_CB() const override;

    // The front's own index p, separator points first, as the sparse
    // matrix indexes it.
    std::size_t front_to_global(std::size_t p) const {
      return p < std::size_t(this->dim_sep())
        ? std::size_t(this->sep_begin_) + p
        : std::size_t(this->upd_[p - this->dim_sep()]);
    }

    // the whole front; partial once dim_upd() > 0
    std::unique_ptr<bpack::BPACKMatrix<scalar_t>> H_;

    using F_t::lchild_;
    using F_t::rchild_;
    using F_t::dim_sep;
    using F_t::dim_upd;
    using F_t::dim_blk;
    using FHOD_t::visit;
    using FHOD_t::grid;
    using FHOD_t::Comm;
  };

} // end namespace strumpack

#endif // FRONTAL_MATRIX_H2_ONLY_MPI_HPP
