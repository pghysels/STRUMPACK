/*
 * STRUMPACK -- STRUctured Matrices PACKage.
 * See the license in the other files of this directory.
 */
/*! \file FrontH2Only.hpp
 * \brief One H2 over the whole front, with no butterfly blocks.
 */
#ifndef FRONTAL_MATRIX_H2_ONLY_HPP
#define FRONTAL_MATRIX_H2_ONLY_HPP

#include "FrontHODLR.hpp"

namespace strumpack {

  /**
   * \class FrontH2Only
   *
   * \brief A front held as a single H2, factored partially.
   *
   * Selected by --sp_compression h2 --h2_only 1; both schemes live under
   * that one compression type.  Where FrontHODLR holds four blocks -- an H2
   * F11, butterfly F12 and F21, and a compression-only F22 -- this front
   * holds one H2 over the separator points followed by the update ones and
   * factors it with ButterflyPACK's H2_partial, eliminating only the
   * separator degrees of freedom.  The same object then serves the Schur
   * complement the parent needs, so no butterfly blocks and no sampled
   * Schur complement are ever built; hence the name.
   *
   * It derives from FrontHODLR and keeps everything that moves data between
   * this front and its parent: those paths all read the contribution block
   * through get_dense_CB(), which is overridden here to come out of the
   * partial factorization.
   *
   * \tparam scalar_t  the front's scalar type
   * \tparam integer_t the sparse matrix's integer type
   */
  template<typename scalar_t,typename integer_t>
  class FrontH2Only : public FrontHODLR<scalar_t,integer_t> {
    using F_t = Front<scalar_t,integer_t>;
    using DenseM_t = DenseMatrix<scalar_t>;
    using DenseMW_t = DenseMatrixWrapper<scalar_t>;
    using SpMat_t = CompressedSparseMatrix<scalar_t,integer_t>;
    using Opts_t = SPOptions<scalar_t>;

  public:
    FrontH2Only(integer_t sep, integer_t sep_begin, integer_t sep_end,
                std::vector<integer_t>& upd);

    ~FrontH2Only();

    std::string type() const override { return "FrontH2Only"; }

    ReturnCode multifrontal_factorization(const SpMat_t& A, const Opts_t& opts,
                                          int etree_level=0,
                                          int task_depth=0) override;

    void forward_multifrontal_solve(DenseM_t& b, DenseM_t* work,
                                    int etree_level=0,
                                    int task_depth=0) const override;

    void backward_multifrontal_solve(DenseM_t& y, DenseM_t* work,
                                     int etree_level=0,
                                     int task_depth=0) const override;

    void release_work_memory() override;
    void release_work_memory(VectorPool<scalar_t>& workspace) override;

    integer_t front_rank(int task_depth=0) const override;
    void print_rank_statistics(std::ostream& out) const override;

    // As a child of a distributed front whose H2 asks for sketches, the
    // sketches of its contribution block (FrontHODLRMPI::CB_sketches), on
    // this front's rank
    bool CB_sketches(const std::vector<std::vector<std::size_t>>& I,
                     const std::vector<std::vector<std::size_t>>& J,
                     const std::vector<bpack::SketchOmega>& W, bool transposed,
                     std::vector<CBSketch<scalar_t>>& sketches) const;
    // The same added into its parent's sketches on the device, request
    // k's into Y[k] (FrontH2Only's parent on the GPU, one rank); false when
    // the H2 declined (nothing written)
    bool CB_sketches_device(const std::vector<std::vector<std::size_t>>& I,
                            const std::vector<std::vector<std::size_t>>& J,
                            const std::vector<bpack::SketchOmega>& W,
                            bool transposed,
                            const std::vector<bpack::SketchTarget>& Y,
                            void* stream) const;
    // Its contribution block's entries likewise: CB(I[k], J[k]) (the
    // parent's indices) added into the parent's device blocks B[k]; false
    // when the H2 declined (nothing written)
    bool CB_extract_device(const std::vector<std::vector<std::size_t>>& I,
                           const std::vector<std::vector<std::size_t>>& J,
                           const std::vector<CBBlockTarget>& B,
                           void* stream) const;

  protected:
    // the contribution block, served out of the partial factorization
    void CB_mult(Trans op, const DenseM_t& R, DenseM_t& S) const override;
    void CB_extract(const std::vector<std::vector<std::size_t>>& I,
                    const std::vector<std::vector<std::size_t>>& J,
                    std::vector<DenseM_t>& B) const override;
    void CB_extract(const std::vector<std::size_t>& I,
                    const std::vector<std::size_t>& J,
                    DenseM_t& B) const override;
    long long CB_mult_flops() const override;

    DenseM_t get_dense_CB() const override;
    long long node_factor_nonzeros() const override;

    // The ID's sketches of its kernel rows (FrontHODLRMPI's
    // extract_sketch_2d on one rank): Y[k] = W[k] A(I[k], J[k]), or with
    // transposed W[k] A(J[k], I[k])^T, from the H2 children's own
    // sketches, the other children's contribution blocks and the sparse
    // matrix's nonzeros.  With ydev they are added into ydev[k] on the
    // device instead (Y unused), the host's part through the stream; false
    // (nothing written) when a child's contribution block is on the host
    // only.
    // The H2's blocks' entries added into its device outputs B[k]
    // (element_extraction's: the sparse matrix's and the children's);
    // false (nothing written) when a child's contribution block is on the
    // host only
    bool element_extraction_device(const SpMat_t& A,
                                   const std::vector<std::vector<std::size_t>>& I,
                                   const std::vector<std::vector<std::size_t>>& J,
                                   const std::vector<bpack::SketchTarget>& B,
                                   void* stream) const;

    bool extract_sketch(const SpMat_t& A,
                        const std::vector<std::vector<std::size_t>>& I,
                        const std::vector<std::vector<std::size_t>>& J,
                        const std::vector<bpack::SketchOmega>& W,
                        std::vector<DenseMW_t>& Y, bool transposed,
                        int task_depth,
                        const std::vector<bpack::SketchTarget>* ydev = nullptr,
                        void* stream = nullptr) const;

    // The front's own index p, separator points first, as the sparse
    // matrix indexes it.
    std::size_t front_to_global(std::size_t p) const {
      return p < std::size_t(this->dim_sep())
        ? std::size_t(this->sep_begin_) + p
        : std::size_t(this->upd_[p - this->dim_sep()]);
    }

    // the whole front; partial once dim_upd() > 0
    std::unique_ptr<bpack::BPACKMatrix<scalar_t>> H_;

    // A cb_whole joiner (dim_sep==0) compressed on the HOST rather than the
    // GPU: it eliminates nothing and is never used in the solve, so it only
    // has to serve its contribution block to its parent, and the host path
    // does that.  When set, the device-CB fast paths decline so the GPU
    // parent falls back to the host extraction/sketch path.
    bool cb_host_ = false;

    using F_t::lchild_;
    using F_t::rchild_;
    using FrontHODLR<scalar_t,integer_t>::commself_;
  };

} // end namespace strumpack

#endif // FRONTAL_MATRIX_H2_ONLY_HPP
