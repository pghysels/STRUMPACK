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
#ifndef FRONTAL_MATRIX_LOSSY_HPP
#define FRONTAL_MATRIX_LOSSY_HPP

#include "FrontDense.hpp"
#include "dense/BitcompPanel.hpp"
#include "structured/StructuredMatrix.hpp"

namespace strumpack {

  /**
   * Under --sp_compression h2 (hodlr) with --h2_compress_factors
   * (--hodlr_compress_factors) 1 or 2, in a build with Bitcomp: the bound
   * to which Bitcomp keeps F12 and F21 of a dense front at etree_level,
   * relative to the largest entry of the block. It is 0.2 of the front's
   * H2 (HODLR) tolerance rel_tol / (etree_level + 1), as the H2 fronts'
   * own (X_NR's kXnrToleranceFraction in ButterflyPACK). 0 otherwise: no
   * compression of the dense fronts below compressed ones.
   *
   * FrontLossy, FrontDenseMPI and FrontGPU (which compresses on the
   * device) all follow this.
   */
  template<typename scalar_t> double
  bitcomp_tolerance(const SPOptions<scalar_t>& opts, int etree_level);

  /**
   * A dense matrix stored compressed by one of the codecs STRUMPACK was
   * configured with, see LossyCodec.
   */
  template<typename T> class LossyMatrix
    : public structured::StructuredMatrix<T> {
  public:
    LossyMatrix() {}
    LossyMatrix(const LossyMatrix<T>& ) = delete;
    LossyMatrix(LossyMatrix<T>&& M) noexcept { swap(M); }
    LossyMatrix& operator=(const LossyMatrix<T>&) = delete;
    LossyMatrix& operator=(LossyMatrix<T>&& M) noexcept {
      LossyMatrix<T> t(std::move(M));
      swap(t);
      return *this;
    }

    /**
     * Compress F. With Bitcomp, acc (or 2^-prec, when acc < 0) is
     * relative to the largest entry of F.
     */
    LossyMatrix(const DenseMatrix<T>& F, int prec, double acc,
                LossyCodec codec=default_lossy_codec());
    DenseMatrix<T> decompress() const {
      DenseMatrix<T> F(rows_, cols_);
      decompress(F);
      return F;
    }
    virtual ~LossyMatrix() {
      STRUMPACK_SUB_MEMORY(buffer_size()*sizeof(unsigned char));
    }
    void decompress(DenseMatrix<T>& F) const;
    /**
     * y -= this * x. Bitcomp decompresses a few columns at a time, the
     * other codecs the whole matrix.
     */
    void mult_sub(const DenseMatrix<T>& x, DenseMatrix<T>& y,
                  int task_depth=0) const;
    std::size_t compressed_size() const {
      return bitcomp_.active() ? bitcomp_.memory() : buffer_size();
    }
    std::size_t memory() const override { return compressed_size(); }
    std::size_t nonzeros() const override { return rows()*cols(); }
    std::size_t rank() const override { return std::min(rows(), cols()); }
    std::size_t rows() const override { return rows_; }
    std::size_t cols() const override { return cols_; }
  private:
    std::size_t rows_ = 0, cols_ = 0;
    int prec_ = 16;
    double acc_ = 1e-3;

    BitcompPanel<T> bitcomp_; // counts its own memory
#if defined(STRUMPACK_USE_SZ3)
    std::size_t out_size_ = 0;
    std::unique_ptr<char> buffer_;
    std::size_t buffer_size() const { return out_size_; }
#else // defined(STRUMPACK_USE_ZFP)
    std::vector<unsigned char> buffer_;
    std::size_t buffer_size() const { return buffer_.size(); }
#endif

    void swap(LossyMatrix<T>& M) noexcept {
      std::swap(rows_, M.rows_);
      std::swap(cols_, M.cols_);
      std::swap(prec_, M.prec_);
      std::swap(acc_, M.acc_);
      std::swap(bitcomp_, M.bitcomp_);
#if defined(STRUMPACK_USE_SZ3)
      std::swap(out_size_, M.out_size_);
#endif
      std::swap(buffer_, M.buffer_);
    }
  };

  template<typename T> class LossyMatrix<std::complex<T>>
    : public structured::StructuredMatrix<std::complex<T>> {
  public:
    LossyMatrix() {}
    LossyMatrix(const DenseMatrix<std::complex<T>>& F, int prec, double acc,
                LossyCodec codec=default_lossy_codec());
    DenseMatrix<std::complex<T>> decompress() const {
      DenseMatrix<std::complex<T>> F(rows(), cols());
      decompress(F);
      return F;
    }
    void decompress(DenseMatrix<std::complex<T>>& F) const;
    void mult_sub(const DenseMatrix<std::complex<T>>& x,
                  DenseMatrix<std::complex<T>>& y, int task_depth=0) const;
    std::size_t compressed_size() const {
      return bitcomp_.active() ? bitcomp_.memory() :
        Freal_.compressed_size() + Fimag_.compressed_size();
    }
    std::size_t memory() const override { return compressed_size(); }
    std::size_t nonzeros() const override { return rows()*cols(); }
    std::size_t rank() const override { return std::min(rows(), cols()); }
    std::size_t rows() const override {
      return bitcomp_.active() ? bitcomp_.rows() : Freal_.rows();
    }
    std::size_t cols() const override {
      return bitcomp_.active() ? bitcomp_.cols() : Freal_.cols();
    }
  private:
    LossyMatrix<T> Freal_, Fimag_;
    BitcompPanel<std::complex<T>> bitcomp_;
  };


  /**
   * A dense front, on the host, whose factors are stored compressed once
   * it is factored:
   *
   * - under --sp_compression lossy, lossless and zfp_blr_hodlr F11, F12
   *   and F21, by the codec of the options (LossyCodec),
   *
   * - below H2 and HODLR fronts F12 and F21, by Bitcomp, see
   *   bitcomp_tolerance; the LU of F11 stays as it is.
   *
   * The solve decompresses F11, and multiplies with F12 and F21 through
   * LossyMatrix::mult_sub.
   */
  template<typename scalar_t,typename integer_t> class FrontLossy
    : public FrontDense<scalar_t,integer_t> {
    using F_t = Front<scalar_t,integer_t>;
    using FD_t = FrontDense<scalar_t,integer_t>;
    using DenseM_t = DenseMatrix<scalar_t>;
    using DenseMW_t = DenseMatrixWrapper<scalar_t>;
    using SpMat_t = CompressedSparseMatrix<scalar_t,integer_t>;
    using real_t = typename RealType<scalar_t>::value_type;
    using Opts_t = SPOptions<scalar_t>;

  public:
    FrontLossy(integer_t sep, integer_t sep_begin, integer_t sep_end,
               std::vector<integer_t>& upd);

    ReturnCode factor(const SpMat_t& A, const SPOptions<scalar_t>& opts,
                      VectorPool<scalar_t>& workspace,
                      int etree_level=0, int task_depth=0) override;

    std::string type() const override { return "FrontLossy"; }

    void compress(const Opts_t& opts, int etree_level);

    long long node_factor_nonzeros() const override;

    void delete_factors() override;

  private:
    // F11c_ is empty when F11 is not compressed, and is in F11_
    LossyMatrix<scalar_t> F11c_, F12c_, F21c_;

    // F11, decompressed into tmp when it is compressed
    const DenseM_t& F11(DenseM_t& tmp) const;

    void fwd_solve_phase2(DenseM_t& b, DenseM_t& bupd,
                          int etree_level, int task_depth) const override;
    void bwd_solve_phase1(DenseM_t& y, DenseM_t& yupd,
                          int etree_level, int task_depth) const override;

    virtual ReturnCode node_inertia(integer_t& neg,
                                    integer_t& zero,
                                    integer_t& pos) const override;

    FrontLossy(const FrontLossy&) = delete;
    FrontLossy& operator=(FrontLossy const&) = delete;
  };

} // end namespace strumpack

#endif // FRONTAL_MATRIX_LOSSY_HPP
