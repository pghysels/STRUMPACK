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
#include <cmath>
#include <iostream>
#include <limits>
#include <mutex>

#include "FrontLossy.hpp"

#if defined(STRUMPACK_USE_ZFP)
#include "zfp.h"
#if ZFP_VERSION >= 0x1000
#include "zfp/array2.hpp"
#else
#include "zfparray2.h"
#endif
#endif

#if defined(STRUMPACK_USE_SZ3)
#include "SZ3/api/sz.hpp"
#endif

namespace strumpack {

#if defined(STRUMPACK_USE_ZFP)
  template<typename T> zfp_type get_zfp_type();
  template<> inline zfp_type get_zfp_type<float>() { return zfp_type_float; }
  template<> inline zfp_type get_zfp_type<double>() { return zfp_type_double; }
#endif

  template<typename scalar_t> double
  bitcomp_tolerance(const SPOptions<scalar_t>& opts, int etree_level) {
    // Bitcomp compresses the DENSE fronts, the ones sitting below the
    // compressed ones, so which hierarchical format compresses the large
    // fronts does not matter: both families offer it, as
    // --h2_compress_factors and --hodlr_compress_factors, and each reads
    // its own BPACKOptions -- so the tolerance below must follow that
    // family's rel_tol, not always the H2 one.
    const auto comp = opts.compression();
    const bool h2 = comp == CompressionType::H2;
    if (!h2 && comp != CompressionType::HODLR) return 0.;
    const auto& bopts = h2 ? opts.H2_options() : opts.HODLR_options();
    const int c = bopts.H2_compress_factors();
    if (c != 1 && c != 2) return 0.;
    if (!lossy_codec_available(LossyCodec::BITCOMP)) {
      static std::once_flag warned;
      std::call_once(warned, [&]() {
        int rank = 0;
#if defined(STRUMPACK_USE_MPI)
        int init = 0;
        MPI_Initialized(&init);
        if (init) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
        if (!rank)
          std::cerr << "# WARNING: --" << (h2 ? "h2" : "hodlr")
                    << "_compress_factors " << c
                    << ": STRUMPACK was built without Bitcomp, the dense"
                    << " fronts stay uncompressed" << std::endl;
      });
      return 0.;
    }
    return 0.2 * bopts.rel_tol() / (etree_level + 1);
  }

  // explicit template instantiations
  template double bitcomp_tolerance(const SPOptions<float>&, int);
  template double bitcomp_tolerance(const SPOptions<double>&, int);
  template double bitcomp_tolerance(const SPOptions<std::complex<float>>&, int);
  template double bitcomp_tolerance(const SPOptions<std::complex<double>>&, int);


  // the bound, relative to the largest entry, for Bitcomp; not below the
  // precision, since it quantizes to integers of the size of real_t
  template<typename real_t> static double
  bitcomp_accuracy(int prec, double acc) {
    return std::max(acc < 0 ? std::ldexp(1., -prec) : acc,
                    double(std::numeric_limits<real_t>::epsilon()));
  }

  template<typename T> LossyMatrix<T>::LossyMatrix
  (const DenseMatrix<T>& F, int prec, double acc, LossyCodec codec)
    : rows_(F.rows()), cols_(F.cols()), prec_(prec), acc_(acc) {
    if (!rows_ || !cols_) return;
    if (codec == LossyCodec::BITCOMP) {
      bitcomp_ = BitcompPanel<T>(F, bitcomp_accuracy<T>(prec, acc));
      return;
    }
#if defined(STRUMPACK_USE_SZ3)
    SZ3::Config conf(cols_, rows_);
    conf.relErrorBound = acc;
    conf.errorBoundMode = SZ3::EB_REL;
    buffer_.reset(SZ_compress<T>(conf, F.data(), out_size_));
    STRUMPACK_ADD_MEMORY(out_size_*sizeof(unsigned char));
#elif defined(STRUMPACK_USE_ZFP)
    zfp_field* f = zfp_field_2d
      (static_cast<void*>(const_cast<T*>(F.data())),
       get_zfp_type<T>(), rows_, cols_);
    zfp_stream* stream = zfp_stream_open(NULL);
#if defined(STRUMPACK_USE_OPENMP)
    zfp_stream_set_execution(stream, zfp_exec_omp);
#endif
    if (acc_ < 0) {
      if (prec_ <= 0) zfp_stream_set_reversible(stream);
      else zfp_stream_set_precision(stream, prec_);
    } else
      zfp_stream_set_accuracy(stream, acc_);
    auto bufsize = zfp_stream_maximum_size(stream, f);
    buffer_.resize(bufsize);
    bitstream* bstream = stream_open(buffer_.data(), bufsize);
    zfp_stream_set_bit_stream(stream, bstream);
    zfp_stream_rewind(stream);
    auto comp_size = zfp_compress(stream, f);
    buffer_.resize(comp_size);
    STRUMPACK_ADD_MEMORY(buffer_.size()*sizeof(unsigned char));
    zfp_stream_flush(stream);
    zfp_field_free(f);
    zfp_stream_close(stream);
    stream_close(bstream);
#else
    throw std::logic_error
      ("LossyMatrix: STRUMPACK was built without this codec");
#endif
  }

  template<typename T> void LossyMatrix<T>::decompress
  (DenseMatrix<T>& F) const {
    assert(F.rows() == rows_ && F.cols() == cols_);
    if (!rows_ || !cols_) return;
    if (bitcomp_.active()) {
      bitcomp_.decompress(F);
      return;
    }
#if defined(STRUMPACK_USE_SZ3)
    SZ3::Config conf;
    T* out = F.data();
    SZ_decompress<T>(conf, buffer_.get(), out_size_, out);
#elif defined(STRUMPACK_USE_ZFP)
    zfp_field* f = zfp_field_2d
      (static_cast<void*>(F.data()), get_zfp_type<T>(), rows_, cols_);
    zfp_stream* destream = zfp_stream_open(NULL);
// #if defined(STRUMPACK_USE_OPENMP)
//     zfp_stream_set_execution(destream, zfp_exec_omp);
// #endif
    if (acc_ < 0) {
      if (prec_ <= 0) zfp_stream_set_reversible(destream);
      else zfp_stream_set_precision(destream, prec_);
    } else
      zfp_stream_set_accuracy(destream, acc_);
    bitstream* bstream = stream_open
      (static_cast<void*>
       (const_cast<uchar*>(buffer_.data())), buffer_.size());
    zfp_stream_set_bit_stream(destream, bstream);
    zfp_stream_rewind(destream);
    zfp_decompress(destream, f);
    zfp_field_free(f);
    zfp_stream_close(destream);
    stream_close(bstream);
#endif
  }

  // y -= A x, A decompressed whole
  template<typename T> static void
  mult_sub_decompressed(const LossyMatrix<T>& A, const DenseMatrix<T>& x,
                        DenseMatrix<T>& y, int task_depth) {
    if (!A.rows() || !A.cols()) return;
    const auto D = A.decompress();
    if (x.cols() == 1)
      gemv(Trans::N, T(-1.), D, x, T(1.), y, task_depth);
    else
      gemm(Trans::N, Trans::N, T(-1.), D, x, T(1.), y, task_depth);
  }

  template<typename T> void LossyMatrix<T>::mult_sub
  (const DenseMatrix<T>& x, DenseMatrix<T>& y, int task_depth) const {
    if (bitcomp_.active()) bitcomp_.mult_sub(x, y);
    else mult_sub_decompressed(*this, x, y, task_depth);
  }

  template<typename T> void LossyMatrix<std::complex<T>>::mult_sub
  (const DenseMatrix<std::complex<T>>& x,
   DenseMatrix<std::complex<T>>& y, int task_depth) const {
    if (bitcomp_.active()) bitcomp_.mult_sub(x, y);
    else mult_sub_decompressed(*this, x, y, task_depth);
  }

  template<typename T> LossyMatrix<std::complex<T>>::LossyMatrix
  (const DenseMatrix<std::complex<T>>& F, int prec, double acc,
   LossyCodec codec) {
    if (codec == LossyCodec::BITCOMP) {
      // (its real and imaginary parts interleaved)
      if (F.rows() && F.cols())
        bitcomp_ = BitcompPanel<std::complex<T>>
          (F, bitcomp_accuracy<T>(prec, acc));
      return;
    }
    int rows = F.rows(), cols = F.cols();
    DenseMatrix<T> Freal(rows, cols), Fimag(rows, cols);
    for (int j=0; j<cols; j++)
      for (int i=0; i<rows; i++) {
        Freal(i, j) = F(i,j).real();
        Fimag(i, j) = F(i,j).imag();
      }
    Freal_ = LossyMatrix<T>(Freal, prec, acc, codec);
    Fimag_ = LossyMatrix<T>(Fimag, prec, acc, codec);
  }

  template<typename T> void LossyMatrix<std::complex<T>>::decompress
  (DenseMatrix<std::complex<T>>& F) const {
    if (bitcomp_.active()) {
      bitcomp_.decompress(F);
      return;
    }
    auto Freal = Freal_.decompress();
    auto Fimag = Fimag_.decompress();
    int rows = Freal_.rows(), cols = Freal_.cols();
    for (int j=0; j<cols; j++)
      for (int i=0; i<rows; i++)
        F(i, j) = std::complex<T>(Freal(i,j), Fimag(i,j));
    return;
  }

  // explicit template instantiations
  template class LossyMatrix<float>;
  template class LossyMatrix<double>;
  template class LossyMatrix<std::complex<float>>;
  template class LossyMatrix<std::complex<double>>;


  template<typename scalar_t,typename integer_t>
  FrontLossy<scalar_t,integer_t>::FrontLossy
  (integer_t sep, integer_t sep_begin, integer_t sep_end,
   std::vector<integer_t>& upd)
    : FD_t(sep, sep_begin, sep_end, upd) {}

  template<typename scalar_t,typename integer_t> long long
  FrontLossy<scalar_t,integer_t>::node_factor_nonzeros() const {
    // what is not compressed, and the compressed bytes, as entries
    const long long s = sizeof(scalar_t);
    return this->F11_.nonzeros() +
      (F11c_.compressed_size() + F12c_.compressed_size() +
       F21c_.compressed_size() + s - 1) / s;
  }

  template<typename scalar_t,typename integer_t> void
  FrontLossy<scalar_t,integer_t>::compress
  (const Opts_t& opts, int etree_level) {
    const double btol = bitcomp_tolerance(opts, etree_level);
    if (btol > 0) {
      F12c_ = LossyMatrix<scalar_t>
        (this->F12_, 0, btol, LossyCodec::BITCOMP);
      F21c_ = LossyMatrix<scalar_t>
        (this->F21_, 0, btol, LossyCodec::BITCOMP);
    } else {
      auto prec = opts.lossy_precision();
      auto acc = opts.lossy_accuracy();
      auto codec = opts.lossy_codec();
      F11c_ = LossyMatrix<scalar_t>(this->F11_, prec, acc, codec);
      F12c_ = LossyMatrix<scalar_t>(this->F12_, prec, acc, codec);
      F21c_ = LossyMatrix<scalar_t>(this->F21_, prec, acc, codec);
      this->F11_.clear();
    }
    this->F12_.clear();
    this->F21_.clear();
  }

  template<typename scalar_t,typename integer_t>
  const DenseMatrix<scalar_t>& FrontLossy<scalar_t,integer_t>::F11
  (DenseM_t& tmp) const {
    if (!F11c_.rows()) return this->F11_;
    tmp = F11c_.decompress();
    return tmp;
  }

  template<typename scalar_t,typename integer_t> void
  FrontLossy<scalar_t,integer_t>::delete_factors() {
    FD_t::delete_factors();
    F11c_ = LossyMatrix<scalar_t>();
    F12c_ = LossyMatrix<scalar_t>();
    F21c_ = LossyMatrix<scalar_t>();
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontLossy<scalar_t,integer_t>::factor
  (const SpMat_t& A, const Opts_t& opts, VectorPool<scalar_t>& workspace,
   int etree_level, int task_depth) {
    auto e = FD_t::factor(A, opts, workspace, etree_level, task_depth);
    compress(opts, etree_level);
    return e;
  }

  template<typename scalar_t,typename integer_t> void
  FrontLossy<scalar_t,integer_t>::fwd_solve_phase2
  (DenseM_t& b, DenseM_t& bupd, int etree_level, int task_depth) const {
    if (this->dim_sep()) {
      DenseMW_t bloc(this->dim_sep(), b.cols(), b, this->sep_begin_, 0);
      bloc.laswp(this->piv_, true);
      DenseM_t tmp;
      const auto& F = F11(tmp);
      if (b.cols() == 1)
        trsv(UpLo::L, Trans::N, Diag::U, F, bloc, task_depth);
      else
        trsm(Side::L, UpLo::L, Trans::N, Diag::U,
             scalar_t(1.), F, bloc, task_depth);
      F21c_.mult_sub(bloc, bupd, task_depth);
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontLossy<scalar_t,integer_t>::bwd_solve_phase1
  (DenseM_t& y, DenseM_t& yupd, int etree_level, int task_depth) const {
    if (this->dim_sep()) {
      DenseMW_t yloc(this->dim_sep(), y.cols(), y, this->sep_begin_, 0);
      F12c_.mult_sub(yupd, yloc, task_depth);
      DenseM_t tmp;
      const auto& F = F11(tmp);
      if (y.cols() == 1)
        trsv(UpLo::U, Trans::N, Diag::N, F, yloc, task_depth);
      else
        trsm(Side::L, UpLo::U, Trans::N, Diag::N, scalar_t(1.),
             F, yloc, task_depth);
    }
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontLossy<scalar_t,integer_t>::node_inertia
  (integer_t& neg, integer_t& zero, integer_t& pos) const {
    DenseM_t tmp;
    return this->matrix_inertia(F11(tmp), neg, zero, pos);
  }

  // explicit template instantiations
  template class FrontLossy<float,int>;
  template class FrontLossy<double,int>;
  template class FrontLossy<std::complex<float>,int>;
  template class FrontLossy<std::complex<double>,int>;

  template class FrontLossy<float,long int>;
  template class FrontLossy<double,long int>;
  template class FrontLossy<std::complex<float>,long int>;
  template class FrontLossy<std::complex<double>,long int>;

  template class FrontLossy<float,long long int>;
  template class FrontLossy<double,long long int>;
  template class FrontLossy<std::complex<float>,long long int>;
  template class FrontLossy<std::complex<double>,long long int>;

} // end namespace strumpack
