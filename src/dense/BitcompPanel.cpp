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
 */
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#if defined(_OPENMP)
#include <omp.h>
#endif

#include "BitcompPanel.hpp"
#include "BLASLAPACKWrapper.hpp"
#include "StrumpackParameters.hpp"
#if defined(STRUMPACK_USE_BITCOMP)
#include <nvcomp/native/bitcomp.h>
#endif

namespace strumpack {

  namespace {

    // About this many bytes a chunk.  The device decompresses a batch in
    // parallel across its chunks, and a level of the device solve holds
    // only tens to hundreds of 512 KB ones: 0.17 s an application of
    // Poisson 200^3 on 4 ranks went to decompression, ~86 GB/s, where
    // ButterflyPACK measured 548 GB/s at 891 chunks and 641 at 3503
    // (0.125 MB), the ratio 19.00 -> 18.90 (its X_NR, GPU_CA_PLAN.md).
    constexpr std::size_t kChunkBytes = 128 * 1024;
    // The host product decompresses runs of consecutive chunks of up to
    // this many bytes before each multiply, so that its BLAS calls stay
    // as wide as with 512 KB chunks.
    constexpr std::size_t kRunBytes = 512 * 1024;

    // Bitcomp quantizes the real type: a complex block is its real and
    // imaginary parts, interleaved.
    template<typename scalar_t> struct Parts {
      using real_t = typename RealType<scalar_t>::value_type;
      static constexpr std::size_t per = sizeof(scalar_t) / sizeof(real_t);
    };

#if defined(STRUMPACK_USE_BITCOMP)
    template<typename real_t> bitcompDataType_t bitcomp_type();
    template<> bitcompDataType_t bitcomp_type<double>()
    { return BITCOMP_FP64_DATA; }
    template<> bitcompDataType_t bitcomp_type<float>()
    { return BITCOMP_FP32_DATA; }

    void check(bitcompResult_t r, const char* what) {
      if (r != BITCOMP_SUCCESS)
        throw std::runtime_error
          (std::string("Bitcomp ") + what + " failed: " +
           std::to_string(int(r)));
    }

    // A plan per uncompressed size and type, per thread (the solve's
    // threads decompress concurrently), kept: most chunks have one of a
    // few sizes.  The handles are not freed at thread exit.
    template<typename real_t> bitcompHandle_t plan(std::size_t bytes) {
      thread_local std::unordered_map<std::size_t, bitcompHandle_t> plans;
      auto it = plans.find(bytes);
      if (it != plans.end()) return it->second;
      if (plans.size() >= 1024) {
        for (auto& p : plans) bitcompDestroyPlan(p.second);
        plans.clear();
      }
      bitcompHandle_t h;
      check(bitcompCreatePlan(&h, bytes, bitcomp_type<real_t>(),
                              BITCOMP_LOSSY_FP_TO_SIGNED,
                              BITCOMP_DEFAULT_ALGO), "plan");
      plans.emplace(bytes, h);
      return h;
    }

    void host_compress(bitcompHandle_t h, const double* in, void* out,
                       double delta) {
      check(bitcompHostCompressLossy_fp64(h, in, out, delta), "compress");
    }
    void host_compress(bitcompHandle_t h, const float* in, void* out,
                       float delta) {
      check(bitcompHostCompressLossy_fp32(h, in, out, delta), "compress");
    }
#endif

    template<typename T> std::vector<T>& scratch(std::size_t n) {
      thread_local std::vector<T> s;
      if (s.size() < n) s.resize(n);
      return s;
    }

  } // end namespace

  template<typename scalar_t> void BitcompPanel<scalar_t>::for_tasks
  (std::size_t n, const std::function<void(std::size_t)>& f) {
    if (n <= 1) { if (n) f(0); return; }
#if defined(_OPENMP) && defined(STRUMPACK_USE_OPENMP_TASKLOOP)
    if (omp_in_parallel()) {
#pragma omp taskloop default(shared) grainsize(1)
      for (std::size_t t=0; t<n; t++) f(t);
    } else {
#pragma omp parallel
#pragma omp single
#pragma omp taskloop default(shared) grainsize(1)
      for (std::size_t t=0; t<n; t++) f(t);
    }
#else
    for (std::size_t t=0; t<n; t++) f(t);
#endif
  }

  template<typename scalar_t> std::size_t
  BitcompPanel<scalar_t>::chunk_columns(std::size_t rows) {
    return rows ? std::max<std::size_t>
      (1, kChunkBytes / (rows * sizeof(scalar_t))) : 1;
  }

  template<typename scalar_t>
  BitcompPanel<scalar_t>::BitcompPanel
  (std::size_t rows, std::size_t cols, std::vector<std::size_t>&& off,
   std::vector<char>&& data)
    : active_(true), rows_(rows), cols_(cols), ccols_(chunk_columns(rows)),
      off_(std::move(off)), data_(std::move(data)) {
    STRUMPACK_ADD_MEMORY(memory());
  }

  template<typename scalar_t> bool BitcompPanel<scalar_t>::available() {
#if defined(STRUMPACK_USE_BITCOMP)
    return true;
#else
    return false;
#endif
  }

  template<typename scalar_t>
  BitcompPanel<scalar_t>::BitcompPanel
  (const DenseMatrix<scalar_t>& A, double tol) {
#if defined(STRUMPACK_USE_BITCOMP)
    using real_t = typename Parts<scalar_t>::real_t;
    constexpr std::size_t per = Parts<scalar_t>::per;
    rows_ = A.rows();
    cols_ = A.cols();
    active_ = true;
    ccols_ = chunk_columns(rows_);
    const std::size_t nchunks = cols_ ? (cols_ + ccols_ - 1) / ccols_ : 0;
    off_.assign(nchunks+1, 0);
    if (!rows_ || !cols_) {
      STRUMPACK_ADD_MEMORY(memory());
      return;
    }
    const std::size_t maxlen = bitcompMaxBuflen(ccols_ * rows_ * sizeof(scalar_t));
    // the chunks' largest entries, then the chunks, as tasks (a panel is
    // up to tens of MB, and the fronts' threads compress concurrently)
    std::vector<real_t> cmax(nchunks, 0);
    for_tasks(nchunks, [&](std::size_t c) {
      const std::size_t j0 = c * ccols_, nc = std::min(ccols_, cols_ - j0);
      real_t m = 0;
      for (std::size_t j=j0; j<j0+nc; j++) {
        auto a = reinterpret_cast<const real_t*>(A.ptr(0, j));
        for (std::size_t i=0; i<rows_*per; i++) m = std::max(m, std::abs(a[i]));
      }
      cmax[c] = m;
    });
    const real_t amax = *std::max_element(cmax.begin(), cmax.end());
    // error <= delta/2 (Bitcomp rounds delta down to a power of two)
    const real_t delta = std::max
      (real_t(2 * tol * amax), std::numeric_limits<real_t>::min());
    std::vector<std::vector<char>> parts(nchunks);
    for_tasks(nchunks, [&](std::size_t c) {
      const std::size_t j0 = c * ccols_, nc = std::min(ccols_, cols_ - j0),
        bytes = nc * rows_ * sizeof(scalar_t);
      auto& out = scratch<char>(maxlen);
      const scalar_t* src = A.ptr(0, j0);
      if (A.ld() != rows_) {
        auto& in = scratch<scalar_t>(ccols_ * rows_);
        for (std::size_t j=0; j<nc; j++)
          std::copy(A.ptr(0, j0+j), A.ptr(0, j0+j) + rows_,
                    in.data() + j*rows_);
        src = in.data();
      }
      host_compress(plan<real_t>(bytes),
                    reinterpret_cast<const real_t*>(src), out.data(), delta);
      std::size_t cbytes = 0;
      check(bitcompGetCompressedSize(out.data(), &cbytes), "size");
      parts[c].assign(out.data(), out.data() + cbytes);
    });
    std::size_t total = 0;
    for (std::size_t c=0; c<nchunks; c++) {
      off_[c] = total;
      total += (parts[c].size() + chunk_align() - 1) / chunk_align() * chunk_align();
    }
    off_[nchunks] = total;
    data_.resize(total);
    for (std::size_t c=0; c<nchunks; c++)
      std::copy(parts[c].begin(), parts[c].end(), data_.data() + off_[c]);
    data_.shrink_to_fit();
    STRUMPACK_ADD_MEMORY(memory());
#else
    (void)A; (void)tol;
    throw std::logic_error
      ("BitcompPanel: STRUMPACK was built without Bitcomp (nvCOMP)");
#endif
  }

  template<typename scalar_t> std::size_t
  BitcompPanel<scalar_t>::memory() const {
    return data_.capacity() + off_.capacity() * sizeof(std::size_t);
  }

  template<typename scalar_t> void BitcompPanel<scalar_t>::release() {
    if (active_) STRUMPACK_SUB_MEMORY(memory());
    std::vector<char>().swap(data_);
    std::vector<std::size_t>().swap(off_);
    active_ = false;
    rows_ = cols_ = ccols_ = 0;
  }

  template<typename scalar_t> BitcompPanel<scalar_t>::~BitcompPanel() {
    release();
  }

  template<typename scalar_t> BitcompPanel<scalar_t>&
  BitcompPanel<scalar_t>::operator=(BitcompPanel<scalar_t>&& p) noexcept {
    if (this == &p) return *this;
    release();
    active_ = p.active_;  rows_ = p.rows_;  cols_ = p.cols_;
    ccols_ = p.ccols_;
    off_ = std::move(p.off_);
    data_ = std::move(p.data_);
    p.active_ = false;  p.rows_ = p.cols_ = p.ccols_ = 0;
    return *this;
  }

  template<typename scalar_t> void
  BitcompPanel<scalar_t>::mult_sub
  (const DenseMatrix<scalar_t>& x, DenseMatrix<scalar_t>& y) const {
#if defined(STRUMPACK_USE_BITCOMP)
    using real_t = typename Parts<scalar_t>::real_t;
    if (!rows_ || !cols_) return;
    const std::size_t nrhs = x.cols(), nchunks = off_.size() - 1;
    // chunks c0 to c1 (consecutive) decompressed in a row, then their
    // columns times x's rows into z (ld ldz): z += A(:, cols) x(cols, :)
    auto run = [&](std::size_t c0, std::size_t c1, scalar_t* z, std::size_t ldz) {
      const std::size_t j0 = c0 * ccols_, j1 = std::min(cols_, c1 * ccols_),
        nc = j1 - j0;
      auto& a = scratch<scalar_t>(nc * rows_);
      for (std::size_t c=c0; c<c1; c++) {
        const std::size_t cj0 = c * ccols_, cnc = std::min(ccols_, cols_ - cj0);
        check(bitcompHostUncompress(plan<real_t>(cnc * rows_ * sizeof(scalar_t)),
                                    data_.data() + off_[c],
                                    a.data() + (cj0 - j0) * rows_), "uncompress");
      }
      if (nrhs == 1)
        blas::gemv('N', rows_, nc, scalar_t(1.), a.data(), rows_,
                   x.ptr(j0, 0), 1, scalar_t(1.), z, 1);
      else
        blas::gemm('N', 'N', rows_, nrhs, nc, scalar_t(1.), a.data(), rows_,
                   x.ptr(j0, 0), x.ld(), scalar_t(1.), z, ldz);
    };
    const std::size_t per_run = std::max<std::size_t>
      (1, kRunBytes / std::max<std::size_t>(1, ccols_ * rows_ * sizeof(scalar_t)));
    // groups of chunks as tasks, each into its own accumulator (the
    // decompression is the cost, about 2.4 GB/s a thread: one thread a
    // front was 2x slower than the uncompressed solve, the groups 25%
    // faster, Poisson 200^3 on 4 ranks), then y -= their sum
    std::size_t groups = 1;
#if defined(_OPENMP) && defined(STRUMPACK_USE_OPENMP_TASKLOOP)
    const std::size_t nruns = (nchunks + per_run - 1) / per_run;
    if (nruns >= 4)
      groups = std::min<std::size_t>
        (nruns / 2, std::max(1, omp_in_parallel() ? omp_get_num_threads()
                             : omp_get_max_threads()));
#endif
    std::vector<scalar_t> acc(groups * rows_ * nrhs, scalar_t(0.));
    for_tasks(groups, [&](std::size_t g) {
      const std::size_t c1 = (g+1)*nchunks/groups;
      for (std::size_t c=g*nchunks/groups; c<c1; c+=per_run)
        run(c, std::min(c1, c+per_run), acc.data() + g * rows_ * nrhs, rows_);
    });
    for (std::size_t g=0; g<groups; g++)
      for (std::size_t j=0; j<nrhs; j++) {
        const scalar_t* z = acc.data() + (g * nrhs + j) * rows_;
        scalar_t* yj = y.ptr(0, j);
        for (std::size_t i=0; i<rows_; i++) yj[i] -= z[i];
      }
#else
    (void)x; (void)y;
    throw std::logic_error
      ("BitcompPanel: STRUMPACK was built without Bitcomp (nvCOMP)");
#endif
  }

  template<typename scalar_t> void
  BitcompPanel<scalar_t>::decompress(DenseMatrix<scalar_t>& A) const {
#if defined(STRUMPACK_USE_BITCOMP)
    using real_t = typename Parts<scalar_t>::real_t;
    assert(A.rows() == rows_ && A.cols() == cols_);
    if (!rows_ || !cols_) return;
    for_tasks(off_.size() - 1, [&](std::size_t c) {
      const std::size_t j0 = c * ccols_, nc = std::min(ccols_, cols_ - j0);
      const bool packed = A.ld() == rows_;
      scalar_t* out = packed ? A.ptr(0, j0) :
        scratch<scalar_t>(nc * rows_).data();
      check(bitcompHostUncompress(plan<real_t>(nc * rows_ * sizeof(scalar_t)),
                                  data_.data() + off_[c], out), "uncompress");
      if (!packed)
        for (std::size_t j=0; j<nc; j++)
          std::copy(out + j*rows_, out + (j+1)*rows_, A.ptr(0, j0+j));
    });
#else
    (void)A;
    throw std::logic_error
      ("BitcompPanel: STRUMPACK was built without Bitcomp (nvCOMP)");
#endif
  }

  // explicit template instantiations
  template class BitcompPanel<float>;
  template class BitcompPanel<double>;
  template class BitcompPanel<std::complex<float>>;
  template class BitcompPanel<std::complex<double>>;

} // end namespace strumpack
