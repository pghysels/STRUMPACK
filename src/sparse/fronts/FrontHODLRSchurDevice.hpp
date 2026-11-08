/*
 * STRUMPACK -- STRUctured Matrices PACKage.
 * See the license in the other files of this directory.
 */
// S = -F21 inv(F11) F12's black box on the device, for a four-block front's
// sampled Schur complement (FrontHODLR, FrontHODLRMPI): ButterflyPACK's
// construction from matvecs on the GPU keeps its vectors on the device, and
// with a host black box every sample went down to the host, through F12 (a
// device butterfly fed host vectors), F11's solve and F21, and back up
// (Poisson 200^3, 4 ranks: the black box was 106 of the 110 s S took, of it
// 57 outside F11's solve).  Here F12 and F21 apply to device vectors, and
// so does F11's inverse where ButterflyPACK can (an H2 factorized on the
// GPU on one rank, BPACKMatrix::inv_mult_device); elsewhere it takes host
// copies.
#ifndef FRONT_HODLR_SCHUR_DEVICE_HPP
#define FRONT_HODLR_SCHUR_DEVICE_HPP

#if defined(STRUMPACK_USE_CUDA)
#include <cuda_runtime.h>

#include "BPACK/BPACKMatrix.hpp"
#include "BPACK/ButterflyMatrix.hpp"

namespace strumpack {

  template<typename scalar_t> class SchurDeviceBox {
    using DenseM_t = DenseMatrix<scalar_t>;
    using BF_t = bpack::ButterflyMatrix<scalar_t>;
    using H_t = bpack::BPACKMatrix<scalar_t>;
  public:
    // inv_time / inv_calls: F11's solve seconds and calls, added to
    SchurDeviceBox(BF_t& F12, BF_t& F21, H_t& F11, double& inv_time,
                   double& inv_calls)
      : F12_(F12), F21_(F21), F11_(F11), inv_time_(inv_time),
        inv_calls_(inv_calls) {}
    SchurDeviceBox(const SchurDeviceBox&) = delete;
    SchurDeviceBox& operator=(const SchurDeviceBox&) = delete;
    ~SchurDeviceBox() {
      if (d1_) cudaFree(d1_);
      if (d2_) cudaFree(d2_);
    }

    // Y = op(S) X, X and Y device memory, this rank's rows, leading
    // dimensions the rows (ButterflyMatrix::device_mult_t); collective over
    // the butterflies' ranks, as the host black box is
    void operator()(Trans op, int nvec, const scalar_t* X, scalar_t* Y,
                    void* stream) {
      auto s = static_cast<cudaStream_t>(stream);
      // N: F12 X, inv(F11), -F21; T: F21^T X, inv(F11)^T, -F12^T
      BF_t& F1 = (op == Trans::N) ? F12_ : F21_;
      BF_t& F2 = (op == Trans::N) ? F21_ : F12_;
      const int nin = (op == Trans::N) ? F1.lcols() : F1.lrows();
      const int nsep = (op == Trans::N) ? F1.lrows() : F1.lcols();
      const int nout = (op == Trans::N) ? F2.lrows() : F2.lcols();
      const std::size_t bs = std::size_t(std::max(nsep, 1)) * nvec;
      grow(d1_, c1_, bs);
      grow(d2_, c2_, bs);
      const bool f1_device =
        F1.mult_device(op, nvec, X, std::max(nin, 1), d1_, std::max(nsep, 1));
      // F11's solve on the device vectors where ButterflyPACK can, else on
      // host copies; into d2_ either way
      const bool f11_device = f1_device &&
        F11_.inv_mult_device(op, nvec, d1_, nsep, d2_, nsep, stream);
      DenseM_t T2(f11_device ? 0 : nsep, nvec);
      if (!f11_device) {
        DenseM_t T1(nsep, nvec);
        if (f1_device)
          copy(T1.data(), T1.ld(), d1_, nsep, nsep, nvec, cudaMemcpyDeviceToHost, s);
        else {  // (the device declined: the host's product)
          DenseM_t Xh(nin, nvec);
          copy(Xh.data(), Xh.ld(), X, nin, nin, nvec, cudaMemcpyDeviceToHost, s);
          F1.mult(op, Xh, T1);
        }
        F11_.inv_mult(op, T1, T2);
        copy(d2_, nsep, T2.data(), T2.ld(), nsep, nvec, cudaMemcpyHostToDevice, s);
      }
      inv_time_ += F11_.get_stat("Time_C_Mult");
      inv_calls_ += 1;
      if (!F2.mult_device(op, nvec, d2_, std::max(nsep, 1), Y,
                          std::max(nout, 1), scalar_t(-1.), scalar_t(0.))) {
        if (f11_device) {
          T2.resize(nsep, nvec);
          copy(T2.data(), T2.ld(), d2_, nsep, nsep, nvec, cudaMemcpyDeviceToHost, s);
        }
        DenseM_t Yh(nout, nvec);
        F2.mult(op, T2, Yh);
        Yh.scale(scalar_t(-1.));
        copy(Y, nout, Yh.data(), Yh.ld(), nout, nvec, cudaMemcpyHostToDevice, s);
      }
    }

  private:
    BF_t &F12_, &F21_;
    H_t& F11_;
    double &inv_time_, &inv_calls_;
    scalar_t *d1_ = nullptr, *d2_ = nullptr;
    std::size_t c1_ = 0, c2_ = 0;

    static void grow(scalar_t*& p, std::size_t& cap, std::size_t n) {
      if (n <= cap) return;
      if (p) cudaFree(p);
      p = nullptr;
      if (cudaMalloc(&p, n*sizeof(scalar_t)) != cudaSuccess)
        throw std::runtime_error("SchurDeviceBox: no device memory for "
                                 "the samples' intermediates");
      cap = n;
    }
    // an m x n block between leading dimensions, complete on return
    static void copy(void* dst, std::size_t ldd, const void* src,
                     std::size_t lds, int m, int n, cudaMemcpyKind kind,
                     cudaStream_t s) {
      if (m <= 0 || n <= 0) return;
      cudaMemcpy2DAsync(dst, ldd*sizeof(scalar_t), src, lds*sizeof(scalar_t),
                        m*sizeof(scalar_t), n, kind, s);
      cudaStreamSynchronize(s);
    }
  };

} // end namespace strumpack

#endif // STRUMPACK_USE_CUDA
#endif // FRONT_HODLR_SCHUR_DEVICE_HPP
