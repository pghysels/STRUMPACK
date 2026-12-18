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
#include <complex>
#include <cstdint>
#include <iostream>
#include <thrust/complex.h>

#define STRUMPACK_NO_TRIPLET_MPI
#include "FrontGPUKernels.hpp"
#include "dense/CUDAWrapper.hpp"


namespace strumpack {
  namespace gpu {

    /**
     * Get the real T type corresponding to a scalar, for instance T,
     * std::complex<T> or thrust::complex<T>, to be used for instance
     * to compute norms or absolute value.
     */
    template<class T> struct real_type { typedef T value_type; };
    template<class T> struct real_type<thrust::complex<T>> { typedef T value_type; };
    template<class T> struct real_type<std::complex<T>> { typedef T value_type; };

    /**
     * The types float2 and double2 are binary the same as
     * std::complex or thrust::complex, but they can be used as
     * __shared__ variables, whereas thrust::complex cannot because it
     * doesn't have a no-argument default constructor.
     */
    template<class T> struct primitive_type { typedef T value_type; };
    template<> struct primitive_type<thrust::complex<float>> { typedef float2 value_type; };
    template<> struct primitive_type<thrust::complex<double>> { typedef double2 value_type; };
    template<> struct primitive_type<std::complex<float>> { typedef float2 value_type; };
    template<> struct primitive_type<std::complex<double>> { typedef double2 value_type; };

    /**
     * Get the corresponding thrust::complex for std::complex
     */
    template<class T> struct cuda_type { typedef T value_type; };
    template<class T> struct cuda_type<std::complex<T>> { typedef thrust::complex<T> value_type; };

    __device__ float real_part(float& a) { return a; }
    __device__ double real_part(double& a) { return a; }
    __device__ float real_part(thrust::complex<float>& a) { return a.real(); }
    __device__ double real_part(thrust::complex<double>& a) { return a.real(); }

    __device__ float absolute_value(float& a) { return fabsf(a); }
    __device__ double absolute_value(double& a) { return fabs(a); }
    __device__ float absolute_value(thrust::complex<float>& a) { return thrust::abs(a); }
    __device__ double absolute_value(thrust::complex<double>& a) { return thrust::abs(a); }

    /**
     * Floor a pivot's magnitude at thresh while KEEPING ITS PHASE: of all z
     * with |z| = thresh this is the one nearest p, so it is the smallest
     * modification that achieves the floor.  Real scalars reduce to the old
     * +-thresh by sign, bit for bit.  Landing a COMPLEX pivot on the real
     * axis -- what this did before -- throws away the imaginary part, which
     * on a time-harmonic problem is the loss/radiation physics, and rotates
     * a purely imaginary pivot by 90 degrees.  p == 0 has no phase and
     * dividing by it would yield NaN, so it falls back to a real thresh.
     */
    template<typename T, typename real_t> __device__ inline T
    pivot_at_threshold(const T& p, real_t absp, real_t thresh) {
      return (absp == real_t(0)) ? T(thresh) : p * (thresh / absp);
    }

    /* How many pivots the device kernels actually floored.  TU-local, so the
     * other .cu keeps its own without a duplicate symbol; read back once per
     * factorization, never per front.  */
    static __device__ unsigned long long d_replaced_pivots = 0;
    __device__ inline void count_replaced_pivot() {
      atomicAdd(&d_replaced_pivots, 1ULL);
    }


    /**
     * Put elements of the sparse matrix in the F11, F12 and F21 parts
     * of the front.  The sparse elements are taken from F.e11, F.e12,
     * F.e21, which are lists of triplets {r,c,v}. The front is
     * assumed to be initialized to zero.
     *
     */
    template<typename T, int unroll> __global__ void
    assemble_kernel(unsigned int nf, AssembleData<T>* dat) {
      int idx = blockIdx.x * blockDim.x * unroll + threadIdx.x,
        op = blockIdx.y * blockDim.y + threadIdx.y;
      if (op >= nf) return;
      auto& F = dat[op];
      for (int i=0, j=idx; i<unroll; i++, j+=blockDim.x) {
        if (j >= F.n11) break;
        auto& t = F.e11[j];
        F.F11[t.r + t.c*F.d1] = t.v;
      }
      for (int i=0, j=idx; i<unroll; i++, j+=blockDim.x) {
        if (j >= F.n12) break;
        auto& t = F.e12[j];
        F.F12[t.r + t.c*F.d1] = t.v;
      }
      for (int i=0, j=idx; i<unroll; i++, j+=blockDim.x) {
        if (j >= F.n21) break;
        auto& t = F.e21[j];
        F.F21[t.r + t.c*F.d2] = t.v;
      }
    }


    /**
     * Single extend-add operation from one contribution block into
     * the parent front. d1 is the size of F11, d2 is the size of F22.
     */
    template<typename T, unsigned int unroll>
    __global__ void extend_add_kernel
    (unsigned int by0, unsigned int nf, AssembleData<T>* dat, bool left) {
      int y = blockIdx.x * blockDim.x + threadIdx.x,
        x0 = (blockIdx.y + by0) * unroll,
        z = blockIdx.z * blockDim.z + threadIdx.z;
      if (z >= nf) return;
      auto& f = dat[z];
      auto CB = left ? f.CB1 : f.CB2;
      if (!CB) return;
      auto dCB = left ? f.dCB1 : f.dCB2;
      if (y >= dCB) return;
      auto I = left ? f.I1 : f.I2;
      auto Iy = I[y];
      CB += y + x0*dCB;
      int d1 = f.d1, d2 = f.d2;
      int ld;
      T* F[2];
      if (Iy < d1) {
        ld = d1;
        F[0] = f.F11+Iy;
        F[1] = f.F12+Iy-d1*d1;
      } else {
        ld = d2;
        F[0] = f.F21+Iy-d1;
        F[1] = f.F22+Iy-d1-d1*d2;
      }
#pragma unroll
      for (int i=0; i<unroll; i++) {
        int x = x0 + i;
        if (x >= dCB) break;
        auto Ix = I[x];
        F[Ix >= d1][Ix*ld] += CB[i*dCB];
      }
    }

    template<typename T> void
    assemble(unsigned int nf, AssembleData<T>* dat,
             AssembleData<T>* ddat) {
      { // front assembly from sparse matrix
        std::size_t nnz = 0;
        for (unsigned int f=0; f<nf; f++)
          nnz = std::max
            (nnz, std::max(dat[f].n11, std::max(dat[f].n12, dat[f].n21)));
        if (nnz) {
          unsigned int nt = 512, ops = 1;
          const int unroll = 8;
          while (nt*unroll > nnz && nt > 8 && ops < 64) {
            nt /= 2;
            ops *= 2;
          }
          ops = std::min(ops, nf);
          unsigned int nb = (nnz + nt*unroll - 1) / (nt*unroll),
            nbf = (nf + ops - 1) / ops;
          dim3 block(nt, ops);
          for (unsigned int f=0; f<nbf; f+=MAX_BLOCKS_Y) {
            dim3 grid(nb, std::min(nbf-f, MAX_BLOCKS_Y));
            assemble_kernel<T,unroll><<<grid,block>>>(nf-f*ops, ddat+f*ops);
          }
        }
      }
      gpu_check(cudaPeekAtLastError());
      { // extend-add
        int du = 0;
        for (unsigned int f=0; f<nf; f++)
          du = std::max(du, std::max(dat[f].dCB1, dat[f].dCB2));
        if (du) {
          const unsigned int unroll = 16;
          unsigned int nt = 512, ops = 1;
          while (nt > du && ops < 64) {
            nt /= 2;
            ops *= 2;
          }
          ops = std::min(ops, nf);
          unsigned int nbx = (du + nt - 1) / nt,
            nby = (du + unroll - 1) / unroll,
            nbf = (nf + ops - 1) / ops;
          dim3 block(nt, 1, ops);
          using T_ = typename cuda_type<T>::value_type;
          auto dat_ = reinterpret_cast<AssembleData<T_>*>(ddat);
          for (unsigned int y=0; y<nby; y+=MAX_BLOCKS_Y) {
            unsigned int ny = std::min(nby-y, MAX_BLOCKS_Y);
            for (unsigned int f=0; f<nbf; f+=MAX_BLOCKS_Z) {
              dim3 grid(nbx, ny, std::min(nbf-f, MAX_BLOCKS_Z));
              extend_add_kernel<T_,unroll><<<grid, block>>>
                (y, nf-f*ops, dat_+f*ops, true);
              extend_add_kernel<T_,unroll><<<grid, block>>>
                (y, nf-f*ops, dat_+f*ops, false);
            }
          }
        }
      }
      gpu_check(cudaPeekAtLastError());
    }


    // /**
    //  * This only works if value >= 0.
    //  * It's assuming two's complement for the int.
    //  * __float_as_int is like reinterpret_cast<int&>(value)
    //  */
    // __device__ __forceinline__ void atomicAbsMax(float* data, float value) {
    //   atomicMax((int *)data, __float_as_int(value));
    // }
    // __device__ __forceinline__ void atomicAbsMax(double* addr, double value) {
    //   // why does this not compile?
    //   atomicMax((long long int *)addr, __double_as_longlong(value));
    // }


    /**
     * LU with row pivoting, with a single NTxNT thread block. The
     * matrix size n must be less than NT.
     *
     * This is a naive implementation. The goal here is to reduce
     * kernel launch overhead by batching many small LU
     * factorizations.
     *
     * Use thrust::complex instead of std::complex.
     */
    template<typename T, int NT> __device__ void
    LU_block_kernel(int n, T* F, int* piv, int* info) {
      using cuda_primitive_t = typename primitive_type<T>::value_type;
      using real_t = typename real_type<T>::value_type;
      __shared__ int p;
      __shared__ cuda_primitive_t M_[NT*NT];
      T* M = reinterpret_cast<T*>(M_);
      __shared__ real_t Mmax, cabs[NT];
      int j = threadIdx.x, i = threadIdx.y;
      if (i == 0 && j == 0)
        *info = 0;

      // copy F from global device storage into shared memory
      if (i < n && j < n)
        M[i+j*NT] = F[i+j*n];
      __syncthreads();

      for (int k=0; k<n; k++) {
        // only 1 thread looks for the pivot element
        // this should be optimized?
        if (j == k && i >= k)
          cabs[i] = absolute_value(M[i+j*NT]);
        __syncthreads();
        if (j == k && i == k) {
          p = k;
          Mmax = cabs[k];
          for (int l=k+1; l<n; l++) {
            auto tmp = cabs[l];
            if (tmp > Mmax) {
              Mmax = tmp;
              p = l;
            }
          }
          piv[k] = p + 1;
        }
        __syncthreads();
        if (Mmax == T(0.)) {
          if (j == k && i == k && *info == 0)
            *info = k;
        } else {
          // swap row k with the pivot row
          if (j < n && i == k && p != k) {
            auto tmp = M[k+j*NT];
            M[k+j*NT] = M[p+j*NT];
            M[p+j*NT] = tmp;
          }
          __syncthreads();
          // divide by the pivot element
          if (j == k && i > k && i < n)
            M[i+k*NT] /= M[k+k*NT];
          __syncthreads();
          // Schur update
          if (j > k && i > k && j < n && i < n)
            M[i+j*NT] -= M[i+k*NT] * M[k+j*NT];
          __syncthreads();
        }
      }
      // write back from shared to global device memory
      if (i < n && j < n)
        F[i+j*n] = M[i+j*NT];
    }

    template<typename T, int NT, typename real_t> __global__ void
    LU_block_kernel_batched(FrontData<T>* dat, bool replace,
                            real_t thresh, int* dinfo) {
      FrontData<T>& A = dat[blockIdx.x];
      LU_block_kernel<T,NT>(A.n1, A.F11, A.piv, &dinfo[blockIdx.x]);
      if (replace) {
        int i = threadIdx.x, j = threadIdx.y;
        if (i == j && i < A.n1) {
          std::size_t k = i + i*A.n1;
          auto a = absolute_value(A.F11[k]);
          if (a < thresh) {
            A.F11[k] = pivot_at_threshold(A.F11[k], a, thresh);
            count_replaced_pivot();
          }
        }
      }
    }

    template<typename T, typename real_t> __global__ void
    replace_pivots_kernel(int n, T* A, real_t thresh) {
      int i = blockIdx.x * blockDim.x + threadIdx.x;
      if (i < n) {
        std::size_t k = i + i*n;
        auto a = absolute_value(A[k]);
        if (a < thresh) {
          A[k] = pivot_at_threshold(A[k], a, thresh);
          count_replaced_pivot();
        }
      }
    }

    template<typename T, typename real_t>
    void replace_pivots(int n, T* A, real_t thresh, gpu::Stream* s) {
      if (!n) return;
      using T_ = typename cuda_type<T>::value_type;
      int NT = 128;
      if (s)
        replace_pivots_kernel<T_,real_t>
          <<<(n+NT-1)/NT, NT, 0, get_cuda_stream(*s)>>>(n, (T_*)(A), thresh);
      else
        replace_pivots_kernel<T_,real_t><<<(n+NT-1)/NT, NT>>>
          (n, (T_*)(A), thresh);
      gpu_check(cudaPeekAtLastError());
    }

    template<typename T, typename real_t> __global__ void
    replace_pivots_vbatch_kernel(int* dn, T** dA, int* lddA, real_t thresh,
                                 unsigned int batchCount) {
      int i = blockIdx.x * blockDim.x + threadIdx.x,
        f = blockIdx.y * blockDim.y + threadIdx.y;
      if (f >= batchCount) return;
      if (i >= dn[f]) return;
      auto A = dA[f];
      auto ldA = lddA[f];
      std::size_t ii = i + i*ldA;
      auto a = absolute_value(A[ii]);
      if (a < thresh) {
        A[ii] = pivot_at_threshold(A[ii], a, thresh);
        count_replaced_pivot();
      }
    }

    template<typename T, typename real_t>
    void replace_pivots_vbatched(Handle& handle, int* dn, int max_n,
                                 T** dA, int* lddA, real_t thresh,
                                 unsigned int batchCount) {
      if (max_n <= 0 || !batchCount) return;
      unsigned int nt = 512, ops = 1;
      while (nt > max_n) {
        nt /= 2;
        ops *= 2;
      }
      ops = std::min(ops, batchCount);
      unsigned int nbx = (max_n + nt - 1) / nt,
        nbf = (batchCount + ops - 1) / ops;
      dim3 block(nt, ops);
      using T_ = typename cuda_type<T>::value_type;
      for (unsigned int f=0; f<nbf; f+=MAX_BLOCKS_Y) {
        dim3 grid(nbx, std::min(nbf-f, MAX_BLOCKS_Y));
        cudaStream_t streamId;
        cublasGetStream(get_cublas_handle(handle), &streamId);
        auto f0 = f * ops;
        replace_pivots_vbatch_kernel<<<grid, block, 0, streamId>>>
          (dn+f0, (T_**)(dA)+f0, lddA+f0, thresh, batchCount-f0);
        gpu_check(cudaPeekAtLastError());
      }
    }

    /**
     * LU solve with matrix F factor in LU, with pivot vector piv. F
     * is n x n, and n <= NT. X is the right hand side, and is n x
     * m. Both F and X have leading dimension n.
     *
     * NTxNT is the dimension of the thread block.
     *
     * This doesn't work for T = std::complex<?>, use
     * T=thrust::complex<?> instead.
     */
    template<typename T, int NT> __device__ void
    solve_block_kernel(int n, int m, T* F, T* X, int* piv) {
      using primitive_t = typename primitive_type<T>::value_type;
      __shared__ int P[NT];
      __shared__ primitive_t A_[NT*NT], B_[NT*NT];
      T *B = reinterpret_cast<T*>(B_), *A = reinterpret_cast<T*>(A_);
      int j = threadIdx.x, i = threadIdx.y;
      if (j == 0)
        P[i] = i;
      __syncthreads();
      if (i == 0 && j == 0)
        for (int k=0; k<n; k++) {
          auto p = piv[k]-1;
          auto tmp = P[k];
          P[k] = P[p];
          P[p] = tmp;
        }
      // put matrix F in shared memory
      if (i < n && j < n)
        A[j+i*NT] = F[i+j*n];
      __syncthreads();

      // loop over blocks of NT columns of X
      for (int b=0; b<m; b+=NT) {
        int c = b + j;

        // put X in shared memory, while applying the permutation
        if (i < n && c < m)
          B[j+i*NT] = X[P[i]+c*n];
        __syncthreads();

        // solve with L (unit diagonal)
        for (int k=0; k<n; k++) {
          if (i > k && i < n && c < m)
            B[j+i*NT] -= A[k+i*NT] * B[j+k*NT];
          __syncthreads();
        }

        // solve with U
        for (int k=n-1; k>=0; k--) {
          if (i == k && c < m)
            B[j+i*NT] /= A[i+i*NT];
          __syncthreads();
          if (i < k && c < m)
            B[j+i*NT] -= A[k+i*NT] * B[j+k*NT];
          __syncthreads();
        }

        // write from shared back to global device memory
        if (i < n && c < m)
          X[i+c*n] = B[j+i*NT];
      }
    }

    template<typename T, int NT> __global__ void
    solve_block_kernel_batched(FrontData<T>* dat) {
      FrontData<T>& A = dat[blockIdx.x];
      solve_block_kernel<T,NT>(A.n1, A.n2, A.F11, A.F12, A.piv);
    }


    /**
     * Compute F -= F21 * F12, where F is d2 x d2 and F12 is d1 x d2.
     * d1 is <= NT. This should be called with a single NT x NT thread
     * block.
     */
    template<typename T, int NT> __device__ void
    Schur_block_kernel(int d1, int d2, T* F12, T* F21, T* F22) {
      using cuda_primitive_t = typename primitive_type<T>::value_type;
      __shared__ cuda_primitive_t B_[NT*NT], A_[NT*NT];
      T *B = reinterpret_cast<T*>(B_), *A = reinterpret_cast<T*>(A_);
      int j = threadIdx.x, i = threadIdx.y;
      A[j+i*NT] = B[j+i*NT] = 0.;
      for (int cb=0; cb<d2; cb+=NT) {
        int c = cb + j;
        // put NT columns of F12 in shared memory B
        if (i < d1 && c < d2)
          B[j+i*NT] = F12[i+c*d1];
        __syncthreads();
        for (int rb=0; rb<d2; rb+=NT) {
          int r = rb + i;
          // put NT rows of F21 in shared memory A
          if (r < d2 && j < d1)
            A[j+i*NT] = F21[r+j*d2];
          __syncthreads(); // wait for A and B
          if (c < d2 && r < d2) {
            T tmp(0.);
            // k < d1 <= NT, by using k<NT this can be unrolled
            for (int k=0; k<NT; k++)
              tmp += A[k+i*NT] * B[j+k*NT];
            F22[r+c*d2] -= tmp;
          }
          __syncthreads(); // sync before reading new A/B
        }
      }
    }

    template<typename T, int NT> __global__ void
    Schur_block_kernel_batched(FrontData<T>* dat) {
      FrontData<T>& A = dat[blockIdx.x];
      Schur_block_kernel<T,NT>(A.n1, A.n2, A.F12, A.F21, A.F22);
    }


    template<typename T, int NT, typename real_t>
    void factor_block_batch(unsigned int count, FrontData<T>* dat,
                            bool replace, real_t thresh, int* dinfo) {
      if (!count) return;
      using T_ = typename cuda_type<T>::value_type;
      auto dat_ = reinterpret_cast<FrontData<T_>*>(dat);
      dim3 block(NT, NT); //, grid(count, 1, 1);
      LU_block_kernel_batched<T_,NT,real_t><<<count, block>>>
        (dat_, replace, thresh, dinfo);
      gpu_check(cudaPeekAtLastError());
      solve_block_kernel_batched<T_,NT><<<count, block>>>(dat_);
      gpu_check(cudaPeekAtLastError());
      Schur_block_kernel_batched<T_,NT><<<count, block>>>(dat_);
      gpu_check(cudaPeekAtLastError());
    }


    template<typename T, int NT> __global__ void
    solve_block_kernel_batched(int nrhs, FrontData<T>* dat) {
      FrontData<T>& A = dat[blockIdx.x];
      solve_block_kernel<T,NT>(A.n1, nrhs, A.F11, A.F12, A.piv);
    }

    /**
     * Single extend-add operation along the column dimension, for the
     * solve.  d1 is the size of F11, d2 is the size of F22.
     */
    template<typename T> __device__ void
    ea_rhs_kernel(int r, int N, int nrhs,
                  int dsep, int dupd, int dCB,
                  T* b, T* bupd, T* CB, std::size_t* I) {
      if (r >= dCB) return;
      auto Ir = I[r];
      for (int c=0; c<nrhs; c++)
        if (Ir < dsep) b[Ir+c*N] += CB[r+c*dCB];
        else bupd[Ir-dsep+c*dupd] += CB[r+c*dCB];
    }

    template<typename T> __global__ void
    extend_add_rhs_kernel_left
    (int N, int nrhs, unsigned int nf, AssembleData<T>* dat) {
      int r = blockIdx.x * blockDim.x + threadIdx.x,
        i = blockIdx.y * blockDim.y + threadIdx.y;
      if (i >= nf) return;
      auto& f = dat[i];
      if (f.CB1)
        ea_rhs_kernel(r, N, nrhs, f.d1, f.d2, f.dCB1,
                      f.F11, f.F21, f.CB1, f.I1);
    }
    template<typename T> __global__ void
    extend_add_rhs_kernel_right
    (int N, int nrhs, unsigned int nf, AssembleData<T>* dat) {
      int r = blockIdx.x * blockDim.x + threadIdx.x,
        i = blockIdx.y * blockDim.y + threadIdx.y;
      if (i >= nf) return;
      auto& f = dat[i];
      if (f.CB2)
        ea_rhs_kernel(r, N, nrhs, f.d1, f.d2, f.dCB2,
                      f.F11, f.F21, f.CB2, f.I2);
    }

    template<typename T> void
    extend_add_rhs(int N, int nrhs, unsigned int nf,
                   AssembleData<T>* dat, AssembleData<T>* ddat) {
      int du = 0;
      for (unsigned int f=0; f<nf; f++)
        du = std::max(du, std::max(dat[f].dCB1, dat[f].dCB2));
      if (!du) return;
      unsigned int nt = 512, ops = 1;
      while (nt > du && ops < 64) {
        nt /= 2;
        ops *= 2;
      }
      ops = std::min(ops, nf);
      unsigned int nb = (du + nt - 1) / nt, nbf = (nf + ops - 1) / ops;
      dim3 block(nt, ops);
      using T_ = typename cuda_type<T>::value_type;
      auto dat_ = reinterpret_cast<AssembleData<T_>*>(ddat);
      for (unsigned int f=0; f<nbf; f+=MAX_BLOCKS_Z) {
        dim3 grid(nb, std::min(nbf-f, MAX_BLOCKS_Z));
        extend_add_rhs_kernel_left<<<grid, block>>>
          (N, nrhs, nf-f*ops, dat_+f*ops);
        extend_add_rhs_kernel_right<<<grid, block>>>
          (N, nrhs, nf-f*ops, dat_+f*ops);
      }
      gpu_check(cudaPeekAtLastError());
    }


    /**
     * Single extend-add operation along the column dimension, for the
     * solve.  d1 is the size of F11, d2 is the size of F22.
     */
    template<typename T> __device__ void
    extract_rhs_kernel(int r, int N, int nrhs,
                       int dsep, int dupd, int dCB,
                       T* b, T* bupd, T* CB, std::size_t* I) {
      if (r >= dCB) return;
      auto Ir = I[r];
      for (int c=0; c<nrhs; c++)
        if (Ir < dsep) CB[r+c*dCB] = b[Ir+c*N];
        else CB[r+c*dCB] = bupd[Ir-dsep+c*dupd];
    }

    template<typename T> __global__ void
    extract_rhs_kernel(int N, int nrhs, unsigned int nf,
                       AssembleData<T>* dat) {
      int r = blockIdx.x * blockDim.x + threadIdx.x,
        i = blockIdx.y * blockDim.y + threadIdx.y;
      if (i >= nf) return;
      auto& f = dat[i];
      if (f.CB1)
        extract_rhs_kernel(r, N, nrhs, f.d1, f.d2, f.dCB1,
                           f.F11, f.F21, f.CB1, f.I1);
      if (f.CB2)
        extract_rhs_kernel(r, N, nrhs, f.d1, f.d2, f.dCB2,
                           f.F11, f.F21, f.CB2, f.I2);
    }

    template<typename T> void
    extract_rhs(int N, int nrhs, unsigned int nf, AssembleData<T>* dat,
                AssembleData<T>* ddat) {
      int du = 0;
      for (unsigned int f=0; f<nf; f++)
        du = std::max(du, std::max(dat[f].dCB1, dat[f].dCB2));
      if (!du) return;
      unsigned int nt = 512, ops = 1;
      while (nt > du && ops < 64) {
        nt /= 2;
        ops *= 2;
      }
      ops = std::min(ops, nf);
      unsigned int nb = (du + nt - 1) / nt, nbf = (nf + ops - 1) / ops;
      dim3 block(nt, ops);
      using T_ = typename cuda_type<T>::value_type;
      auto dat_ = reinterpret_cast<AssembleData<T_>*>(ddat);
      for (unsigned int f=0; f<nbf; f+=MAX_BLOCKS_Z) {
        dim3 grid(nb, std::min(nbf-f, MAX_BLOCKS_Z));
        extract_rhs_kernel<<<grid, block>>>
          (N, nrhs, nf-f*ops, dat_+f*ops);
      }
    }


    // one block a task: a column y at a time, a thread a row j of the
    // sketch over its own entries of W (no atomics)
    template<typename T> __global__ void
    cb_sketch_kernel(const T* CB, std::size_t ld, bool transposed,
                     const CBSketchItem* items, const CBSketchTask* tasks,
                     T* out) {
      const auto t = tasks[blockIdx.x];
      const auto q = items[t.item];
      T* o = out + q.off;
      T* dst = static_cast<T*>(q.dst);
      for (int y=t.y0; y<t.y1; y++) {
        const std::size_t yc = q.yidx[y];
        for (int j=threadIdx.x; j<q.d; j+=blockDim.x) {
          T s(0);
          for (int e=q.wptr[j]; e<q.wptr[j+1]; e++) {
            const std::size_t w = q.widx[q.witem[e]];
            s += T(q.wval[e]) * (transposed ? CB[yc + w*ld] : CB[w + yc*ld]);
          }
          // (a part's columns go to distinct places, its rows to one
          // thread each: no two threads add into one entry)
          if (dst) dst[j + std::size_t(q.dcols[y])*q.dld] += s;
          else o[j + std::size_t(y)*q.d] = s;
        }
      }
    }

    template<typename T> void
    cb_sketch(const T* CB, std::size_t ld, bool transposed,
              const CBSketchItem* items, const CBSketchTask* tasks,
              int ntasks, T* out, cudaStream_t stream) {
      if (ntasks <= 0) return;
      using T_ = typename cuda_type<T>::value_type;
      cb_sketch_kernel<T_><<<ntasks, 128, 0, stream>>>
        ((const T_*)CB, ld, transposed, items, tasks, (T_*)out);
      gpu_check(cudaPeekAtLastError());
    }

    template<typename T> __global__ void
    cb_gather_kernel(const T* CB, std::size_t ld, const CBGatherItem* items,
                     const CBGatherTask* tasks, T* out) {
      const auto t = tasks[blockIdx.x];
      const auto q = items[t.item];
      T* dst = static_cast<T*>(q.dst);
      for (int j=t.j0; j<t.j1; j++) {
        const T* c = CB + std::size_t(q.cj[j])*ld;
        if (dst) {
          // (a block's rows and columns go to distinct places)
          T* o = dst + std::size_t(q.dcols[j])*q.dld;
          for (int i=threadIdx.x; i<q.m; i+=blockDim.x) o[q.drows[i]] += c[q.ri[i]];
        } else {
          T* o = out + q.off + std::size_t(j)*q.m;
          for (int i=threadIdx.x; i<q.m; i+=blockDim.x) o[i] = c[q.ri[i]];
        }
      }
    }

    template<typename T> void
    cb_gather(const T* CB, std::size_t ld, const CBGatherItem* items,
              const CBGatherTask* tasks, int ntasks, T* out,
              cudaStream_t stream) {
      if (ntasks <= 0) return;
      using T_ = typename cuda_type<T>::value_type;
      cb_gather_kernel<T_><<<ntasks, 128, 0, stream>>>
        ((const T_*)CB, ld, items, tasks, (T_*)out);
      gpu_check(cudaPeekAtLastError());
    }

    __device__ void atomic_add_to(float* a, float v) { atomicAdd(a, v); }
    __device__ void atomic_add_to(double* a, double v) { atomicAdd(a, v); }
    template<typename T> __device__ void
    atomic_add_to(thrust::complex<T>* a, thrust::complex<T> v) {
      T* p = reinterpret_cast<T*>(a);
      atomicAdd(p, v.real());
      atomicAdd(p+1, v.imag());
    }

    template<typename T> __global__ void
    add_entries_kernel(T* const* dst, const std::int64_t* ld, const int* k,
                       const int* i, const int* q, const T* v,
                       std::size_t n) {
      const std::size_t e = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
      if (e >= n) return;
      atomic_add_to(dst[k[e]] + i[e] + std::size_t(q[e])*ld[k[e]], v[e]);
    }

    template<typename real_t> __global__ void
    chunk_absmax_kernel(const AbsMaxItem* items, int nitems, real_t* out) {
      __shared__ real_t s[256];
      for (int i=blockIdx.x; i<nitems; i+=gridDim.x) {
        const real_t* p = static_cast<const real_t*>(items[i].p);
        const std::size_t n = items[i].n;
        real_t v = 0;
        for (std::size_t k=threadIdx.x; k<n; k+=blockDim.x) {
          const real_t a = p[k] < real_t(0) ? -p[k] : p[k];
          v = a > v ? a : v;
        }
        s[threadIdx.x] = v;
        __syncthreads();
        for (int w=blockDim.x/2; w>0; w/=2) {
          if (threadIdx.x < w && s[threadIdx.x+w] > s[threadIdx.x])
            s[threadIdx.x] = s[threadIdx.x+w];
          __syncthreads();
        }
        if (threadIdx.x == 0) out[i] = s[0];
        __syncthreads();
      }
    }
    template<typename real_t> void
    chunk_absmax(const AbsMaxItem* items, int nitems, real_t* out,
                 cudaStream_t stream) {
      if (nitems <= 0) return;
      chunk_absmax_kernel<real_t><<<std::min(nitems, 65535), 256, 0, stream>>>
        (items, nitems, out);
      gpu_check(cudaPeekAtLastError());
    }

    __global__ void copy_spans_kernel(const CopySpan* spans, int nspans) {
      for (int i=blockIdx.x; i<nspans; i+=gridDim.x) {
        const auto src = reinterpret_cast<const std::uint32_t*>(spans[i].src);
        const auto dst = reinterpret_cast<std::uint32_t*>(spans[i].dst);
        const std::size_t w = spans[i].bytes / 4;
        for (std::size_t k=threadIdx.x; k<w; k+=blockDim.x) dst[k] = src[k];
      }
    }
    void copy_spans(const CopySpan* spans, int nspans, cudaStream_t stream) {
      if (nspans <= 0) return;
      copy_spans_kernel<<<std::min(nspans, 65535), 256, 0, stream>>>
        (spans, nspans);
      gpu_check(cudaPeekAtLastError());
    }

    template<typename T> void
    add_entries(const std::vector<void*>& dst,
                const std::vector<std::int64_t>& ld,
                const std::vector<int>& k, const std::vector<int>& i,
                const std::vector<int>& q, const std::vector<T>& v,
                cudaStream_t stream) {
      const std::size_t n = v.size(), nd = dst.size();
      if (!n) return;
      using T_ = typename cuda_type<T>::value_type;
      auto al = [](std::size_t b) { return (b + 255) / 256 * 256; };
      const std::size_t bd = al(nd*sizeof(void*)), bl = al(nd*sizeof(std::int64_t)),
        bi = al(n*sizeof(int)), bv = al(n*sizeof(T));
      char* d = nullptr;
      gpu_check(cudaMallocAsync(reinterpret_cast<void**>(&d), bd + bl + 3*bi + bv, stream));
      gpu_check(cudaMemcpyAsync(d, dst.data(), nd*sizeof(void*), cudaMemcpyHostToDevice, stream));
      gpu_check(cudaMemcpyAsync(d + bd, ld.data(), nd*sizeof(std::int64_t), cudaMemcpyHostToDevice, stream));
      gpu_check(cudaMemcpyAsync(d + bd + bl, k.data(), n*sizeof(int), cudaMemcpyHostToDevice, stream));
      gpu_check(cudaMemcpyAsync(d + bd + bl + bi, i.data(), n*sizeof(int), cudaMemcpyHostToDevice, stream));
      gpu_check(cudaMemcpyAsync(d + bd + bl + 2*bi, q.data(), n*sizeof(int), cudaMemcpyHostToDevice, stream));
      gpu_check(cudaMemcpyAsync(d + bd + bl + 3*bi, v.data(), n*sizeof(T), cudaMemcpyHostToDevice, stream));
      add_entries_kernel<T_><<<(n + 255) / 256, 256, 0, stream>>>
        (reinterpret_cast<T_* const*>(d), reinterpret_cast<const std::int64_t*>(d + bd),
         reinterpret_cast<const int*>(d + bd + bl), reinterpret_cast<const int*>(d + bd + bl + bi),
         reinterpret_cast<const int*>(d + bd + bl + 2*bi), reinterpret_cast<const T_*>(d + bd + bl + 3*bi), n);
      gpu_check(cudaPeekAtLastError());
      gpu_check(cudaFreeAsync(d, stream));
      gpu_check(cudaStreamSynchronize(stream));
    }


    // explicit template instantiations
    template void cb_sketch(const float*, std::size_t, bool, const CBSketchItem*, const CBSketchTask*, int, float*, cudaStream_t);
    template void cb_sketch(const double*, std::size_t, bool, const CBSketchItem*, const CBSketchTask*, int, double*, cudaStream_t);
    template void cb_sketch(const std::complex<float>*, std::size_t, bool, const CBSketchItem*, const CBSketchTask*, int, std::complex<float>*, cudaStream_t);
    template void cb_sketch(const std::complex<double>*, std::size_t, bool, const CBSketchItem*, const CBSketchTask*, int, std::complex<double>*, cudaStream_t);
    template void chunk_absmax(const AbsMaxItem*, int, float*, cudaStream_t);
    template void chunk_absmax(const AbsMaxItem*, int, double*, cudaStream_t);
    template void cb_gather(const float*, std::size_t, const CBGatherItem*, const CBGatherTask*, int, float*, cudaStream_t);
    template void cb_gather(const double*, std::size_t, const CBGatherItem*, const CBGatherTask*, int, double*, cudaStream_t);
    template void cb_gather(const std::complex<float>*, std::size_t, const CBGatherItem*, const CBGatherTask*, int, std::complex<float>*, cudaStream_t);
    template void cb_gather(const std::complex<double>*, std::size_t, const CBGatherItem*, const CBGatherTask*, int, std::complex<double>*, cudaStream_t);
    template void add_entries(const std::vector<void*>&, const std::vector<std::int64_t>&, const std::vector<int>&, const std::vector<int>&, const std::vector<int>&, const std::vector<float>&, cudaStream_t);
    template void add_entries(const std::vector<void*>&, const std::vector<std::int64_t>&, const std::vector<int>&, const std::vector<int>&, const std::vector<int>&, const std::vector<double>&, cudaStream_t);
    template void add_entries(const std::vector<void*>&, const std::vector<std::int64_t>&, const std::vector<int>&, const std::vector<int>&, const std::vector<int>&, const std::vector<std::complex<float>>&, cudaStream_t);
    template void add_entries(const std::vector<void*>&, const std::vector<std::int64_t>&, const std::vector<int>&, const std::vector<int>&, const std::vector<int>&, const std::vector<std::complex<double>>&, cudaStream_t);

    template void assemble(unsigned int, AssembleData<float>*, AssembleData<float>*);
    template void assemble(unsigned int, AssembleData<double>*, AssembleData<double>*);
    template void assemble(unsigned int, AssembleData<std::complex<float>>*, AssembleData<std::complex<float>>*);
    template void assemble(unsigned int, AssembleData<std::complex<double>>*, AssembleData<std::complex<double>>*);

    template void extend_add_rhs(int, int, unsigned int, AssembleData<float>*, AssembleData<float>*);
    template void extend_add_rhs(int, int, unsigned int, AssembleData<double>*, AssembleData<double>*);
    template void extend_add_rhs(int, int, unsigned int, AssembleData<std::complex<float>>*, AssembleData<std::complex<float>>*);
    template void extend_add_rhs(int, int, unsigned int, AssembleData<std::complex<double>>*, AssembleData<std::complex<double>>*);

    template void extract_rhs(int, int, unsigned int, AssembleData<float>*, AssembleData<float>*);
    template void extract_rhs(int, int, unsigned int, AssembleData<double>*, AssembleData<double>*);
    template void extract_rhs(int, int, unsigned int, AssembleData<std::complex<float>>*, AssembleData<std::complex<float>>*);
    template void extract_rhs(int, int, unsigned int, AssembleData<std::complex<double>>*, AssembleData<std::complex<double>>*);


    template void factor_block_batch<float,8,float>(unsigned int, FrontData<float>*, bool, float, int*);
    template void factor_block_batch<double,8,double>(unsigned int, FrontData<double>*, bool, double, int*);
    template void factor_block_batch<std::complex<float>,8,float>(unsigned int, FrontData<std::complex<float>>*, bool, float, int*);
    template void factor_block_batch<std::complex<double>,8,double>(unsigned int, FrontData<std::complex<double>>*, bool, double, int*);

    template void factor_block_batch<float,16,float>(unsigned int, FrontData<float>*, bool, float, int*);
    template void factor_block_batch<double,16,double>(unsigned int, FrontData<double>*, bool, double, int*);
    template void factor_block_batch<std::complex<float>,16,float>(unsigned int, FrontData<std::complex<float>>*, bool, float, int*);
    template void factor_block_batch<std::complex<double>,16,double>(unsigned int, FrontData<std::complex<double>>*, bool, double, int*);

    template void factor_block_batch<float,24,float>(unsigned int, FrontData<float>*, bool, float, int*);
    template void factor_block_batch<double,24,double>(unsigned int, FrontData<double>*, bool, double, int*);
    template void factor_block_batch<std::complex<float>,24,float>(unsigned int, FrontData<std::complex<float>>*, bool, float, int*);
    template void factor_block_batch<std::complex<double>,24,double>(unsigned int, FrontData<std::complex<double>>*, bool, double, int*);

    template void factor_block_batch<float,32,float>(unsigned int, FrontData<float>*, bool, float, int*);
    template void factor_block_batch<double,32,double>(unsigned int, FrontData<double>*, bool, double, int*);
    template void factor_block_batch<std::complex<float>,32,float>(unsigned int, FrontData<std::complex<float>>*, bool, float, int*);
    template void factor_block_batch<std::complex<double>,32,double>(unsigned int, FrontData<std::complex<double>>*, bool, double, int*);

    long long replaced_pivots_spd();        // FrontGPUSPD.cu
    void reset_replaced_pivots_spd();       // FrontGPUSPD.cu

    long long replaced_pivots_lu() {
      unsigned long long h = 0;
      gpu_check(cudaMemcpyFromSymbol(&h, d_replaced_pivots, sizeof(h)));
      return static_cast<long long>(h);
    }
    void reset_replaced_pivots_lu() {
      unsigned long long z = 0;
      gpu_check(cudaMemcpyToSymbol(d_replaced_pivots, &z, sizeof(z)));
    }

    long long replaced_pivots() {
      return replaced_pivots_lu() + replaced_pivots_spd();
    }
    void reset_replaced_pivots() {
      reset_replaced_pivots_lu();
      reset_replaced_pivots_spd();
    }

    template void replace_pivots(int, float*, float, gpu::Stream*);
    template void replace_pivots(int, double*, double, gpu::Stream*);
    template void replace_pivots(int, std::complex<float>*, float, gpu::Stream*);
    template void replace_pivots(int, std::complex<double>*, double, gpu::Stream*);

    template void replace_pivots_vbatched(Handle&, int*, int, float**, int*, float, unsigned int);
    template void replace_pivots_vbatched(Handle&, int*, int, double**, int*, double, unsigned int);
    template void replace_pivots_vbatched(Handle&, int*, int, std::complex<float>**, int*, float, unsigned int);
    template void replace_pivots_vbatched(Handle&, int*, int, std::complex<double>**, int*, double, unsigned int);

  } // end namespace gpu
} // end namespace strumpack
