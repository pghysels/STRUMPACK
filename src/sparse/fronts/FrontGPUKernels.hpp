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
#ifndef FRONTAL_MATRIX_GPU_KERNELS_HPP
#define FRONTAL_MATRIX_GPU_KERNELS_HPP

#include <cstdint>
#include <vector>

#include "FrontGPUStructs.hpp"
#include "misc/Triplet.hpp"
#include "dense/GPUWrapper.hpp"

namespace strumpack {
  namespace gpu {

    template<typename T> void
    assemble(unsigned int, AssembleData<T>*, AssembleData<T>*);

    template<typename T> void
    assemble_symmetric(unsigned int, AssembleData<T>*, AssembleData<T>*);

    template<typename T, int NT=32,
             typename real_t = typename RealType<T>::value_type>
    void factor_block_batch(unsigned int, FrontData<T>*, bool, real_t, int*);

    template<typename T, int NT=32,
             typename real_t = typename RealType<T>::value_type>
    void factor_symmetric_block_batch(unsigned int count, FrontData<T>* dat,
                                      bool replace, real_t thresh, int* dinfo);

    template<typename T,
             typename real_t = typename RealType<T>::value_type>
    void replace_pivots(int, T*, real_t, gpu::Stream* = nullptr);

    /* How many pivots the device kernels floored, summed over both the LU and
     * the symmetric translation unit.  Defined by the CUDA backend only; the
     * one caller guards on STRUMPACK_USE_CUDA, so HIP and SYCL are unaffected. */
    long long replaced_pivots();
    void reset_replaced_pivots();

    template<typename T,
             typename real_t = typename RealType<T>::value_type>
    void replace_pivots_vbatched(Handle& handle, int* dn, int max_n,
                                 T** dA, int* lddA, real_t thresh,
                                 unsigned int batchCount);

    template<typename T> void
    extend_add_rhs(int, int, unsigned int, AssembleData<T>*, AssembleData<T>*);

    template<typename T> void
    extract_rhs(int, int, unsigned int, AssembleData<T>*, AssembleData<T>*);

#if defined(STRUMPACK_USE_CUDA)
  } // end namespace gpu
} // end namespace strumpack
#include <cuda_runtime.h>
namespace strumpack {
  namespace gpu {
    /**
     * A contribution block CB (ld columns apart) left on the device for
     * an H2 parent, read there (FrontGPU::sketch_device_CB,
     * FrontGPU::extract_CB_sub_matrix_blocks).
     *
     * cb_sketch: item q's output (d x ny, column major, at out + off) is
     * out(j, y) = sum_e wval[e] CB(widx[witem[e]], yidx[y]), e from
     * wptr[j] to wptr[j+1] (W's entries by their row j of the sketch),
     * or with transposed CB(yidx[y], widx[witem[e]]).  A task is a
     * range y0 to y1 of an item's columns.  With dst the item's output
     * is added into dst(j, dcols[y]) instead (column major, leading
     * dimension dld): an H2 parent's sketch kept on the device.
     */
    struct CBSketchItem {
      int d, ny;
      const int *yidx, *widx, *wptr, *witem;
      const double* wval;
      std::size_t off;
      void* dst = nullptr;
      std::int64_t dld = 0;
      const int* dcols = nullptr;
    };
    struct CBSketchTask { int item, y0, y1; };
    template<typename T> void
    cb_sketch(const T* CB, std::size_t ld, bool transposed,
              const CBSketchItem* items, const CBSketchTask* tasks,
              int ntasks, T* out, cudaStream_t stream);
    /**
     * cb_gather: item q's output (m x n at out + off) is CB(ri[i],
     * cj[j]); a task is a range j0 to j1 of an item's columns.  With dst
     * it is added into dst(drows[i], dcols[j]) instead (leading dimension
     * dld): an H2 parent's block kept on the device.
     */
    struct CBGatherItem {
      int m;
      const int *ri, *cj;
      std::size_t off;
      void* dst = nullptr;
      std::int64_t dld = 0;
      const int *drows = nullptr, *dcols = nullptr;
    };
    struct CBGatherTask { int item, j0, j1; };
    template<typename T> void
    cb_gather(const T* CB, std::size_t ld, const CBGatherItem* items,
              const CBGatherTask* tasks, int ntasks, T* out,
              cudaStream_t stream);
    /**
     * add_entries: dst[k[e]](i[e], q[e]) += v[e] (column major, leading
     * dimension ld[k[e]]; host lists, uploaded here, atomic adds), on
     * stream and complete on return: the host's part of an H2 parent's
     * sketch kept on the device.
     */
    template<typename T> void
    add_entries(const std::vector<void*>& dst,
                const std::vector<std::int64_t>& ld,
                const std::vector<int>& k, const std::vector<int>& i,
                const std::vector<int>& q, const std::vector<T>& v,
                cudaStream_t stream);
    /**
     * chunk_absmax: out[i] = the largest |entry| of the n[i] reals at
     * p[i], for every item (device arrays), on stream: the step of the
     * dense fronts' Bitcomp compression is set from them.
     */
    struct AbsMaxItem { const void* p; std::size_t n; };
    template<typename real_t> void
    chunk_absmax(const AbsMaxItem* items, int nitems, real_t* out,
                 cudaStream_t stream);
    /**
     * copy_spans: the bytes of every span from src to dst (device
     * arrays; 4-byte aligned, multiples of 4), on stream: compressed
     * chunks packed, F11 blocks gathered.
     */
    struct CopySpan { const char* src; char* dst; std::size_t bytes; };
    void copy_spans(const CopySpan* spans, int nspans, cudaStream_t stream);
#endif

  } // end namespace gpu
} // end namespace strumpack

#endif // FRONTAL_MATRIX_GPU_KERNELS_HPP
