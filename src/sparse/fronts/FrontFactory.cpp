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
#include <atomic>
#include <iostream>
#include <algorithm>

#include "FrontFactory.hpp"

#include "sparse/CSRGraph.hpp"
#include "FrontDense.hpp"
#include "FrontHSS.hpp"
#include "FrontBLR.hpp"
#if defined(STRUMPACK_USE_BPACK)
#include "FrontHODLR.hpp"
#include "FrontH2Only.hpp"
#endif
#if defined(STRUMPACK_USE_MPI)
#include "FrontDenseMPI.hpp"
#include "FrontHSSMPI.hpp"
#include "FrontBLRMPI.hpp"
#if defined(STRUMPACK_USE_BPACK)
#include "FrontHODLRMPI.hpp"
#include "FrontH2OnlyMPI.hpp"
#endif
#endif
#if defined(STRUMPACK_USE_MAGMA)
#include "FrontMAGMA.hpp"
#endif
#if defined(STRUMPACK_USE_GPU)
#include "FrontGPU.hpp"
#endif
#if defined(STRUMPACK_USE_CUDA)
#include "FrontGPUSPD.hpp"
#endif
#include "FrontLossy.hpp"

namespace strumpack {

  template<typename scalar_t, typename integer_t>
  std::unique_ptr<Front<scalar_t,integer_t>> create_frontal_matrix
  (const SPOptions<scalar_t>& opts, integer_t s, integer_t sbegin,
   integer_t send, std::vector<integer_t>& upd,
   int level, FrontCounter& fc, bool root, bool force_compress) {
    auto dsep = send - sbegin;
    auto dupd = upd.size();
    /*
     * force_compress carries the invariant "a compressed front's parent is
     * compressed too" (EliminationTree.cpp::compressed_closure).  It applies
     * to a dim_sep==0 front as well: that front eliminates nothing, so it is
     * compressed but NOT factored and its H2 serves as its contribution
     * block in full (BPACKMatrix::set_cb_whole) -- which is the whole point,
     * since the padding nodes in a separator tree are exactly the dense
     * parents the invariant exists to remove.
     *
     * Report the fronts this actually changes, capped.  A forced front is by
     * definition one the size gate declined, so it is where anything new can
     * go wrong, and knowing its dsep/dupd is the difference between a fix
     * and a guess.
     */
    if (opts.verbose() && force_compress &&
        opts.compression() != CompressionType::NONE &&
        !is_compressed(int(dsep), int(dupd), opts)) {
      static std::atomic<int> said{0};
      if (said.fetch_add(1) < 12)
        std::cout << "[forced] compressing a front the size gate declined:"
                  << " dsep= " << dsep << " dupd= " << dupd
                  << " level= " << level
                  << (dsep == 0 ? "  (cb_whole: eliminates nothing)" : "")
                  << std::endl;
    }
    std::unique_ptr<Front<scalar_t,integer_t>> front;
    switch (opts.compression()) {
    case CompressionType::NONE: {
      // see below
    } break;
    case CompressionType::HSS: {
      if (force_compress || is_HSS(dsep, dupd, opts)) {
        front = std::make_unique<FrontHSS<scalar_t,integer_t>>
          (s, sbegin, send, upd);
        if (root) fc.HSS++;
      }
    } break;
    case CompressionType::BLR: {
      if (force_compress || is_BLR(dsep, dupd, opts)) {
        front = std::make_unique<FrontBLR<scalar_t,integer_t>>
          (s, sbegin, send, upd);
        if (root) fc.BLR++;
      }
    } break;
    case CompressionType::H2:
    case CompressionType::HODLR: {
#if defined(STRUMPACK_USE_BPACK)
      if (force_compress || is_HODLR(dsep, dupd, opts)) {
        // --sp_compression h2 carries two schemes: --h2_only 1 holds the
        // whole front as one partially factored H2 (no butterfly blocks),
        // anything else keeps the H2 F11 with butterfly F12/F21 and a
        // compression-only F22.
        if (opts.compression() == CompressionType::H2 &&
            opts.H2_options().h2_only())
          front = std::make_unique<FrontH2Only<scalar_t,integer_t>>
            (s, sbegin, send, upd);
        else
          front = std::make_unique<FrontHODLR<scalar_t,integer_t>>
            (s, sbegin, send, upd);
        if (root) fc.HODLR++;
      }
#endif
    } break;
    case CompressionType::BLR_HODLR: {
#if defined(STRUMPACK_USE_BPACK)
      if (force_compress || is_HODLR(dsep, dupd, opts, 0)) {
        front = std::make_unique<FrontHODLR<scalar_t,integer_t>>
          (s, sbegin, send, upd);
        if (root) fc.HODLR++;
      }
#endif
      if (!front && is_BLR(dsep, dupd, opts, 1)) {
        front = std::make_unique<FrontBLR<scalar_t,integer_t>>
          (s, sbegin, send, upd);
        if (root) fc.BLR++;
      }
    } break;
    case CompressionType::ZFP_BLR_HODLR: {
      /* A hybrid picks per front by size, so force_compress belongs on the
       * LAST branch, not the first.  On the first it decides every front the
       * closure marks, and the closure marks nearly all of them: it seeds
       * from is_compressed, which ORs in is_lossy, whose threshold defaults
       * to 8 separator points.  The scheme then collapsed to HODLR
       * everywhere -- 60,156 HODLR fronts, 0 BLR, 0 ZFP on 100^3, and SIGFPE
       * on every rank from the tiny ones.  Here the size gates choose, and a
       * forced front no gate claims becomes lossy, which still honours the
       * invariant that a compressed front's parent is compressed and is the
       * cheapest way to honour it.  (The upstream tree carries no
       * force_compress on this branch at all.)
       */
#if defined(STRUMPACK_USE_BPACK)
      if (is_HODLR(dsep, dupd, opts, 0)) {
        front = std::make_unique<FrontHODLR<scalar_t,integer_t>>
          (s, sbegin, send, upd);
        if (root) fc.HODLR++;
      }
#endif
      if (!front && is_BLR(dsep, dupd, opts, 1)) {
        front.reset
          (new FrontBLR<scalar_t,integer_t>(s, sbegin, send, upd));
        if (root) fc.BLR++;
      }
      if (!front && lossy_codec_available(opts.lossy_codec()) &&
          (force_compress || is_lossy(dsep, dupd, opts, 2))) {
        front = std::make_unique<FrontLossy<scalar_t,integer_t>>
          (s, sbegin, send, upd);
        if (root) fc.lossy++;
      }
    } break;
    case CompressionType::LOSSLESS:
    case CompressionType::LOSSY: {
      if (lossy_codec_available(opts.lossy_codec()) &&
          (force_compress || is_lossy(dsep, dupd, opts))) {
        front = std::make_unique<FrontLossy<scalar_t,integer_t>>
          (s, sbegin, send, upd);
        if (root) fc.lossy++;
      }
    } break;
    };
    if (front) return front;
    if (is_GPU(opts)) {
#if defined(STRUMPACK_USE_GPU)
      // A HODLR or H2 parent reads a dense child's contribution block
      // on the host, by entries and by products, which FrontGPU serves;
      // FrontMAGMA and FrontGPUSPD do not.
      if (opts.compression() == CompressionType::HODLR ||
          opts.compression() == CompressionType::H2)
        front = std::make_unique<FrontGPU<scalar_t,integer_t>>
          (s, sbegin, send, upd);
      else
#endif
#if defined(STRUMPACK_USE_CUDA)
      if (is_symmetric(opts) && is_positive_definite(opts))
        front = std::make_unique<FrontGPUSPD<scalar_t,integer_t>>
          (s, sbegin, send, upd);
      else
#endif
        {
#if defined(STRUMPACK_USE_MAGMA)
        front = std::make_unique<FrontMAGMA<scalar_t,integer_t>>
          (s, sbegin, send, upd);
#elif defined(STRUMPACK_USE_GPU)
      front = std::make_unique<FrontGPU<scalar_t,integer_t>>
        (s, sbegin, send, upd);
#endif
        }
      if (root && front) fc.dense++;
    }
    if (front) return front;
    // the dense fronts below HODLR and H2 ones, with their factors
    // stored compressed by Bitcomp (--h2_compress_factors); on the GPU
    // FrontGPU compresses them itself
    if ((opts.compression() == CompressionType::HODLR ||
         opts.compression() == CompressionType::H2) &&
        bitcomp_tolerance(opts, level) > 0)
      front = std::make_unique<FrontLossy<scalar_t,integer_t>>
        (s, sbegin, send, upd);
    else
      // fallback in case support for cublas/zfp/hodlr is missing
      front = std::make_unique<FrontDense<scalar_t,integer_t>>
        (s, sbegin, send, upd);
    if (root) fc.dense++;
    return front;
  }


  // explicit template instantiations
  template std::unique_ptr<Front<float,int>>
  create_frontal_matrix(const SPOptions<float>& opts, int s, int sbegin, int send,
                        std::vector<int>& upd, int level, FrontCounter& fc, bool root, bool force_compress);
  template std::unique_ptr<Front<double,int>>
  create_frontal_matrix(const SPOptions<double>& opts, int s, int sbegin, int send,
                        std::vector<int>& upd, int level, FrontCounter& fc, bool root, bool force_compress);
  template std::unique_ptr<Front<std::complex<float>,int>>
  create_frontal_matrix(const SPOptions<std::complex<float>>& opts, int s, int sbegin, int send,
                        std::vector<int>& upd, int level, FrontCounter& fc, bool root, bool force_compress);
  template std::unique_ptr<Front<std::complex<double>,int>>
  create_frontal_matrix(const SPOptions<std::complex<double>>& opts, int s, int sbegin, int send,
                        std::vector<int>& upd, int level, FrontCounter& fc, bool root, bool force_compress);

  template std::unique_ptr<Front<float,long int>>
  create_frontal_matrix(const SPOptions<float>& opts, long int s, long int sbegin,
                        long int send, std::vector<long int>& upd,
                        int level, FrontCounter& fc, bool root, bool force_compress);
  template std::unique_ptr<Front<double,long int>>
  create_frontal_matrix(const SPOptions<double>& opts, long int s, long int sbegin,
                        long int send, std::vector<long int>& upd,
                        int level, FrontCounter& fc, bool root, bool force_compress);
  template std::unique_ptr<Front<std::complex<float>,long int>>
  create_frontal_matrix(const SPOptions<std::complex<float>>& opts, long int s,
                        long int sbegin, long int send, std::vector<long int>& upd,
                        int level, FrontCounter& fc, bool root, bool force_compress);
  template std::unique_ptr<Front<std::complex<double>,long int>>
  create_frontal_matrix(const SPOptions<std::complex<double>>& opts, long int s,
                        long int sbegin, long int send, std::vector<long int>& upd,
                        int level, FrontCounter& fc, bool root, bool force_compress);

  template std::unique_ptr<Front<float,long long int>>
  create_frontal_matrix(const SPOptions<float>& opts, long long int s, long long int sbegin,
                        long long int send, std::vector<long long int>& upd,
                        int level, FrontCounter& fc, bool root, bool force_compress);
  template std::unique_ptr<Front<double,long long int>>
  create_frontal_matrix(const SPOptions<double>& opts, long long int s, long long int sbegin,
                        long long int send, std::vector<long long int>& upd,
                        int level, FrontCounter& fc, bool root, bool force_compress);
  template std::unique_ptr<Front<std::complex<float>,long long int>>
  create_frontal_matrix(const SPOptions<std::complex<float>>& opts, long long int s,
                        long long int sbegin, long long int send, std::vector<long long int>& upd,
                        int level, FrontCounter& fc, bool root, bool force_compress);
  template std::unique_ptr<Front<std::complex<double>,long long int>>
  create_frontal_matrix(const SPOptions<std::complex<double>>& opts, long long int s,
                        long long int sbegin, long long int send, std::vector<long long int>& upd,
                        int level, FrontCounter& fc, bool root, bool force_compress);


#if defined(STRUMPACK_USE_MPI)
  template<typename scalar_t, typename integer_t>
  std::unique_ptr<FrontMPI<scalar_t,integer_t>> create_frontal_matrix
  (const SPOptions<scalar_t>& opts, integer_t s,
   integer_t sbegin, integer_t send, std::vector<integer_t>& upd,
   int level, FrontCounter& fc, const MPIComm& comm, int P, bool root,
   bool force_compress) {
    auto dsep = send - sbegin;
    auto dupd = upd.size();
    /*
     * force_compress carries the invariant "a compressed front's parent is
     * compressed too" (EliminationTree.cpp::compressed_closure).  It applies
     * to a dim_sep==0 front as well: that front eliminates nothing, so it is
     * compressed but NOT factored and its H2 serves as its contribution
     * block in full (BPACKMatrix::set_cb_whole) -- which is the whole point,
     * since the padding nodes in a separator tree are exactly the dense
     * parents the invariant exists to remove.
     *
     * Report the fronts this actually changes, capped.  A forced front is by
     * definition one the size gate declined, so it is where anything new can
     * go wrong, and knowing its dsep/dupd is the difference between a fix
     * and a guess.
     */
    if (opts.verbose() && force_compress &&
        opts.compression() != CompressionType::NONE &&
        !is_compressed(int(dsep), int(dupd), opts)) {
      static std::atomic<int> said{0};
      if (said.fetch_add(1) < 12)
        std::cout << "[forced] compressing a front the size gate declined:"
                  << " dsep= " << dsep << " dupd= " << dupd
                  << " level= " << level
                  << (dsep == 0 ? "  (cb_whole: eliminates nothing)" : "")
                  << std::endl;
    }
    std::unique_ptr<FrontMPI<scalar_t,integer_t>> front;
    switch (opts.compression()) {
    case CompressionType::HSS: {
      if (force_compress || is_HSS(dsep, dupd, opts)) {
        front = std::make_unique<FrontHSSMPI<scalar_t,integer_t>>
          (s, sbegin, send, upd, comm, P);
        if (root) fc.HSS++;
      }
    } break;
    case CompressionType::BLR: {
      if (force_compress || is_BLR(dsep, dupd, opts)) {
        front = std::make_unique<FrontBLRMPI<scalar_t,integer_t>>
          (s, sbegin, send, upd, comm, P, opts.BLR_options().leaf_size());
        if (root) fc.BLR++;
      }
    } break;
    case CompressionType::H2:
    case CompressionType::HODLR: {
#if defined(STRUMPACK_USE_BPACK)
      if (force_compress || is_HODLR(dsep, dupd, opts)) {
        // the two schemes --sp_compression h2 carries, as in the
        // sequential factory above
        if (opts.compression() == CompressionType::H2 &&
            opts.H2_options().h2_only())
          front = std::make_unique<FrontH2OnlyMPI<scalar_t,integer_t>>
            (s, sbegin, send, upd, comm, P);
        else {
          auto f = std::make_unique<FrontHODLRMPI<scalar_t,integer_t>>
            (s, sbegin, send, upd, comm, P);
          // (its F22 an H2, as FrontHODLRMPI::construct_hierarchy builds it)
          f->set_H2_F22(opts.compression() == CompressionType::H2 &&
                        opts.H2_options().compression_algorithm() ==
                        bpack::CompressionAlgorithm::ELEMENT_EXTRACTION);
          front = std::move(f);
        }
        if (root) fc.HODLR++;
      }
#endif
    } break;
    case CompressionType::BLR_HODLR: {
#if defined(STRUMPACK_USE_BPACK)
      if (force_compress || is_HODLR(dsep, dupd, opts, 0)) {
        front = std::make_unique<FrontHODLRMPI<scalar_t,integer_t>>
          (s, sbegin, send, upd, comm, P);
        if (root) fc.HODLR++;
      }
#endif
      if (!front && is_BLR(dsep, dupd, opts, 1)) {
        front = std::make_unique<FrontBLRMPI<scalar_t,integer_t>>
          (s, sbegin, send, upd, comm, P, opts.BLR_options().leaf_size());
        if (root) fc.BLR++;
      }
    } break;
    case CompressionType::ZFP_BLR_HODLR: {
      /* Same as the sequential hybrid above: the size gates choose, and
       * force_compress does not pin every marked front to HODLR.  There is
       * no lossy branch here because a distributed lossy front is a
       * FrontDenseMPI that compresses its own factors, which is what a
       * forced front falls through to below.
       */
#if defined(STRUMPACK_USE_BPACK)
      if (is_HODLR(dsep, dupd, opts, 0)) {
        front = std::make_unique<FrontHODLRMPI<scalar_t,integer_t>>
          (s, sbegin, send, upd, comm, P);
        if (root) fc.HODLR++;
      }
#endif
      if (!front && is_BLR(dsep, dupd, opts, 1)) {
        front = std::make_unique<FrontBLRMPI<scalar_t,integer_t>>
          (s, sbegin, send, upd, comm, P, opts.BLR_options().leaf_size());
        if (root) fc.BLR++;
      }
    } break;
    case CompressionType::LOSSY: // handled in DenseMPI
    case CompressionType::LOSSLESS: // handled in DenseMPI
    case CompressionType::NONE: break;
    };
    // (NONE, LOSSLESS, LOSSY or not compiled with HODLR)
    if (!front) {
      front = std::make_unique<FrontDenseMPI<scalar_t,integer_t>>
        (s, sbegin, send, upd, comm, P);
      if (root) fc.dense++;
    }
    return front;
  }

  template std::unique_ptr<FrontMPI<float,int>>
  create_frontal_matrix(const SPOptions<float>& opts, int s, int sbegin, int send,
                        std::vector<int>& upd, int level, FrontCounter& fc,
                        const MPIComm& comm, int P, bool root, bool force_compress);
  template std::unique_ptr<FrontMPI<double,int>>
  create_frontal_matrix(const SPOptions<double>& opts, int s, int sbegin, int send,
                        std::vector<int>& upd, int level, FrontCounter& fc,
                        const MPIComm& comm, int P, bool root, bool force_compress);
  template std::unique_ptr<FrontMPI<std::complex<float>,int>>
  create_frontal_matrix(const SPOptions<std::complex<float>>& opts, int s, int sbegin, int send,
                        std::vector<int>& upd, int level, FrontCounter& fc,
                        const MPIComm& comm, int P, bool root, bool force_compress);
  template std::unique_ptr<FrontMPI<std::complex<double>,int>>
  create_frontal_matrix(const SPOptions<std::complex<double>>& opts, int s, int sbegin, int send,
                        std::vector<int>& upd, int level, FrontCounter& fc,
                        const MPIComm& comm, int P, bool root, bool force_compress);

  template std::unique_ptr<FrontMPI<float,long int>>
  create_frontal_matrix(const SPOptions<float>& opts, long int s, long int sbegin,
                        long int send, std::vector<long int>& upd, int level,
                        FrontCounter& fc, const MPIComm& comm, int P, bool root, bool force_compress);
  template std::unique_ptr<FrontMPI<double,long int>>
  create_frontal_matrix(const SPOptions<double>& opts, long int s, long int sbegin,
                        long int send, std::vector<long int>& upd, int level,
                        FrontCounter& fc, const MPIComm& comm, int P, bool root, bool force_compress);
  template std::unique_ptr<FrontMPI<std::complex<float>,long int>>
  create_frontal_matrix(const SPOptions<std::complex<float>>& opts, long int s,
                        long int sbegin, long int send, std::vector<long int>& upd,
                        int level, FrontCounter& fc, const MPIComm& comm, int P, bool root, bool force_compress);
  template std::unique_ptr<FrontMPI<std::complex<double>,long int>>
  create_frontal_matrix(const SPOptions<std::complex<double>>& opts, long int s,
                        long int sbegin, long int send, std::vector<long int>& upd,
                        int level, FrontCounter& fc, const MPIComm& comm, int P, bool root, bool force_compress);

  template std::unique_ptr<FrontMPI<float,long long int>>
  create_frontal_matrix(const SPOptions<float>& opts, long long int s, long long int sbegin,
                        long long int send, std::vector<long long int>& upd,
                        int level, FrontCounter& fc, const MPIComm& comm, int P, bool root, bool force_compress);
  template std::unique_ptr<FrontMPI<double,long long int>>
  create_frontal_matrix(const SPOptions<double>& opts, long long int s, long long int sbegin,
                        long long int send, std::vector<long long int>& upd,
                        int level, FrontCounter& fc, const MPIComm& comm, int P, bool root, bool force_compress);
  template std::unique_ptr<FrontMPI<std::complex<float>,long long int>>
  create_frontal_matrix(const SPOptions<std::complex<float>>& opts, long long int s,
                        long long int sbegin, long long int send, std::vector<long long int>& upd,
                        int level, FrontCounter& fc, const MPIComm& comm, int P, bool root, bool force_compress);
  template std::unique_ptr<FrontMPI<std::complex<double>,long long int>>
  create_frontal_matrix(const SPOptions<std::complex<double>>& opts, long long int s,
                        long long int sbegin, long long int send, std::vector<long long int>& upd,
                        int level, FrontCounter& fc, const MPIComm& comm, int P, bool root, bool force_compress);

#endif

} // end namespace strumpack
