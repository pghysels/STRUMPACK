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
#ifndef FRONT_FACTORY_HPP
#define FRONT_FACTORY_HPP

#include <array>
#include <stdexcept>

#include "StrumpackConfig.hpp"
#if defined(STRUMPACK_USE_MPI)
#include "misc/MPIWrapper.hpp"
#endif
#include "StrumpackOptions.hpp"


namespace strumpack {

  struct FrontCounter {
    int dense, HSS, BLR, HODLR, lossy;
    FrontCounter() : dense(0), HSS(0), BLR(0), HODLR(0), lossy(0) {}
    FrontCounter(int* c) :
      dense(c[0]), HSS(c[1]), BLR(c[2]), HODLR(c[3]), lossy(c[4]) {}
#if defined(STRUMPACK_USE_MPI)
    FrontCounter reduce(const MPIComm& comm) const {
      std::array<int,5> w = {dense, HSS, BLR, HODLR, lossy};
      comm.reduce(w.data(), w.size(), MPI_SUM);
      return FrontCounter(w.data());
    }
#endif
  };

  /**
   * Whether the dense fronts are factored on the GPU.  Without
   * compression or with BLR: when the solver uses the GPU.  In a HODLR
   * or H2 solve: exactly when the compressed fronts are (--hodlr_use_gpu
   * or --h2_use_gpu), so that a GPU factorization has no half left on
   * the CPU, and a CPU one none on the GPU.  The compressed parents read
   * the dense fronts' contribution blocks on the host (FrontGPU keeps
   * its subtree root's there), and the two kinds of front never hold the
   * device at the same time.
   */
  template<typename scalar_t> bool is_GPU
  (const SPOptions<scalar_t>& opts) {
    if (opts.compression() == CompressionType::HODLR ||
        opts.compression() == CompressionType::H2) {
      const int bpack_gpu = opts.compression() == CompressionType::H2 ?
        opts.H2_options().use_gpu() : opts.HODLR_options().use_gpu();
      if (bpack_gpu <= 0) return false;
#if defined(STRUMPACK_USE_CUDA)
      if (opts.use_gpu()) return true;
#endif
      throw std::invalid_argument
        ("--hodlr_use_gpu/--h2_use_gpu put the compressed fronts on the "
         "GPU, and the dense fronts go with them: that needs STRUMPACK "
         "configured with STRUMPACK_USE_CUDA=ON, and no --sp_disable_gpu");
    }
#if defined(STRUMPACK_USE_GPU)
    return opts.use_gpu() &&
      (opts.compression() == CompressionType::NONE ||
       opts.compression() == CompressionType::BLR);
#else
    return false;
#endif
  }

    template<typename scalar_t> bool is_symmetric
            (const SPOptions<scalar_t>& opts) {
#if defined(STRUMPACK_USE_CUDA) || defined(STRUMPACK_USE_HIP) || defined(STRUMPACK_USE_SYCL)
        return opts.use_symmetric() && opts.compression() == CompressionType::NONE;
#endif
        return false;
    }

    template<typename scalar_t> bool is_positive_definite
            (const SPOptions<scalar_t>& opts) {
#if defined(STRUMPACK_USE_CUDA) || defined(STRUMPACK_USE_HIP) || defined(STRUMPACK_USE_SYCL)
        return opts.use_positive_definite();
#endif
        return false;
    }

  template<typename scalar_t> bool is_HSS
  (int dsep, int dupd, const SPOptions<scalar_t>& opts) {
    return opts.compression() == CompressionType::HSS &&
      (dsep >= opts.compression_min_sep_size() ||
       dsep + dupd >= opts.compression_min_front_size());
  }

  template<typename scalar_t> bool is_BLR
  (int dsep, int dupd, const SPOptions<scalar_t>& opts, int l=0) {
    return (opts.compression() == CompressionType::BLR ||
            opts.compression() == CompressionType::BLR_HODLR ||
            opts.compression() == CompressionType::ZFP_BLR_HODLR) &&
      (dsep >= opts.compression_min_sep_size(l) ||
       dsep + dupd >= opts.compression_min_front_size(l));
  }

  // An H2 front is a FrontHODLR whose blocks are built with ButterflyPACK's
  // format 7 (BPACKOptions::set_format): the front scheme is the same, only
  // F11 and F22 change format.
  template<typename scalar_t> bool is_H2
  (const SPOptions<scalar_t>& opts) {
#if defined(STRUMPACK_USE_BPACK)
    return opts.compression() == CompressionType::H2;
#else
    return false;
#endif
  }

  template<typename scalar_t> bool is_HODLR
  (int dsep, int dupd, const SPOptions<scalar_t>& opts, int l=0) {
#if defined(STRUMPACK_USE_BPACK)
    return (opts.compression() == CompressionType::HODLR ||
            opts.compression() == CompressionType::H2 ||
            opts.compression() == CompressionType::BLR_HODLR ||
            opts.compression() == CompressionType::ZFP_BLR_HODLR) &&
      (dsep >= opts.compression_min_sep_size(l) ||
       dsep + dupd >= opts.compression_min_front_size(l));
#else
    return false;
#endif
  }

  template<typename scalar_t> bool is_lossy
  (int dsep, int dupd, const SPOptions<scalar_t>& opts, int l=0) {
    return lossy_codec_available(opts.lossy_codec()) &&
      (opts.compression() == CompressionType::LOSSY ||
       opts.compression() == CompressionType::LOSSLESS ||
       opts.compression() == CompressionType::ZFP_BLR_HODLR) &&
      (dsep >= opts.compression_min_sep_size(l) ||
       dsep + dupd >= opts.compression_min_front_size(l));
  }

  template<typename scalar_t> bool is_compressed
  (int dsep, int dupd, const SPOptions<scalar_t>& opts) {
    return opts.compression() != CompressionType::NONE &&
      (is_HSS(dsep, dupd, opts) ||
       is_BLR(dsep, dupd, opts, 1) ||
       is_HODLR(dsep, dupd, opts) ||
       is_lossy(dsep, dupd, opts, 2));
  }

  /*
   * The fronts that seed the closure (compressed_closure): their parent,
   * and every ancestor, must be compressed too. In the BLR/HODLR hybrids
   * only the HODLR fronts do, so a HODLR front never has a BLR (or dense)
   * parent, while BLR and lossy fronts, whose contribution blocks a dense
   * or BLR parent can read, leave the choice to the size gates. A forced
   * front in a hybrid becomes HODLR (create_frontal_matrix).
   */
  template<typename scalar_t> bool forces_compressed_parent
  (int dsep, int dupd, const SPOptions<scalar_t>& opts) {
    switch (opts.compression()) {
    case CompressionType::BLR_HODLR:
    case CompressionType::ZFP_BLR_HODLR:
      return is_HODLR(dsep, dupd, opts, 0);
    default:
      return is_compressed(dsep, dupd, opts);
    }
  }

  /*
   * Whether the tree builders must enforce "a compressed front's parent is
   * compressed too" (EliminationTree.cpp's compressed_closure).  Not with
   * no compression, and not with right-looking BLR (the default BLR
   * algorithm): it keeps the contribution block dense, so a dense parent
   * reads it as is.  The other BLR algorithms, e.g. left-looking, do not.
   */
  template<typename scalar_t> bool needs_compressed_closure
  (const SPOptions<scalar_t>& opts) {
    if (opts.compression() == CompressionType::NONE) return false;
    if (opts.compression() == CompressionType::BLR &&
        opts.BLR_options().BLR_factor_algorithm() ==
        BLR::BLRFactorAlgorithm::RL) return false;
    return true;
  }

  // forward definition
  template<typename scalar_t,typename integer_t> class Front;
  template<typename scalar_t,typename integer_t> class FrontMPI;

  template<typename scalar_t, typename integer_t>
  std::unique_ptr<Front<scalar_t,integer_t>> create_frontal_matrix
  (const SPOptions<scalar_t>& opts, integer_t s, integer_t sbegin,
   integer_t send, std::vector<integer_t>& upd,
   int level, FrontCounter& fc, bool root=true,
   bool force_compress=false);


#if defined(STRUMPACK_USE_MPI)
  template<typename scalar_t, typename integer_t>
  std::unique_ptr<FrontMPI<scalar_t,integer_t>> create_frontal_matrix
  (const SPOptions<scalar_t>& opts, integer_t s,
   integer_t sbegin, integer_t send, std::vector<integer_t>& upd,
   int level, FrontCounter& fc, const MPIComm& comm, int P, bool root,
   bool force_compress=false);
#endif

} // end namespace strumpack

#endif // FRONT_FACTORY_HPP
