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
 */
/**
 * \file BPACKOptions.hpp
 * \brief Contains the class holding ButterflyPACK matrix options, for
 * both the HODLR/HODBF and the H2 flavour.
 */
#ifndef BPACK_OPTIONS_HPP
#define BPACK_OPTIONS_HPP

#include "clustering/Clustering.hpp"
#include "structured/StructuredOptions.hpp"

namespace strumpack {

  namespace bpack {

    /**
     * Get the default relative HODLR compression tolerance (this is
     * for double precision, might be overloaded depending on floating
     * point precision). This can be changed using the BPACKOptions
     * object. Tuning this parameter (in the BPACKOptions object) is
     * crucial for performance of the HODLR algorithms.
     */
    template<typename real_t> inline real_t default_HODLR_rel_tol() {
      return real_t(1e-4);
    }
    /**
     * Get the default absolute HODLR compression tolerance (this is
     * for double precision, might be overloaded for single
     * precision). This can be changed using the BPACKOptions object.
     */
    template<typename real_t> inline real_t default_HODLR_abs_tol() {
      return real_t(1e-10);
    }

    /**
     * Get the default relative HODLR compression tolerance for single
     * precision computations. This can be changed using the
     * BPACKOptions object. Tuning this parameter (in the
     * BPACKOptions<float> object) is crucial for performance of the
     * HODLR algorithms.
     */
    template<> inline float default_HODLR_rel_tol() {
      return 1e-2;
    }
    /**
     * Get the default absolute HODLR compression tolerance for single
     * precision computations. This can be changed using the
     * BPACKOptions object.
     */
    template<> inline float default_HODLR_abs_tol() {
      return 1e-5;
    }

    /**
     * Enumeration of possible compressions, through randomized
     * sampling or via element extraction.
     * \ingroup Enumerations
     */
    enum class CompressionAlgorithm {
      RANDOM_SAMPLING,     /*!< Random sampling. */
      ELEMENT_EXTRACTION   /*!< Element extraction. */
    };

    /**
     * Return a string with the name of the compression algorithm.
     * \param a type of the compression algorihtm
     * \return name, string with a short description
     */
    std::string get_name(CompressionAlgorithm a);

    /**
     * Return a CompressionAlgorithm enum based on the input string.
     *
     * \param c String, possible values are 'natural', '2means',
     * 'kdtree', 'pca' and 'cobble'. This is case sensitive.
     */
    CompressionAlgorithm get_compression_algorithm(const std::string& c);



    /**
     * \class BPACKOptions
     * \brief Class containing several options for the ButterflyPACK code
     * and data-structures
     *
     * \tparam scalar_t scalar type, can be float, double,
     * std::complex<float> or std::complex<double>. This is used here
     * mainly because tolerances might depend on the precision.
     */
    template<typename scalar_t> class BPACKOptions
      : public structured::StructuredOptions<scalar_t> {

    public:
      /**
       * real_t is the real type corresponding to the (possibly
       * complex) scalar_t template parameter
       */
      using real_t = typename RealType<scalar_t>::value_type;

      /**
       * Default constructor, sets all options to their default
       * values.
       */
      BPACKOptions() :
        structured::StructuredOptions<scalar_t>(structured::Type::HODLR) {
        set_defaults();
      }

      /**
       * Construct the options of a ButterflyPACK matrix of the given
       * format: 1 for HODLR/HODBF, 7 for H2.  The format decides which
       * command line family this object parses and prints --
       * \c --hodlr_* or \c --h2_* -- and which defaults it starts
       * from, so the sparse solver can hold one of each.
       *
       * \see set_format, use_h2
       */
      explicit BPACKOptions(int format) :
        structured::StructuredOptions<scalar_t>(structured::Type::HODLR) {
        set_defaults();
        if (format == 7) set_H2_defaults();
      }

      BPACKOptions(const structured::StructuredOptions<scalar_t>& sopts)
        : structured::StructuredOptions<scalar_t>(sopts) {
        this->type_ = structured::Type::HODLR;
      }

      /**
       * Set the initial guess for the rank.
       */
      void set_rank_guess(int rank_guess) {
        assert(rank_guess > 0);
        rank_guess_ = rank_guess;
      }

      /**
       * Set the rate of increment for adaptively determining the
       * rank.
       */
      void set_rank_rate(double rank_rate) {
        assert(rank_rate > 0);
        rank_rate_ = rank_rate;
      }

      /**
       * Specify the clustering algorithm. This is used when
       * constructing a kernel matrix approximation.
       */
      void set_clustering_algorithm(ClusteringAlgorithm a) {
        clustering_algo_ = a;
      }

      /**
       * Specify the compression algorithm to be used.
       */
      void set_compression_algorithm(CompressionAlgorithm a) {
        compression_algo_ = a;
      }

      /**
       * Set the number of butterfly levels to use for each off-diagonal
       * block: 0 gives plain low rank, more gives butterfly.
       */
      void set_butterfly_levels(int bfl) {
        assert(bfl >= 0);
        butterfly_levels_ = bfl;
      }

      /**
       * Set the BACA block size.
       */
      void set_BACA_block_size(int BACA) {
        assert(BACA > 0);
        BACA_block_size_ = BACA;
      }

      /**
       * Set sampling parameter for use in linear complexity butterfly
       * compression, higher for more robust sampling.
       */
      void set_BF_sampling_parameter(double param) {
        assert(param > 0);
        BF_sampling_parameter_ = param;
      }

      /**
       * geo should be 0, 1, 2 or 3. 0 means use point geometry, 1
       * means do not use any geometry. 2 means use the graph
       * connectivity for the distance and admissibility info, 3 means
       * use the graph to directly find closest neighbors.
       */
      void set_geo(int geo) {
        assert(geo == 0 || geo == 1 || geo == 2 || geo == 3);
        geo_ = geo;
      }

      /**
       * lr_leaf should be 1, 2, 3, 4, 5. 1 means svd, 2 means rrqr, 3
       * means baseline aca, 4 means baca original version, 5 means
       * baca improved version.
       */
      void set_lr_leaf(int lr_leaf) {
        assert(lr_leaf == 1 || lr_leaf == 2 || lr_leaf == 3 ||
               lr_leaf == 4 || lr_leaf == 5);
        lr_leaf_ = lr_leaf;
      }

      /**
       * Set the number of neighbors to use in construction of the
       * off-diagonal blocks (HODLR, HODBF or H2).
       */
      void set_knn_hodlrbf(int k) {
        assert(k >= 0);
        knn_hodlrbf_ = k;
      }

      /**
       * Set the number of neighbors to use in construction of the
       * LR or Butterfly blocks.
       */
      void set_knn_lrbf(int k) {
        assert(k >= 0);
        knn_lrbf_ = k;
      }

      /**
       * Enable/disable the less_adapt algorithm in randomized
       * construction.
       */
      void set_less_adapt(bool l) { less_adapt_ = l; }

      /**
       * Enable/disable the N^1.5 entry evaluation-based construction.
       */
      void set_BF_entry_n15(int l) { BF_entry_n15_ = l; }

      /**
       * Construct, factor and solve the matrix on the GPU
       * (ButterflyPACK's HODLR_use_gpu: 0 CPU, 1 GPU, 2 GPU with FP64
       * tensor-core GEMMs).  Requires a ButterflyPACK built with its
       * GPU backend, and butterfly_levels 0.  The sparse solver uses
       * it for F11, F12, F21, the Schur update and F22 of every HODLR
       * front, except the fronts factored in the OpenMP tasks of a
       * dense ancestor (the GPU HODLR is not thread safe).
       */
      void set_use_gpu(int g) { use_gpu_ = g; }

      /**
       * Get the initial guess for the rank.
       */
      int rank_guess() const { return rank_guess_; }

      /**
       * Get the rate of increment for adaptively determining the
       * rank.
       */
      double rank_rate() const { return rank_rate_; }

      /**
       * Get the clustering algorithm to be used. This is used when
       * constructing a hierarchical approximation of a kernel matrix.
       * \return clustering algorithm
       * \see set_clustering_algorithm
       */
      ClusteringAlgorithm clustering_algorithm() const {
        return clustering_algo_;
      }

      /**
       * Get the compression algorithm to be used.
       * \return compression algorithm
       * \see set_compression_algorithm
       */
      CompressionAlgorithm compression_algorithm() const {
        return compression_algo_;
      }

      /**
       * get the number of butterfly levels to use for each off-diagonal
       * block.
       */
      int butterfly_levels() const { return butterfly_levels_; }

      /**
       * Get the BACA block size.
       */
      int BACA_block_size() const { return BACA_block_size_; }

      /**
       * Get butterfly sampling parameter.
       */
      double BF_sampling_parameter() const { return BF_sampling_parameter_; }

      /**
       * Use geometry information? 0, 1 or 2
       */
      int geo() const { return geo_; }

      /**
       * Bottom level compression algorithms in H-BACA 1, 2, 3, 4, or 5
       */
      int lr_leaf() const { return lr_leaf_; }

      /**
       * The number of neighbors to use in the construction (HODLR,
       * HODBF or H2).
       */
      int knn_hodlrbf() const { return knn_hodlrbf_; }

      /**
       * The number of neighbors to use in the LR or Butterfly block
       * construction.
       */
      int knn_lrbf() const { return knn_lrbf_; }

      /**
       * Returns whether or not to use less_adapt in the randomized
       * construction algorithm.
       */
      bool less_adapt() const { return less_adapt_; }

      /**
       * Returns whether or not to use N^1.5 entry-evaluation-based algorithm.
       */
      int BF_entry_n15() const { return BF_entry_n15_; }

      /**
       * Returns ButterflyPACK's HODLR_use_gpu (0: CPU).
       */
      int use_gpu() const { return use_gpu_; }

      /**
       * Parse the command line options given by argc and argv.  The
       * options will not be modified. Run with --help to see an
       * overview of available options, or call describe_options().
       *
       * \param argc Number of elements in argv
       * \param argv Array with options
       */
      /**
       * ButterflyPACK's matrix format: 1 for HODLR/HODBF, the default, and
       * 7 for H2.  An H2 builds its own cluster tree from point
       * coordinates, so a caller must pass them; with sym=0 it runs
       * ButterflyPACK's unstructured Color backend.
       */
      void set_format(int format) { format_ = format; }

      /**
       * \see set_format
       */
      int format() const { return format_; }

      /**
       * Whether this matrix is an H2 (format 7).
       */
      bool use_h2() const { return format_ == 7; }

      /**
       * Compress without factoring (ButterflyPACK's precon=2), for a matrix
       * that only has to serve its entries and products, such as a front's
       * contribution block.  Only used by H2.
       */
      void set_compression_only(bool c) { compression_only_ = c; }

      /**
       * \see set_compression_only
       */
      bool compression_only() const { return compression_only_; }

      /**
       * Lossy compression (nvCOMP Bitcomp) under --sp_compression h2: 0
       * off (the default), 1 the H2 fronts' factors and the dense
       * fronts', 2 the dense fronts' only.  The dense fronts (those below
       * the compression thresholds, on the CPU, on the GPU, or
       * distributed, each rank its blocks) keep their
       * off-diagonal factors F12 and F21 compressed, each entry within
       * 0.2 of the front's H2 tolerance (rel_tol / (etree_level + 1))
       * times the block's largest entry; the LU of F11 and its pivots
       * stay exact.  This needs a STRUMPACK built with Bitcomp
       * (TPL_ENABLE_BITCOMP, STRUMPACK_USE_BITCOMP); without it the dense
       * fronts stay uncompressed.
       *
       * For the H2 fronts (1) this is ButterflyPACK's H2_compress_factors:
       * lossy compression of a GPU H2's factors and of the factorization's
       * own data, at tol_comp.  The
       * factorization becomes lossy too, within the tolerance.  Only
       * used by H2 (format 7), and only the GPU backend acts on it.
       * Off by default because on a 200^3 Poisson front it loses on
       * every axis: 2.6% more time (215.4 -> 221.0 s), 1.3% MORE peak
       * memory, F11's rank 39.7 -> 52.8 and the componentwise scaled
       * residual 6.0e-08 -> 5.2e-06 (the solve reads the compressed
       * factors, so the preconditioner is lossy as well).  It was
       * neutral before H2_lazy_schur=2 was fixed on, which is the
       * interaction to expect: a generated near Schur is rebuilt from
       * lossily stored sources.  A problem large enough to be memory
       * bound may still want it.
       */
      void set_H2_compress_factors(int c) { H2_compress_factors_ = c; }

      /**
       * \see set_H2_compress_factors
       */
      int H2_compress_factors() const { return H2_compress_factors_; }

      /**
       * ButterflyPACK's H2_ID_proxy: the proxy mode of an H2's
       * interpolative decompositions.  0 none (the default), 1
       * geometric surface, 2 adaptive row sampling.  Only used by H2
       * (format 7).  Off by default because mode 2 costs 1.3% on a
       * 200^3 Poisson front (215.4 -> 218.2 s, in F22's compression and
       * the Schur extraction) and leaves the ranks where they were
       * (F11 39.7 -> 39.4).  Mode 1 also needs ButterflyPACK's
       * H2_ID_proxy_points, which this interface leaves at its library
       * default.
       */
      void set_H2_ID_proxy(int p) { H2_ID_proxy_ = p; }

      /**
       * ButterflyPACK's H2_partial: the number of leading points that form
       * F11 of a partial factorization, the rest being F22 (0: factor
       * everything).  A front sets it to its separator size; it is not a
       * command-line option, the value being per matrix rather than per run.
       * All three H2_ID_proxy modes work with it.
       *
       * \see H2_partial, set_H2_ID_proxy
       */
      void set_H2_partial(int n11) { H2_partial_ = n11; }

      /**
       * Use one H2 over the whole front instead of four blocks: with
       * --sp_compression h2, 1 selects FrontH2Only (FrontH2OnlyMPI for a
       * distributed front), which holds a single H2 over the separator
       * points followed by the update ones and factors it partially, so no
       * butterfly F12/F21 and no sampled Schur are built.  0 (the default)
       * keeps FrontHODLR's H2 F11 with butterfly off-diagonal blocks.
       *
       * \see h2_only
       */
      void set_h2_only(bool o) { h2_only_ = o; }

      /**
       * \see set_h2_only
       */
      bool h2_only() const { return h2_only_; }

      /**
       * \see set_H2_partial
       */
      int H2_partial() const { return H2_partial_; }

      /**
       * \see set_H2_ID_proxy
       */
      int H2_ID_proxy() const { return H2_ID_proxy_; }

      void set_from_command_line(int argc, const char* const* cargv) override;

      /**
       * Print an overview of the available command line options and
       * their current values.
       */
      void describe_options() const override;

      /**
       * Print the \c --h2_* family and its current values.  Called by
       * describe_options when this object holds the H2 options
       * (format 7).
       */
      void describe_H2_options() const;

    private:
      int format_ = 1;
      bool compression_only_ = false;
      int H2_compress_factors_ = 0;
      int H2_ID_proxy_ = 0;
      int H2_partial_ = 0;
      bool h2_only_ = false;
      int rank_guess_ = 128;
      double rank_rate_ = 2.;
      ClusteringAlgorithm clustering_algo_ = ClusteringAlgorithm::COBBLE;
      int butterfly_levels_ = 0;
      CompressionAlgorithm compression_algo_ = CompressionAlgorithm::ELEMENT_EXTRACTION;
      int BACA_block_size_ = 16;
      double BF_sampling_parameter_ = 1.2;
      int geo_ = 2;
      int lr_leaf_ = 5;
      int knn_hodlrbf_ = 64;
      int knn_lrbf_ = 128;
      bool less_adapt_ = true;
      int BF_entry_n15_ = 0;
      int use_gpu_ = 0;

      void set_defaults() {
        this->type_ = structured::Type::HODLR;
        this->rel_tol_ = default_HODLR_rel_tol<real_t>();
        this->abs_tol_ = default_HODLR_abs_tol<real_t>();
        this->leaf_size_ = 256;
        this->max_rank_ = 50000;
      }

      // The H2 flavour (format 7).  Four defaults differ from the
      // HODLR ones: the format itself, no absolute floor on the ID
      // rank rule (abs_tol 0 -- ButterflyPACK's H2_s_op default is
      // off, and an absolute floor is a deliberate choice), butterfly
      // levels on, since the F12, F21 and Schur blocks of an H2 front
      // are butterflies and 0 would make them plain low rank, and
      // BF_entry_n15 -1: the four-block front chooses F12's and F21's
      // forwardN15flag by the ordering (3, or 0 after a GEOMETRIC
      // reordering; FrontHODLR's butterfly_options).
      void set_H2_defaults() {
        format_ = 7;
        this->abs_tol_ = real_t(0.);
        butterfly_levels_ = 100;
        BF_entry_n15_ = -1;
      }

    };

  } // end namespace bpack
} // end namespace strumpack


#endif // BPACK_OPTIONS_HPP
