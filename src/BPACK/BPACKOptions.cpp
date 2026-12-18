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
#include "BPACKOptions.hpp"
#include "StrumpackConfig.hpp"
#if defined(STRUMPACK_USE_GETOPT)
#include <vector>
#include <sstream>
#include <cstring>
#include <getopt.h>
#endif
#include "misc/Tools.hpp"

namespace strumpack {

  namespace bpack {

    std::string get_name(CompressionAlgorithm a) {
      switch (a) {
      case CompressionAlgorithm::RANDOM_SAMPLING: return "sampling";
      case CompressionAlgorithm::ELEMENT_EXTRACTION: return "extraction";
      default: return "unknown";
      }
    }

    CompressionAlgorithm get_compression_algorithm(const std::string& c) {
      if (c == "sampling")
        return CompressionAlgorithm::RANDOM_SAMPLING;
      else if (c == "extraction")
        return CompressionAlgorithm::ELEMENT_EXTRACTION;
      else {
        std::cerr << "WARNING: Compression algorithm not recognized,"
                  << " setting to 'sampling'."
                  << std::endl;
        return CompressionAlgorithm::RANDOM_SAMPLING;
      }
    }

    template<typename scalar_t> void
    BPACKOptions<scalar_t>::set_from_command_line
    (int argc, const char* const* cargv) {
#if defined(STRUMPACK_USE_GETOPT)
      std::vector<std::unique_ptr<char[]>> argv_data(argc);
      std::vector<char*> argv(argc);
      for (int i=0; i<argc; i++) {
        argv_data[i].reset(new char[strlen(cargv[i])+1]);
        argv[i] = argv_data[i].get();
        strcpy(argv[i], cargv[i]);
      }
      // One class serves two command line families, one per format:
      // --hodlr_* for HODLR/HODBF and --h2_* for H2 (format 7).  The
      // option codes are shared, so the switch below is written once;
      // only the names and the set of options offered differ.  The H2
      // family leaves out what the H2 front path never reads
      // (max_rank, clustering_algorithm, geo, knn_hodlrbf) and marks
      // the knobs that govern the butterfly blocks -- F12, F21 and the
      // Schur -- rather than the H2 blocks themselves with BF.
      const option hodlr_long_options[] =
        {{"hodlr_rel_tol",               required_argument, 0, 1},
         {"hodlr_abs_tol",               required_argument, 0, 2},
         {"hodlr_leaf_size",             required_argument, 0, 3},
         {"hodlr_max_rank",              required_argument, 0, 4},
         {"hodlr_rank_guess",            required_argument, 0, 5},
         {"hodlr_rank_rate",             required_argument, 0, 6},
         {"hodlr_clustering_algorithm",  required_argument, 0, 7},
         {"hodlr_compression_algorithm", required_argument, 0, 8},
         {"hodlr_butterfly_levels",      required_argument, 0, 9},
         {"hodlr_BACA_block_size",       required_argument, 0, 10},
         {"hodlr_BF_sampling_parameter", required_argument, 0, 11},
         {"hodlr_geo",                   required_argument, 0, 12},
         {"hodlr_knn_hodlrbf",           required_argument, 0, 13},
         {"hodlr_knn_lrbf",              required_argument, 0, 14},
         {"hodlr_lr_leaf",               required_argument, 0, 15},
         {"hodlr_enable_less_adapt",     no_argument, 0, 16},
         {"hodlr_disable_less_adapt",    no_argument, 0, 17},
         {"hodlr_BF_entry_n15",          required_argument, 0, 18},
         {"hodlr_use_gpu",               required_argument, 0, 19},
         {"hodlr_compress_factors",      required_argument, 0, 20},
         {"hodlr_verbose",               no_argument, 0, 'v'},
         {"hodlr_quiet",                 no_argument, 0, 'q'},
         {"help",                        no_argument, 0, 'h'},
         {NULL, 0, NULL, 0}
        };
      const option h2_long_options[] =
        {{"h2_rel_tol",                  required_argument, 0, 1},
         {"h2_abs_tol",                  required_argument, 0, 2},
         {"h2_leaf_size",                required_argument, 0, 3},
         {"h2_BF_rank_guess",            required_argument, 0, 5},
         {"h2_BF_rank_rate",             required_argument, 0, 6},
         {"h2_compression",              required_argument, 0, 8},
         {"h2_BF_levels",                required_argument, 0, 9},
         {"h2_BF_BACA_block_size",       required_argument, 0, 10},
         {"h2_BF_sampling_parameter",    required_argument, 0, 11},
         {"h2_knn_lrbf",                 required_argument, 0, 14},
         {"h2_BF_lr_leaf",               required_argument, 0, 15},
         {"h2_BF_enable_less_adapt",     no_argument, 0, 16},
         {"h2_BF_disable_less_adapt",    no_argument, 0, 17},
         {"h2_BF_entry_n15",             required_argument, 0, 18},
         {"h2_use_gpu",                  required_argument, 0, 19},
         {"h2_compress_factors",         required_argument, 0, 20},
         {"h2_ID_proxy",                 required_argument, 0, 21},
         {"h2_only",                     required_argument, 0, 22},
         {"h2_verbose",                  no_argument, 0, 'v'},
         {"h2_quiet",                    no_argument, 0, 'q'},
         {"help",                        no_argument, 0, 'h'},
         {NULL, 0, NULL, 0}
        };
      const option* long_options = use_h2() ? h2_long_options : hodlr_long_options;
      int c, option_index = 0;
      opterr = optind = 0;
      while ((c = getopt_long_only
              (argc, argv.data(), "hvq",
               long_options, &option_index)) != -1) {
        switch (c) {
        case 1: {
          std::istringstream iss(optarg);
          iss >> this->rel_tol_;
          this->set_rel_tol(this->rel_tol_);
        } break;
        case 2: {
          std::istringstream iss(optarg);
          iss >> this->abs_tol_;
          this->set_abs_tol(this->abs_tol_);
        } break;
        case 3: {
          std::istringstream iss(optarg);
          iss >> this->leaf_size_;
          this->set_leaf_size(this->leaf_size_);
        } break;
        case 4: {
          std::istringstream iss(optarg);
          iss >> this->max_rank_;
          this->set_max_rank(this->max_rank_);
        } break;
        case 5: {
          std::istringstream iss(optarg);
          iss >> rank_guess_;
          set_rank_guess(rank_guess_);
        } break;
        case 6: {
          std::istringstream iss(optarg);
          iss >> rank_rate_;
          set_rank_rate(rank_rate_);
        } break;
        case 7: {
          std::istringstream iss(optarg);
          std::string s; iss >> s;
          set_clustering_algorithm(get_clustering_algorithm(s));
        } break;
        case 8: {
          std::istringstream iss(optarg);
          std::string s; iss >> s;
          set_compression_algorithm(get_compression_algorithm(s));
        } break;
        case 9: {
          std::istringstream iss(optarg);
          iss >> butterfly_levels_;
          set_butterfly_levels(butterfly_levels_);
        } break;
        case 10: {
          std::istringstream iss(optarg);
          iss >> BACA_block_size_;
          set_BACA_block_size(BACA_block_size_);
        } break;
        case 11: {
          std::istringstream iss(optarg);
          iss >> BF_sampling_parameter_;
          set_BF_sampling_parameter(BF_sampling_parameter_);
        } break;
        case 12: {
          std::istringstream iss(optarg);
          iss >> geo_;
          set_geo(geo_);
        } break;
        case 13: {
          std::istringstream iss(optarg);
          iss >> knn_hodlrbf_;
          set_knn_hodlrbf(knn_hodlrbf_);
        } break;
        case 14: {
          std::istringstream iss(optarg);
          iss >> knn_lrbf_;
          set_knn_lrbf(knn_lrbf_);
        } break;
        case 15: {
          std::istringstream iss(optarg);
          iss >> lr_leaf_;
          set_lr_leaf(lr_leaf_);
        } break;
        case 16: set_less_adapt(true); break;
        case 17: set_less_adapt(false); break;
        case 18: {
          std::istringstream iss(optarg);
          iss >> BF_entry_n15_;
          set_BF_entry_n15(BF_entry_n15_); 
        }break;
        case 19: {
          std::istringstream iss(optarg);
          iss >> use_gpu_;
          set_use_gpu(use_gpu_);
        } break;
        case 20: {
          std::istringstream iss(optarg);
          iss >> H2_compress_factors_;
          set_H2_compress_factors(H2_compress_factors_);
        } break;
        case 21: {
          std::istringstream iss(optarg);
          iss >> H2_ID_proxy_;
        } break;
        case 22: {
          std::istringstream iss(optarg);
          int o;
          iss >> o;
          h2_only_ = o != 0;
        } break;
        case 'v': this->set_verbose(true); break;
        case 'q': this->set_verbose(false); break;
        case 'h': describe_options(); break;
        }
      }
#else
      std::cerr << "WARNING: no support for getopt.h, "
        "not parsing command line options." << std::endl;
#endif
    }

    template<typename scalar_t> void
    BPACKOptions<scalar_t>::describe_options() const {
#if defined(STRUMPACK_USE_GETOPT)
      if (!mpi_root()) return;
      if (use_h2()) { describe_H2_options(); return; }
      std::cout << "# HODLR Options:" << std::endl
                << "#   --hodlr_rel_tol real_t (default "
                << this->rel_tol() << ")" << std::endl
                << "#   --hodlr_abs_tol real_t (default "
                << this->abs_tol() << ")" << std::endl
                << "#   --hodlr_leaf_size int (default "
                << this->leaf_size() << ")" << std::endl
                << "#   --hodlr_max_rank int (default "
                << this->max_rank() << ")" << std::endl
                << "#   --hodlr_rank_guess int (default "
                << rank_guess() << ")" << std::endl
                << "#   --hodlr_rank_rate double (default "
                << rank_rate() << ")" << std::endl
                << "#   --hodlr_clustering_algorithm natural|2means|kdtree|pca|cobble (default "
                << get_name(clustering_algorithm()) << ")" << std::endl
                << "#   --hodlr_butterfly_levels int (default "
                << butterfly_levels() << ")" << std::endl
                << "#   --hodlr_compression sampling|extraction (default "
                << get_name(compression_algorithm()) << ")" << std::endl
                << "#   --hodlr_BACA_block_size int (default "
                << BACA_block_size() << ")" << std::endl
                << "#   --hodlr_lr_leaf int (default "
                << lr_leaf() << ")" << std::endl
                << "#   --hodlr_BF_sampling_parameter (default "
                << BF_sampling_parameter() << ")" << std::endl
                << "#   --hodlr_geo 1|2 (1: no neighbor info, 2: use neighbor info) (default "
                << geo() << ")" << std::endl
                << "#   --hodlr_knn_hodlrbf (default "
                << knn_hodlrbf() << ")" << std::endl
                << "#   --hodlr_knn_lrbf (default "
                << knn_lrbf() << ")" << std::endl
                << "#   --hodlr_enable_less_adapt (default "
                << less_adapt() << ")" << std::endl
                << "#   --hodlr_disable_less_adapt (default "
                << !less_adapt() << ")" << std::endl
                << "#   --hodlr_BF_entry_n15 (default "
                << BF_entry_n15() << ")" << std::endl
                << "#   --hodlr_use_gpu [0|1|2] (default "
                << use_gpu() << ")" << std::endl
                << "#          0 CPU, 1 GPU, 2 GPU with tensor-core GEMMs;"
                << " all blocks of the HODLR fronts" << std::endl
                << "#   --hodlr_compress_factors [0|1|2] (default "
                << H2_compress_factors() << ")" << std::endl
                << "#          lossy (nvCOMP bitcomp) factors: 0 none,"
                << " 1 the HODLR fronts' and the dense fronts'," << std::endl
                << "#          2 the dense fronts' only (needs a build"
                << " with Bitcomp)" << std::endl
                << "#   --hodlr_verbose or -v (default "
                << this->verbose() << ")" << std::endl
                << "#   --hodlr_quiet or -q (default "
                << !this->verbose() << ")" << std::endl
                << "#   --help or -h" << std::endl << std::endl;
#endif
    }

    template<typename scalar_t> void
    BPACKOptions<scalar_t>::describe_H2_options() const {
#if defined(STRUMPACK_USE_GETOPT)
      std::cout << "# H2 Options (--sp_compression h2):" << std::endl
                << "#   --h2_rel_tol real_t (default "
                << this->rel_tol() << ")" << std::endl
                << "#   --h2_abs_tol real_t (default "
                << this->abs_tol() << ")" << std::endl
                << "#          absolute floor on the ID rank rule"
                << " (ButterflyPACK's H2_s_op); 0 is off" << std::endl
                << "#   --h2_leaf_size int (default "
                << this->leaf_size() << ")" << std::endl
                << "#          points per leaf box of the H2 cluster tree"
                << std::endl
                << "#   --h2_compression sampling|extraction (default "
                << get_name(compression_algorithm()) << ")" << std::endl
                << "#   --h2_knn_lrbf (default "
                << knn_lrbf() << ")" << std::endl
                << "#          nearest neighbours seeding the F12/F21"
                << " butterflies" << std::endl
                << "#   --h2_use_gpu [0|1] (default "
                << use_gpu() << ")" << std::endl
                << "#          0 CPU, 1 the H2 GPU backend"
                << " (ButterflyPACK's H2_use_gpu)" << std::endl
                << "#   --h2_compress_factors [0|1|2] (default "
                << H2_compress_factors() << ")" << std::endl
                << "#          lossy (nvCOMP bitcomp) factors: 0 none,"
                << " 1 the H2 fronts' (GPU) and the dense fronts'," << std::endl
                << "#          2 the dense fronts' only (needs a build"
                << " with Bitcomp)" << std::endl
                << "#   --h2_ID_proxy [0|1|2] (default "
                << H2_ID_proxy() << ")" << std::endl
                << "#          ID proxy mode: 0 none, 1 geometric surface,"
                << " 2 adaptive row sampling" << std::endl
                << "#   --h2_only [0|1] (default "
                << int(h2_only()) << ")" << std::endl
                << "#          1 holds the whole front as one partially"
                << " factored H2, with no butterfly blocks" << std::endl
                << "#  the butterfly blocks of an H2 front"
                << " (F12, F21 and the Schur):" << std::endl
                << "#   --h2_BF_levels int (default "
                << butterfly_levels() << ")" << std::endl
                << "#          0 makes them plain low rank"
                << std::endl
                << "#   --h2_BF_rank_guess int (default "
                << rank_guess() << ")" << std::endl
                << "#   --h2_BF_rank_rate double (default "
                << rank_rate() << ")" << std::endl
                << "#   --h2_BF_entry_n15 (default "
                << (BF_entry_n15() < 0 ? std::string("3, or 0 after a GEOMETRIC reordering")
                    : std::to_string(BF_entry_n15())) << ")" << std::endl
                << "#   --h2_BF_sampling_parameter (default "
                << BF_sampling_parameter() << ")" << std::endl
                << "#   --h2_BF_BACA_block_size int (default "
                << BACA_block_size() << ")" << std::endl
                << "#          also the adaptive batch of --h2_ID_proxy 2"
                << std::endl
                << "#   --h2_BF_lr_leaf int (default "
                << lr_leaf() << ")" << std::endl
                << "#   --h2_BF_enable_less_adapt (default "
                << less_adapt() << ")" << std::endl
                << "#   --h2_BF_disable_less_adapt (default "
                << !less_adapt() << ")" << std::endl
                << "#   --h2_verbose or -v (default "
                << this->verbose() << ")" << std::endl
                << "#   --h2_quiet or -q (default "
                << !this->verbose() << ")" << std::endl
                << "#   --help or -h" << std::endl << std::endl;
#endif
    }

    // explicit template instantiations
    template class BPACKOptions<float>;
    template class BPACKOptions<double>;
    template class BPACKOptions<std::complex<float>>;
    template class BPACKOptions<std::complex<double>>;

  } // end namespace bpack
} // end namespace strumpack
