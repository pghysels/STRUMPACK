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
#include <vector>
#include <string>
#include <algorithm>
#include <memory>
#include <cstdio>
#include <cstdlib>

#include "MatrixReordering.hpp"

#include "StrumpackOptions.hpp"
#include "StrumpackConfig.hpp"
#include "sparse/fronts/Front.hpp"
#include "sparse/SeparatorTree.hpp"
#include "sparse/CSRMatrix.hpp"
#include "sparse/IndexWindow.hpp"
#if defined(STRUMPACK_USE_MPI)
#include "misc/MPIWrapper.hpp"
#include "sparse/CSRMatrixMPI.hpp"
#endif
#if defined(STRUMPACK_USE_SCOTCH)
#include "ScotchReordering.hpp"
#endif
#if defined(STRUMPACK_USE_PTSCOTCH)
#include "PTScotchReordering.hpp"
#endif
#include "MetisReordering.hpp"
#if defined(STRUMPACK_USE_PARMETIS)
#include "ParMetisReordering.hpp"
#endif
#include "RCMReordering.hpp"
#include "ANDSparspak.hpp"
#include "GeometricReordering.hpp"
#include "minimum_degree/AMDReordering.hpp"
#include "minimum_degree/MMDReordering.hpp"
// #include "spectral/SpectralReordering.hpp"

namespace strumpack {

  template<typename scalar_t,typename integer_t>
  MatrixReordering<scalar_t,integer_t>::MatrixReordering(integer_t n)
    : perm_(n), iperm_(n) {
  }

  template<typename scalar_t,typename integer_t>
  MatrixReordering<scalar_t,integer_t>::~MatrixReordering() {}

  template<typename scalar_t,typename integer_t> int
  MatrixReordering<scalar_t,integer_t>::nested_dissection
  (const Opts_t& opts, const CSR_t& A,
   int nx, int ny, int nz, int components, int width) {
    int ierr = 0;
    if (opts.reordering_method() == ReorderingStrategy::GEOMETRIC)
      tree_ = geometric_ND(A, nx, ny, nz, components, width,
                           perm_, iperm_, opts);
    else if (schur_.empty())
      ierr = graph_nested_dissection(opts, A);
    else {
      // with Schur variables, order the graph of the other variables,
      // and the Schur variables last
      std::vector<integer_t> other;
      auto G = schur_free_graph(A, other);
      perm_.resize(G.size());
      iperm_.resize(G.size());
      ierr = graph_nested_dissection(opts, G);
      if (!ierr) add_schur_root(tree_, other);
    }
    if (ierr) return ierr;
    tree_.check();
    // STRUMPACK_DUMP_ORDERING=file: write the ordering and separator
    // tree for offline analysis (results_nd/tools/front_stats.cpp).
    // Format (64-bit ints): n, nseps, perm[n], iperm[n],
    // sizes[nseps+1], parent[nseps].
    if (auto fn = std::getenv("STRUMPACK_DUMP_ORDERING")) {
      if (FILE* f = std::fopen(fn, "wb")) {
        auto w = [&](long long v) { std::fwrite(&v, sizeof(v), 1, f); };
        long long n = perm_.size(), ns = tree_.separators();
        w(n); w(ns);
        for (auto v : perm_) w(v);
        for (auto v : iperm_) w(v);
        for (long long i=0; i<=ns; i++) w(tree_.sizes[i]);
        for (long long i=0; i<ns; i++) w(tree_.parent[i]);
        std::fclose(f);
      }
    }
    nested_dissection_print(opts, A.nnz(), opts.verbose());
    return 0;
  }

  template<typename scalar_t,typename integer_t> template<typename G> int
  MatrixReordering<scalar_t,integer_t>::graph_nested_dissection
  (const Opts_t& opts, const G& A) {
    switch (opts.reordering_method()) {
    case ReorderingStrategy::NATURAL: {
      std::iota(perm_.begin(), perm_.end(), 0);
      tree_ = build_sep_tree_from_perm(A.ptr(), A.ind(), perm_, iperm_);
      break;
    }
    case ReorderingStrategy::METIS: {
      tree_ = metis_nested_dissection(A, perm_, iperm_, opts);
      break;
    }
    case ReorderingStrategy::SCOTCH: {
#if defined(STRUMPACK_USE_SCOTCH)
      tree_ = scotch_nested_dissection(A, perm_, iperm_, opts);
#else
      std::cerr << "ERROR: STRUMPACK was not configured with Scotch support"
                << std::endl;
      abort();
#endif
      break;
    }
    case ReorderingStrategy::RCM: {
      tree_ = rcm_reordering(A, perm_, iperm_);
      break;
    }
    case ReorderingStrategy::AMD: {
      tree_ = ordering::amd_reordering(A, perm_, iperm_);
      break;
    }
    case ReorderingStrategy::MMD: {
      tree_ = ordering::mmd_reordering(A, perm_, iperm_);
      break;
    }
    case ReorderingStrategy::AND: {
      tree_ = ordering::and_reordering(A, perm_, iperm_);
      break;
    }
    case ReorderingStrategy::MLF: {
      std::cerr << "# ERROR: MLF ordering not supported." << std::endl;
      return 1;
    }
    case ReorderingStrategy::SPECTRAL: {
      std::cerr << "# ERROR: spectral ordering not supported." << std::endl;
      return 1;
      // tree_ = ordering::spectral_nd
      //   (A, perm_, iperm_, opts.ND_options());
      // break;
    }
    default:
      std::cerr << "# ERROR: parallel matrix reorderings are"
        " not supported from the sequential interface, \n"
        "\tuse SparseSolverMPIDist instead." << std::endl;
      return 1;
    }
    return 0;
  }

  /**
   * Turn the permutation and the separator tree of the graph without
   * the Schur variables (the variables other) into those of all the
   * variables: the Schur variables are ordered last, as a new root
   * separator. Its left child is the previous root, and its right
   * child an empty leaf, so that the tree remains a full binary tree.
   */
  template<typename scalar_t,typename integer_t> void
  MatrixReordering<scalar_t,integer_t>::add_schur_root
  (SeparatorTree<integer_t>& tree, const std::vector<integer_t>& other,
   std::vector<integer_t>& perm_, std::vector<integer_t>& iperm_) {
    if (schur_.empty()) return;
    integer_t ni = other.size(), ns = schur_.size(), n = ni + ns,
      nsep = tree.separators();
    std::vector<integer_t> perm(n);
    for (integer_t i=0; i<ni; i++) perm[other[i]] = perm_[i];
    for (integer_t i=0; i<ns; i++) perm[schur_[i]] = ni + i;
    perm_ = std::move(perm);
    iperm_.resize(n);
    for (integer_t i=0; i<n; i++) iperm_[perm_[i]] = i;
    SeparatorTree<integer_t> t(nsep + 2);
    for (integer_t sep=0; sep<nsep; sep++) {
      t.sizes[sep] = tree.sizes[sep];
      t.parent[sep] = tree.parent[sep];
      t.lch[sep] = tree.lch[sep];
      t.rch[sep] = tree.rch[sep];
    }
    auto root = tree.root();
    integer_t leaf = nsep, top = nsep + 1;
    t.parent[root] = top;
    t.sizes[leaf] = t.sizes[top] = ni;
    t.parent[leaf] = top;
    t.lch[leaf] = t.rch[leaf] = -1;
    t.sizes[top+1] = n;
    t.parent[top] = -1;
    t.lch[top] = root;
    t.rch[top] = leaf;
    tree = std::move(t);
  }

  template<typename scalar_t,typename integer_t> int
  MatrixReordering<scalar_t,integer_t>::set_permutation
  (const Opts_t& opts, const CSR_t& A, const int* p, int base) {
    auto n = perm_.size();
    assert(A.size() == integer_t(n));
    if (base == 0) std::copy(p, p+n, perm_.data());
    else for (std::size_t i=0; i<n; i++) perm_[i] = p[i] - base;
    tree_ = build_sep_tree_from_perm(A.ptr(), A.ind(), perm_, iperm_);
    tree_.check();
    nested_dissection_print(opts, A.nnz(), opts.verbose());
    return 0;
  }

  template<typename scalar_t,typename integer_t> void
  MatrixReordering<scalar_t,integer_t>::clear_tree_data() {
    tree_ = SeparatorTree<integer_t>();
  }

  // reorder the vertices in the separator to get a better rank structure
  template<typename scalar_t,typename integer_t> void
  MatrixReordering<scalar_t,integer_t>::separator_reordering
  (const Opts_t& opts, CSR_t& A, F_t* F) {
    auto N = A.size();
    IndexWindow<integer_t> sorder
      (std::vector<std::pair<integer_t,integer_t>>{{integer_t(0), N}}, 0);
#pragma omp parallel
#pragma omp single
    F->partition_fronts(opts, A, sorder);
    const auto& so = sorder.values();
    for (integer_t i=0; i<N; i++) iperm_[so[i]] = i;
    A.permute(iperm_, so);
    // product of perm_ and sep_order
    for (integer_t i=0; i<N; i++) iperm_[i] = so[perm_[i]];
    for (integer_t i=0; i<N; i++) perm_[iperm_[i]] = i;
    std::swap(perm_, iperm_);
#pragma omp parallel
#pragma omp single
    F->permute_CB(sorder);
  }

  template<typename scalar_t,typename integer_t> void
  MatrixReordering<scalar_t,integer_t>::nested_dissection_print
  (const Opts_t& opts, integer_t nnz, bool verbose) const {
    nested_dissection_print
      (opts, perm_.size(), nnz, tree_.levels(), tree_.separators(), verbose);
  }

  template<typename scalar_t,typename integer_t> void
  MatrixReordering<scalar_t,integer_t>::nested_dissection_print
  (const Opts_t& opts, integer_t n, integer_t nnz, int max_level,
   int total_separators, bool verbose) const {
    if (verbose) {
      std::cout << "# initial matrix:" << std::endl;
      std::cout << "#   - number of unknowns = "
                << number_format_with_commas(n) << std::endl;
      std::cout << "#   - number of nonzeros = "
                << number_format_with_commas(nnz) << std::endl;
      std::cout << "# nested dissection reordering:" << std::endl;
      std::cout << "#   - " << get_name(opts.reordering_method())
                << " reordering" << std::endl;
      if (opts.reordering_method() == ReorderingStrategy::METIS) {
        if (opts.use_METIS_NodeNDP()) {
          std::cout << "#      - used METIS_NodeNDP (iso METIS_NodeND)"
                    << std::endl;
          if (opts.use_MUMPS_SYMQAMD())
            std::cout
              << "#      - supernodal tree was built using MUMPS_SYMQAMD "
              << (opts.use_agg_amalg() ? "with" : "without")
              << " aggressive amalgamation" << std::endl;
          else
            std::cout << "#      - supernodal tree from METIS_NodeNDP is used"
                      << std::endl;
        } else {
          std::cout << "#      - used METIS_NodeND (iso METIS_NodeNDP)"
                    << std::endl;
          if (opts.use_MUMPS_SYMQAMD())
            std::cout
              << "#      - supernodal tree was built using MUMPS_SYMQAMD "
              << (opts.use_agg_amalg() ? "with" : "without")
              << " aggressive amalgamation" << std::endl;
          else
            std::cout << "#      - supernodal tree was built from etree"
                      << std::endl;
        }
      }
      std::cout << "#   - strategy parameter = "
                << opts.nd_param() << std::endl;
      std::cout << "#   - number of separators = "
                << number_format_with_commas(total_separators) << std::endl;
      std::cout << "#   - number of levels = "
                << number_format_with_commas(max_level)
                << std::flush << std::endl;
    }
    if (max_level > 50)
      std::cerr
        << "# ***** WARNING ****************************************************" << std::endl
        << "# Detected a large number of levels in the frontal/elimination tree." << std::endl
        << "# STRUMPACK currently does not handle this safely, which" << std::endl
        << "# could lead to segmentation faults due to stack overflows." << std::endl
        << "# As a remedy, you can try to increase the stack size," << std::endl
        << "# or try a different ordering (metis, scotch, ..)." << std::endl
        << "# When using metis, it often helps to use --sp_enable_METIS_NodeNDP," << std::endl
        << "# iso --sp_enable_METIS_NodeND." << std::endl
        << "# ******************************************************************"
        << std::endl;
    if (opts.log_assembly_tree()) {
      std::string filename = "assembly_tree_" +
        get_name(opts.reordering_method());
      if (opts.reordering_method() == ReorderingStrategy::METIS) {
        if (opts.use_METIS_NodeNDP()) {
          filename += "_NodeNDP";
          if (opts.use_MUMPS_SYMQAMD())
            filename += "_SYMQAMD";
          else filename += "_SEPTREE";
        } else {
          filename += "_NodeND";
          if (opts.use_MUMPS_SYMQAMD())
            filename += "_SYMQAMD";
          else filename += "_ETREE";
        }
      }
      tree_.printm(filename);
    }
  }

  template<typename scalar_t,typename integer_t> void
  MatrixReordering<scalar_t,integer_t>::separator_reordering_print
  (integer_t max_nr_neighbours, integer_t max_dim_sep) {
    std::cout << "# separator reordering:" << std::endl;
    std::cout << "#   - maximum connectivity = "
              << max_nr_neighbours << std::endl;
    std::cout << "#   - maximum separator dimension = "
              << max_dim_sep << std::endl;
  }

  // explicit template instantiations
  template class MatrixReordering<float,int>;
  template class MatrixReordering<double,int>;
  template class MatrixReordering<std::complex<float>,int>;
  template class MatrixReordering<std::complex<double>,int>;

  template class MatrixReordering<float,long int>;
  template class MatrixReordering<double,long int>;
  template class MatrixReordering<std::complex<float>,long int>;
  template class MatrixReordering<std::complex<double>,long int>;

  template class MatrixReordering<float,long long int>;
  template class MatrixReordering<double,long long int>;
  template class MatrixReordering<std::complex<float>,long long int>;
  template class MatrixReordering<std::complex<double>,long long int>;

} // end namespace strumpack
