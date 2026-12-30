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

#include <unordered_map>
#include <algorithm>
#include <numeric>
#include <limits>
#include <tuple>
#include <stdexcept>

#include "MatrixReorderingMPI.hpp"
#include "StrumpackConfig.hpp"
#include "sparse/CSRGraph.hpp"
#include "sparse/SeparatorTree.hpp"
#include "sparse/fronts/Front.hpp"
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
#include "GeometricReorderingMPI.hpp"
#include "RCMReordering.hpp"
#include "ANDSparspak.hpp"
#include "minimum_degree/AMDReordering.hpp"
#include "minimum_degree/MMDReordering.hpp"
// #include "spectral/SpectralReordering.hpp"


namespace strumpack {

  namespace {
    /**
     * answer(keys[k]) evaluated on the rank owner(keys[k]), for each k:
     * the keys go to their owners in one all-to-all and the answers come
     * back in another.  Collective; answer is called concurrently.
     */
    template<typename integer_t, typename Owner, typename Answer>
    std::vector<integer_t>
    ask_owners(const MPIComm& comm, const std::vector<integer_t>& keys,
               const Owner& owner, const Answer& answer) {
      const int P = comm.size();
      const std::size_t nk = keys.size();
      std::vector<int> to(nk), scnt(P, 0), rcnt(P), sdsp(P, 0), rdsp(P, 0);
      for (std::size_t k=0; k<nk; k++) scnt[to[k] = owner(keys[k])]++;
      comm.all_to_all(scnt.data(), 1, rcnt.data());
      std::size_t nr = 0;
      for (int p=0; p<P; p++) nr += rcnt[p];
      if (std::max(nk, nr) > std::size_t(std::numeric_limits<int>::max()))
        throw std::overflow_error
          ("MatrixReorderingMPI: over 2^31 indices to exchange on one rank");
      for (int p=1; p<P; p++) {
        sdsp[p] = sdsp[p-1] + scnt[p-1];
        rdsp[p] = rdsp[p-1] + rcnt[p-1];
      }
      std::vector<integer_t> sbuf(nk), rbuf(nr);
      std::vector<std::size_t> slot(nk), pos(sdsp.begin(), sdsp.end());
      for (std::size_t k=0; k<nk; k++)
        sbuf[slot[k] = pos[to[k]]++] = keys[k];
      comm.all_to_allv(sbuf.data(), scnt.data(), sdsp.data(),
                       rbuf.data(), rcnt.data(), rdsp.data());
#pragma omp parallel for
      for (std::size_t i=0; i<nr; i++) rbuf[i] = answer(rbuf[i]);
      comm.all_to_allv(rbuf.data(), rcnt.data(), rdsp.data(),
                       sbuf.data(), scnt.data(), sdsp.data());
      std::vector<integer_t> vals(nk);
      for (std::size_t k=0; k<nk; k++) vals[k] = sbuf[slot[k]];
      return vals;
    }
  }

  template<typename scalar_t,typename integer_t>
  MatrixReorderingMPI<scalar_t,integer_t>::MatrixReorderingMPI
  (integer_t n, const MPIComm& c)
    : MatrixReordering<scalar_t,integer_t>(0), comm_(&c), n_(n),
      dsep_leaf_(-1) {
  }

  template<typename scalar_t,typename integer_t>
  MatrixReorderingMPI<scalar_t,integer_t>::~MatrixReorderingMPI() {
  }

  template<typename scalar_t,typename integer_t> int
  MatrixReorderingMPI<scalar_t,integer_t>::nested_dissection
  (const Opts_t& opts, const CSRMPI_t& A,
   int nx, int ny, int nz, int components, int width) {
    dist_ = A.dist();
    perm_loc_.assign(A.local_rows(), 0);
    if (!is_parallel(opts.reordering_method())) {
      auto Aseq = A.gather_graph();
      SeparatorTree<integer_t> global_sep_tree;
      // the whole permutation, only on the root, which orders the
      // gathered graph
      std::vector<integer_t> perm, iperm;
      // with Schur variables, order the graph of the other variables
      std::vector<integer_t> other;
      if (Aseq && !this->schur_.empty())
        *Aseq = this->schur_free_graph(*Aseq, other);
      if (Aseq) { // only root
        perm.resize(Aseq->size());
        iperm.resize(Aseq->size());
        switch (opts.reordering_method()) {
        case ReorderingStrategy::NATURAL: {
          std::iota(perm.begin(), perm.end(), 0);
          global_sep_tree = build_sep_tree_from_perm
            (Aseq->ptr(), Aseq->ind(), perm, iperm);
          break;
        }
        case ReorderingStrategy::METIS: {
          global_sep_tree = metis_nested_dissection
            (*Aseq, perm, iperm, opts);
          break;
        }
        case ReorderingStrategy::SCOTCH: {
#if defined(STRUMPACK_USE_SCOTCH)
          global_sep_tree = scotch_nested_dissection
            (*Aseq, perm, iperm, opts);
#else
          std::cerr << "ERROR: STRUMPACK was not configured with Scotch support"
                    << std::endl;
          abort();
#endif
          break;
        }
        case ReorderingStrategy::RCM: {
          global_sep_tree = rcm_reordering(*Aseq, perm, iperm);
          break;
        }
        case ReorderingStrategy::AMD: {
          global_sep_tree = ordering::amd_reordering(*Aseq, perm, iperm);
          break;
        }
        case ReorderingStrategy::MMD: {
          global_sep_tree = ordering::mmd_reordering(*Aseq, perm, iperm);
          break;
        }
        case ReorderingStrategy::AND: {
          global_sep_tree = ordering::and_reordering(*Aseq, perm, iperm);
          break;
        }
        case ReorderingStrategy::MLF: {
          std::cerr << "# ERROR: MLF ordering not supported." << std::endl;
          return 1;
        }
        case ReorderingStrategy::SPECTRAL: {
          std::cerr << "# ERROR: spectral ordering not supported." << std::endl;
          return 1;
          // global_sep_tree = ordering::spectral_nd
          //   (*Aseq, perm, iperm, opts.ND_options());
          // break;
        }
        default: assert(true);
        }
        Aseq.reset();
        this->add_schur_root(global_sep_tree, other, perm, iperm);
        global_sep_tree.check();
      }
      scatter_perm(perm);
      perm = std::vector<integer_t>();
      iperm = std::vector<integer_t>();
      distribute_tree(global_sep_tree);
      ltree_.check();
      tree_.check();
      get_local_graphs(A);
    } else {
      switch (opts.reordering_method()) {
      case ReorderingStrategy::GEOMETRIC: {
        if (nx*ny*nz*components != A.size()) {
          nx = opts.nx();
          ny = opts.ny();
          nz = opts.nz();
          components = opts.components();
          width = opts.separator_width();
        }
        if (nx*ny*nz*components != A.size()) {
          std::cerr << "# ERROR: Geometric reordering failed. \n"
            "# Geometric reordering only works on a regular grid "
            "and you need to provide the mesh sizes."
                    << std::endl;
          return 1;
        }
        std::tie(tree_, ltree_) =
          geometric_ND_dist(nx, ny, nz, components, width,
                            A.begin_row(), A.end_row(), *comm_, perm_loc_,
                            opts.nd_param(), opts.nd_planar_levels());
        break;
      }
      case ReorderingStrategy::PARMETIS: {
#if defined(STRUMPACK_USE_PARMETIS)
        tree_ = parmetis_nested_dissection
          (A, comm_->comm(), true, perm_loc_, opts);
#else
        std::cerr << "ERROR: STRUMPACK was not configured with ParMetis support"
                  << std::endl;
        abort();
#endif
        break;
      }
      case ReorderingStrategy::PTSCOTCH: {
#if defined(STRUMPACK_USE_PTSCOTCH)
        int thread_level;
        MPI_Query_thread(&thread_level);
        if (thread_level != MPI_THREAD_MULTIPLE && comm_->is_root())
          std::cerr << "WARNING: MPI_THREAD_MULTIPLE might be required for PTSCOTCH"
                    << std::endl;
        tree_ = ptscotch_nested_dissection
          (A, comm_->comm(), true, perm_loc_, opts);
#else
        std::cerr << "ERROR: STRUMPACK was not configured with Scotch support"
                  << std::endl;
        abort();
#endif
        break;
      }
      case ReorderingStrategy::SPECTRAL: {
        std::cerr << "# ERROR: Parallel spectral ordering not yet implemented." << std::endl;
        return 1;
      }
      default: assert(true);
      }
      tree_.check();
      get_local_graphs(A);
      if (opts.reordering_method() == ReorderingStrategy::PARMETIS ||
          opts.reordering_method() == ReorderingStrategy::PTSCOTCH)
        build_local_tree(A);
      ltree_.check();
    }
    nested_dissection_print(opts, A.nnz());
    return 0;
  }

  template<typename scalar_t,typename integer_t> int
  MatrixReorderingMPI<scalar_t,integer_t>::set_permutation
  (const Opts_t& opts, const CSRMPI_t& A, const int* p, int base) {
    dist_ = A.dist();
    perm_loc_.assign(A.local_rows(), 0);
    auto Aseq = A.gather_graph();
    SeparatorTree<integer_t> global_sep_tree;
    // the whole permutation, only on the root, which builds the tree
    // from it (and postorders it, which all ranks then get)
    std::vector<integer_t> perm, iperm;
    if (Aseq) {
      const std::size_t n = A.size();
      perm.resize(n);
      iperm.resize(n);
      if (base == 0) std::copy(p, p+n, perm.data());
      else for (std::size_t i=0; i<n; i++) perm[i] = p[i] - base;
      global_sep_tree = build_sep_tree_from_perm
        (Aseq->ptr(), Aseq->ind(), perm, iperm);
      Aseq.reset();
    }
    scatter_perm(perm);
    perm = std::vector<integer_t>();
    iperm = std::vector<integer_t>();
    distribute_tree(global_sep_tree);
    get_local_graphs(A);
    nested_dissection_print(opts, A.nnz());
    return 0;
  }

  template<typename scalar_t,typename integer_t> void
  MatrixReorderingMPI<scalar_t,integer_t>::scatter_perm
  (const std::vector<integer_t>& perm) {
    const int P = comm_->size();
    if (dist_[P] > std::numeric_limits<int>::max())
      throw std::overflow_error
        ("MatrixReorderingMPI: an ordering on one rank for over 2^31 rows");
    std::vector<int> cnt(P), dsp(P);
    for (int p=0; p<P; p++) {
      cnt[p] = dist_[p+1] - dist_[p];
      dsp[p] = dist_[p];
    }
    MPI_Scatterv(perm.data(), cnt.data(), dsp.data(), mpi_type<integer_t>(),
                 perm_loc_.data(), int(perm_loc_.size()), mpi_type<integer_t>(),
                 0, comm_->comm());
  }

  template<typename scalar_t,typename integer_t> void
  MatrixReorderingMPI<scalar_t,integer_t>::distribute_tree
  (SeparatorTree<integer_t>& global_sep_tree) {
    const int P = comm_->size(), rank = comm_->rank();
    const int tag = 7341;
    // the top tree (2P-1 nodes) goes to all ranks
    integer_t ntop = 0;
    if (!rank) {
      tree_ = global_sep_tree.toptree(P);
      ntop = tree_.separators();
    }
    comm_->broadcast(ntop);
    if (rank) tree_ = SeparatorTree<integer_t>(ntop);
    tree_.broadcast(*comm_);
    // each rank only gets its own subtree, extracted on the root one
    // at a time
    if (!rank) {
      auto roots = global_sep_tree.subtree_roots(P);
      for (int p=1; p<P; p++)
        global_sep_tree.subtree_at(roots[p]).send(*comm_, p, tag);
      ltree_ = global_sep_tree.subtree_at(roots[0]);
    } else
      ltree_ = SeparatorTree<integer_t>::recv(*comm_, 0, tag);
    global_sep_tree = SeparatorTree<integer_t>();
  }

  template<typename scalar_t,typename integer_t> void
  MatrixReorderingMPI<scalar_t,integer_t>::relabel
  (const std::function<int(integer_t)>& owner,
   const std::function<integer_t(integer_t)>& g) {
    perm_loc_ = ask_owners(*comm_, perm_loc_, owner, g);
  }

  template<typename scalar_t,typename integer_t> RowPermLookup<integer_t>
  MatrixReorderingMPI<scalar_t,integer_t>::perm_lookup
  (const CSRMPI_t& A) const {
    const auto rank = comm_->rank();
    const integer_t lo = dist_[rank], hi = dist_[rank+1];
    if (A.begin_row() != lo || A.end_row() != hi)
      throw std::logic_error
        ("MatrixReorderingMPI: a matrix with other rows on this rank "
         "than the one reordered");
    // the other ranks' rows this rank's rows have nonzeros in
    std::vector<integer_t> rows;
    const auto ind = A.ind();
    for (integer_t j=0, nnz=A.local_nnz(); j<nnz; j++)
      if (ind[j] < lo || ind[j] >= hi) rows.push_back(ind[j]);
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    auto vals = ask_owners
      (*comm_, rows,
       [this](integer_t r) {
         return int(std::upper_bound(dist_.begin(), dist_.end(), r)
                    - dist_.begin() - 1); },
       [this, lo](integer_t r) { return perm_loc_[r - lo]; });
    return RowPermLookup<integer_t>
      (lo, hi, perm_loc_.data(), std::move(rows), std::move(vals));
  }

  template<typename scalar_t,typename integer_t> void
  MatrixReorderingMPI<scalar_t,integer_t>::set_local_iperm
  (const std::vector<std::pair<integer_t,integer_t>>& ranges,
   const std::function<std::pair<int,int>(integer_t)>& holders) {
    const int P = comm_->size(), rank = comm_->rank();
    const integer_t lo = dist_[rank], nloc = perm_loc_.size();
    // (new index, row) of each of this rank's rows, to every rank whose
    // ranges hold the new index
    std::vector<std::pair<int,int>> h(nloc);
    std::vector<int> scnt(P, 0), rcnt(P), sdsp(P, 0), rdsp(P, 0);
    for (integer_t r=0; r<nloc; r++) {
      h[r] = holders(perm_loc_[r]);
      for (int d=h[r].first; d<h[r].second; d++) scnt[d] += 2;
    }
    comm_->all_to_all(scnt.data(), 1, rcnt.data());
    std::size_t ns = 0, nr = 0;
    for (int p=0; p<P; p++) { ns += scnt[p]; nr += rcnt[p]; }
    if (std::max(ns, nr) > std::size_t(std::numeric_limits<int>::max()))
      throw std::overflow_error
        ("MatrixReorderingMPI: over 2^31 indices to exchange on one rank");
    for (int p=1; p<P; p++) {
      sdsp[p] = sdsp[p-1] + scnt[p-1];
      rdsp[p] = rdsp[p-1] + rcnt[p-1];
    }
    std::vector<integer_t> sbuf(ns), rbuf(nr);
    std::vector<std::size_t> pos(sdsp.begin(), sdsp.end());
    for (integer_t r=0; r<nloc; r++)
      for (int d=h[r].first; d<h[r].second; d++) {
        sbuf[pos[d]++] = perm_loc_[r];
        sbuf[pos[d]++] = lo + r;
      }
    h = std::vector<std::pair<int,int>>();
    comm_->all_to_allv(sbuf.data(), scnt.data(), sdsp.data(),
                       rbuf.data(), rcnt.data(), rdsp.data());
    iperm_loc_ = IndexWindow<integer_t>(ranges, -1);
    if (nr != 2 * iperm_loc_.size())
      throw std::logic_error
        ("MatrixReorderingMPI: " + std::to_string(nr/2) + " rows for the " +
         std::to_string(iperm_loc_.size()) + " new indices of this rank");
    for (std::size_t i=0; i<nr; i+=2) iperm_loc_[rbuf[i]] = rbuf[i+1];
    for (auto r : iperm_loc_.values())
      if (r < 0)
        throw std::logic_error
          ("MatrixReorderingMPI: a new index of this rank got no row");
  }

  template<typename scalar_t,typename integer_t> void
  MatrixReorderingMPI<scalar_t,integer_t>::separator_reordering
  (const Opts_t& opts, CSM_t& A, F_t* F,
   const std::function<int(integer_t)>& owner) {
    if (opts.compression() == CompressionType::NONE)
      return;
    const auto ranges = iperm_loc_.ranges();
    // the new order within the separators of this rank's fronts (a
    // distributed front's on each of its ranks)
    IndexWindow<integer_t> sorder(ranges, -1);
#pragma omp parallel
#pragma omp single
    F->partition_fronts(opts, A, sorder);
    for (auto i : sorder.values())
      if (i < 0)
        throw std::logic_error
          ("MatrixReorderingMPI: the separator reordering left out a "
           "new index of this rank's fronts");
    // perm = sorder o perm: a row's new index from a rank whose fronts
    // hold its old one
    relabel(owner, [&sorder](integer_t i) { return sorder[i]; });
    // iperm = iperm o sorder^-1, which a separator's indices, so each
    // range, keep among themselves
    IndexWindow<integer_t> ip(ranges, -1);
    for (auto& r : ranges)
      for (integer_t i=r.first; i<r.second; i++)
        ip[sorder[i]] = iperm_loc_[i];
    iperm_loc_ = std::move(ip);
#pragma omp parallel
#pragma omp single
    F->permute_CB(sorder);
  }

  template<typename scalar_t,typename integer_t> void
  MatrixReorderingMPI<scalar_t,integer_t>::get_local_graphs
  (const CSRMPI_t& A) {
    auto P = comm_->size();
    auto rank = comm_->rank();
    sub_graph_ranges.resize(P);
    dist_sep_ranges.resize(P);
    proc_dist_sep.resize(tree_.separators());
    for (integer_t sep=0, p_local=0, p_dist=0;
         sep<tree_.separators(); sep++) {
      if (tree_.is_leaf(sep)) {
        // sep is a leaf, so it is the local graph of proces p
        if (p_local == rank) dsep_leaf_ = sep;
        sub_graph_ranges[p_local] =
          std::make_pair(tree_.sizes[sep], tree_.sizes[sep+1]);
        proc_dist_sep[sep] = p_local++;
      } else {
        // sep was computed using distributed nested dissection,
        // assign it to process p_dist
        dist_sep_ranges[p_dist] =
          std::make_pair(tree_.sizes[sep], tree_.sizes[sep+1]);
        proc_dist_sep[sep] = p_dist++;
      }
    }
    sub_graph_range = sub_graph_ranges[rank];
    dist_sep_range = dist_sep_ranges[rank];
    auto perm = perm_lookup(A);
    my_sub_graph = A.get_sub_graph(perm, sub_graph_ranges);
    my_dist_sep = A.get_sub_graph(perm, dist_sep_ranges);
  }

  template<typename scalar_t,typename integer_t> void
  MatrixReorderingMPI<scalar_t,integer_t>::build_local_tree
  (const CSRMPI_t& A) {
    auto P = comm_->size();
    auto rank = comm_->rank();
    auto sub_n = my_sub_graph.size();
    auto sub_etree =
      spsymetree(my_sub_graph.ptr(), my_sub_graph.ptr()+1,
                 my_sub_graph.ind(), sub_n, sub_graph_range.first);
    std::vector<integer_t> iwork(sub_n), post(sub_n);
    auto seps = separators_from_etree(sub_etree, post);
    for (integer_t i = 0; i < sub_n; ++i) {
      const auto parent = sub_etree[i];
      iwork[post[i]] =
        (parent >= 0 && parent < sub_n) ? post[parent] : sub_n;
      }
      for (integer_t i = 0; i < sub_n; ++i) {
      sub_etree[i] = iwork[i];
    }
    ltree_ = SeparatorTree<integer_t>(seps);
    for (integer_t i=0; i<sub_n; i++) {
      iwork[post[i]] = i;
      post[i] += sub_graph_range.first;
    }
    my_sub_graph.permute_local
      (post, iwork, sub_graph_range.first, sub_graph_range.second);
    // perm = post o perm: a row's new index from the rank whose subgraph
    // holds its old one, which postordered it (the distributed
    // separators keep theirs)
    std::vector<std::tuple<integer_t,integer_t,int>> sub;
    for (int p=0; p<P; p++)
      if (sub_graph_ranges[p].first < sub_graph_ranges[p].second)
        sub.emplace_back(sub_graph_ranges[p].first,
                         sub_graph_ranges[p].second, p);
    std::sort(sub.begin(), sub.end());
    const auto slo = sub_graph_range.first, shi = sub_graph_range.second;
    relabel
      ([&sub, rank](integer_t i) {
         auto k = std::upper_bound
           (sub.begin(), sub.end(), std::make_tuple
            (i, std::numeric_limits<integer_t>::max(), 0)) - sub.begin();
         return (k && i < std::get<1>(sub[k-1])) ?
           std::get<2>(sub[k-1]) : int(rank); },
       [&post, slo, shi](integer_t i) {
         return (i >= slo && i < shi) ? post[i - slo] : i; });
  }

  template<typename scalar_t,typename integer_t> void
  MatrixReorderingMPI<scalar_t,integer_t>::clear_tree_data() {
    MatrixReordering<scalar_t,integer_t>::clear_tree_data();
    ltree_ = SeparatorTree<integer_t>();
    my_sub_graph = CSRGraph<integer_t>();
    my_dist_sep = CSRGraph<integer_t>();
  }

  template<typename scalar_t,typename integer_t> void
  MatrixReorderingMPI<scalar_t,integer_t>::nested_dissection_print
  (const Opts_t& opts, integer_t nnz) const {
    if (opts.verbose()) {
      auto total_separators =
        comm_->all_reduce(ltree_.separators(), MPI_SUM) +
        std::max(integer_t(0), tree_.separators() - comm_->size());
      integer_t local_levels;
      if (dsep_leaf_ != -1)
        local_levels = ltree_.levels() + tree_.level(dsep_leaf_) - 1;
      else local_levels = tree_.levels();
      integer_t max_level = comm_->all_reduce(local_levels, MPI_MAX);
      if (comm_->is_root())
        MatrixReordering<scalar_t,integer_t>::nested_dissection_print
          (opts, n_, nnz, max_level, total_separators, true);
    }
  }

  // explicit template instantiations
  template class MatrixReorderingMPI<float,int>;
  template class MatrixReorderingMPI<double,int>;
  template class MatrixReorderingMPI<std::complex<float>,int>;
  template class MatrixReorderingMPI<std::complex<double>,int>;

  template class MatrixReorderingMPI<float,long int>;
  template class MatrixReorderingMPI<double,long int>;
  template class MatrixReorderingMPI<std::complex<float>,long int>;
  template class MatrixReorderingMPI<std::complex<double>,long int>;

  template class MatrixReorderingMPI<float,long long int>;
  template class MatrixReorderingMPI<double,long long int>;
  template class MatrixReorderingMPI<std::complex<float>,long long int>;
  template class MatrixReorderingMPI<std::complex<double>,long long int>;

} // end namespace strumpack
