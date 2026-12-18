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
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "misc/Tools.hpp"
#include "misc/TaskTimer.hpp"
#include "clustering/Clustering.hpp"
#include "BPACKMatrix.hpp"
#include "BPACKWrapper.hpp"

namespace strumpack {

  namespace bpack {

    template<typename T> struct KernelCommPtrs {
      const kernel::Kernel<T>* K;
      const MPIComm* c;
    };

    namespace {
      // The output of an H2 extraction (alldat_loc), a buffer the thread
      // keeps over the calls: ButterflyPACK writes every entry, and into a
      // fresh allocation each call its pages faulted in again as it wrote
      // them (about half the speed of warm memory, Poisson 400^3 on 64
      // GPUs).  Above 1 GB, or nested on a thread, a buffer of its own.
      template<typename scalar_t> class ExtractionOutput {
      public:
        explicit ExtractionOutput(std::int64_t n) {
          const std::size_t m = std::max<std::int64_t>(n, 1),
            keep = (std::size_t(1) << 30) / sizeof(scalar_t);
          auto& s = slot();
          if (!s.busy && m <= keep) {
            s.busy = true;
            held_ = &s;
            if (m > s.cap) {
              s.cap = std::min(keep, std::max(m, s.cap + s.cap/4));
              s.p.reset(new scalar_t[s.cap]);
            }
            data_ = s.p.get();
          } else {
            own_.reset(new scalar_t[m]);
            data_ = own_.get();
          }
        }
        ~ExtractionOutput() { if (held_) held_->busy = false; }
        ExtractionOutput(const ExtractionOutput&) = delete;
        ExtractionOutput& operator=(const ExtractionOutput&) = delete;
        scalar_t* get() const { return data_; }
      private:
        struct Slot {
          std::unique_ptr<scalar_t[]> p;
          std::size_t cap = 0;
          bool busy = false;
        };
        static Slot& slot() { thread_local Slot s; return s; }
        Slot* held_ = nullptr;
        std::unique_ptr<scalar_t[]> own_;
        scalar_t* data_ = nullptr;
      };
    }

    /**
     * Routine used to pass to the fortran code to compute a selected
     * element of a kernel. The kernel argument needs to be a pointer
     * to a strumpack::kernel object.
     *
     * \param i row coordinate of element to be computed from the
     * kernel
     * \param i column coordinate of element to be computed from the
     * kernel
     * \param v output, kernel value
     * \param kernel pointer to Kernel object
     */
    template<typename scalar_t> void BPACK_kernel_evaluation
    (int* i, int* j, scalar_t* v, C2Fptr KC) {
      const auto& K = *(static_cast<KernelCommPtrs<scalar_t>*>(KC)->K);
      *v = K.eval(*i-1, *j-1);
    }

    template<typename scalar_t> void BPACK_kernel_block_evaluation
    (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
     int* allrows, int* allcols, scalar_t* alldat_loc,
     int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
     C2Fptr KC) {
      auto temp = static_cast<KernelCommPtrs<scalar_t>*>(KC);
      const auto& K = *(temp->K);
      const auto& comm = *(temp->c);
      auto data = alldat_loc;
      for (int isec=0, r0=0, c0=0; isec<*Ninter; isec++) {
        auto m = rowids[isec];
        auto n = colids[isec];
        auto p0 = pmaps[2*(*Npmap)+pgids[isec]];
        assert(pmaps[pgids[isec]] == 1);          // prows == 1
        assert(pmaps[(*Npmap)+pgids[isec]] == 1); // pcols == 1
        if (comm.rank() == p0) {
          for (int c=0; c<n; c++) {
            auto col = std::abs(allcols[c0+c])-1;
            for (int r=0; r<m; r++)
              data[r+c*m] = K.eval(allrows[r0+r]-1, col);
          }
          data += m*n;
        }
        r0 += m;
        c0 += n;
      }
    }

    template<typename scalar_t> void BPACK_element_evaluation
    (int* i, int* j, scalar_t* v, C2Fptr elem) {
      *v = static_cast<std::function<scalar_t(int,int)>*>
        (elem)->operator()(*i-1, *j-1);
    }

    template<typename scalar_t> void BPACK_block_evaluation
    (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
     int* allrows, int* allcols, scalar_t* alldat_loc,
     int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
     C2Fptr AC) {
      using DistMW_t = DistributedMatrixWrapper<scalar_t>;
      auto temp = static_cast<AelemCommPtrs<scalar_t>*>(AC);
      if (!temp->gl)
        throw std::logic_error
          ("BPACK_block_evaluation: entries asked for after the factorization"
           " released the grids (BPACKMatrix::factor)");
      std::vector<std::vector<std::size_t>> I(*Ninter), J(*Ninter);
      std::vector<DistMW_t> B(*Ninter);
      auto& comm = *(temp->c);
      auto rank = comm.rank();
      auto data = alldat_loc;
      for (int isec=0, r0=0, c0=0; isec<*Ninter; isec++) {
        auto m = rowids[isec];
        auto n = colids[isec];
        I[isec].reserve(m);
        J[isec].reserve(n);
        for (int i=0; i<m; i++)
          I[isec].push_back(allrows[r0+i]-1);
        for (int i=0; i<n; i++)
          J[isec].push_back(std::abs(allcols[c0+i])-1);
        auto p0 = pmaps[2*(*Npmap)+pgids[isec]];
        assert(pmaps[pgids[isec]] == 1);          // prows == 1
        assert(pmaps[(*Npmap)+pgids[isec]] == 1); // pcols == 1
        B[isec] = DistMW_t(rank == p0 ? temp->gl : temp->g0, m, n, data);
        r0 += m;
        c0 += n;
        if (rank == p0) data += m*n;
      }
      ExtractionMeta e
        {nullptr, *Ninter, *Nallrows, *Nallcols,
         allrows, allcols, rowids, colids, pgids, *Npmap, pmaps,
         *Nalldat_loc};
      temp->Aelem->operator()(I, J, B, e);
    }

    // The sketched blocks (BPACK_set_sketch_callbacks), unpacked for the
    // front's delem_sketch_t: 0-based indices and Omega entries, each
    // request's sketch wrapped on its owner (1 x 1 grids, as the blocks)
    // A sketch callback's requests, 0-based: indices and Omega entries
    inline void unpack_sketch_requests
    (int ns, const int* allrows, const int* allcols, const int* rowids,
     const int* colids, const int* sketchdim, const int* omegaidx,
     const int* omega_row, const int* omega_dest, const double* omega_val,
     std::vector<std::vector<std::size_t>>& I,
     std::vector<std::vector<std::size_t>>& J, std::vector<SketchOmega>& W) {
      I.assign(ns, {});
      J.assign(ns, {});
      W.assign(ns, {});
      for (int isec=0, r0=0, c0=0, e0=0; isec<ns; isec++) {
        const int m = rowids[isec], n = colids[isec];
        I[isec].reserve(m);
        J[isec].reserve(n);
        for (int i=0; i<m; i++)
          I[isec].push_back(allrows[r0+i]-1);
        for (int i=0; i<n; i++)
          J[isec].push_back(std::abs(allcols[c0+i])-1);
        auto& w = W[isec];
        w.d = sketchdim[isec];
        w.row.resize(omegaidx[isec]);
        w.dest.resize(omegaidx[isec]);
        w.val.assign(omega_val + e0, omega_val + e0 + omegaidx[isec]);
        for (int e=0; e<omegaidx[isec]; e++) {
          w.row[e] = omega_row[e0+e] - 1;
          w.dest[e] = omega_dest[e0+e] - 1;
        }
        r0 += m;
        c0 += n;
        e0 += omegaidx[isec];
      }
    }

    template<typename scalar_t, bool transposed> void BPACK_sketch_evaluation
    (int* Nsketch, int* Nallrows, int* Nallcols, std::int64_t* Nallomega,
     std::int64_t* Nalldat_loc, int* allrows, int* allcols, int* rowids,
     int* colids, int* sketchdim, int* omegaidx, int* omega_row,
     int* omega_dest, double* omega_val, scalar_t* alldat_loc, int* pgids,
     int* Npmap, int* pmaps, C2Fptr AC) {
      using DistMW_t = DistributedMatrixWrapper<scalar_t>;
      auto temp = static_cast<AelemCommPtrs<scalar_t>*>(AC);
      if (!temp->gl)
        throw std::logic_error
          ("BPACK_sketch_evaluation: entries asked for after the factorization"
           " released the grids (BPACKMatrix::factor)");
      const int ns = *Nsketch;
      std::vector<std::vector<std::size_t>> I, J;
      std::vector<SketchOmega> W;
      unpack_sketch_requests(ns, allrows, allcols, rowids, colids, sketchdim,
                             omegaidx, omega_row, omega_dest, omega_val,
                             I, J, W);
      std::vector<DistMW_t> Y(ns);
      std::vector<int> owner(ns);
      auto rank = temp->c->rank();
      auto data = alldat_loc;
      for (int isec=0; isec<ns; isec++) {
        const int n = colids[isec], d = sketchdim[isec];
        auto p0 = pmaps[2*(*Npmap)+pgids[isec]];
        owner[isec] = p0;
        Y[isec] = DistMW_t(rank == p0 ? temp->gl : temp->g0, d, n, data);
        if (rank == p0) data += std::int64_t(d)*n;
      }
      temp->Asketch->operator()(I, J, W, Y, owner, transposed);
    }

    // The device block callback (BPACK_set_block_device_callback): the
    // blocks' indices, 0-based, and their device places handed on
    template<typename scalar_t> void BPACK_block_evaluation_device
    (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
     int* allrows, int* allcols, int* rowids, int* colids, void** dout,
     std::int64_t* ldo, void* stream, int* done, C2Fptr AC) {
      auto temp = static_cast<AelemCommPtrs<scalar_t>*>(AC);
      *done = 0;
      if (!temp->Aelem_device) return;
      const int ni = *Ninter;
      std::vector<std::vector<std::size_t>> I(ni), J(ni);
      std::vector<SketchTarget> B(ni);
      for (int isec=0, r0=0, c0=0; isec<ni; isec++) {
        const int m = rowids[isec], n = colids[isec];
        I[isec].reserve(m);
        J[isec].reserve(n);
        for (int i=0; i<m; i++)
          I[isec].push_back(allrows[r0+i]-1);
        for (int i=0; i<n; i++)
          J[isec].push_back(std::abs(allcols[c0+i])-1);
        B[isec] = {dout[isec], ldo[isec]};
        r0 += m;
        c0 += n;
      }
      if (temp->Aelem_device->operator()(I, J, B, stream)) *done = 1;
    }

    // The device sketch callback (BPACK_set_sketch_device_callback): the
    // requests unpacked as above, their device places handed on
    template<typename scalar_t> void BPACK_sketch_evaluation_device
    (int* Nsketch, int* Nallrows, int* Nallcols, std::int64_t* Nallomega,
     int* allrows, int* allcols, int* rowids, int* colids, int* sketchdim,
     int* omegaidx, int* omega_row, int* omega_dest, double* omega_val,
     void** dout, std::int64_t* ldo, int* transposed, void* stream,
     int* done, C2Fptr AC) {
      auto temp = static_cast<AelemCommPtrs<scalar_t>*>(AC);
      *done = 0;
      if (!temp->Asketch_device) return;
      const int ns = *Nsketch;
      std::vector<std::vector<std::size_t>> I, J;
      std::vector<SketchOmega> W;
      unpack_sketch_requests(ns, allrows, allcols, rowids, colids, sketchdim,
                             omegaidx, omega_row, omega_dest, omega_val,
                             I, J, W);
      std::vector<SketchTarget> Y(ns);
      for (int isec=0; isec<ns; isec++) Y[isec] = {dout[isec], ldo[isec]};
      if (temp->Asketch_device->operator()(I, J, W, *transposed != 0, Y, stream))
        *done = 1;
    }

    template<typename scalar_t> void BPACK_block_evaluation_seq
    (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
     int* allrows, int* allcols, scalar_t* alldat_loc,
     int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
     C2Fptr f) {
      using DenseMW_t = DenseMatrixWrapper<scalar_t>;
      std::vector<std::vector<std::size_t>> I(*Ninter), J(*Ninter);
      std::vector<DenseMW_t> B(*Ninter);
      auto data = alldat_loc;
      for (int isec=0, r0=0, c0=0; isec<*Ninter; isec++) {
        auto m = rowids[isec];
        auto n = colids[isec];
        I[isec].reserve(m);
        J[isec].reserve(n);
        for (int i=0; i<m; i++)
          I[isec].push_back(allrows[r0+i]-1);
        for (int i=0; i<n; i++)
          J[isec].push_back(std::abs(allcols[c0+i])-1);
        B[isec] = DenseMW_t(m, n, data, m);
        r0 += m;
        c0 += n;
        data += m*n;
      }
      ExtractionMeta e
        {nullptr, *Ninter, *Nallrows, *Nallcols,
         allrows, allcols, rowids, colids, pgids, *Npmap, pmaps,
         *Nalldat_loc};
      static_cast<typename BPACKMatrix<scalar_t>::elem_blocks_t*>
        (f)->operator()(I, J, B, e);
    }


    template<typename scalar_t> BPACKMatrix<scalar_t>::BPACKMatrix
    (const MPIComm& c, kernel::Kernel<real_t>& K, const opts_t& opts) {
      rows_ = cols_ = K.n();
      structured::ClusterTree tree(rows_);
      if (opts.geo() == 1)
        tree = binary_tree_clustering
          (opts.clustering_algorithm(), K.data(),
           K.permutation(), opts.leaf_size());
      else tree.refine(opts.leaf_size());
      int min_lvl = 2 + std::ceil(std::log2(c.size()));
      lvls_ = std::max(min_lvl, tree.levels());
      tree.expand_complete_levels(lvls_);
      leafs_ = tree.template leaf_sizes<int>();
      c_ = &c;
      Fcomm_ = MPI_Comm_c2f(c_->comm());
      options_init(opts);
      perm_.resize(rows_);
      BPACK_set_I_option<scalar_t>(options_, "knn", opts.knn_hodlrbf());
      BPACK_set_I_option<scalar_t>(options_, "RecLR_leaf", opts.lr_leaf());
      if (opts.geo() == 1) {
        // do not pass any neighbor info to ButterflyPACK
        BPACK_set_I_option<scalar_t>(options_, "nogeo", 1);
        BPACK_construct_init<scalar_t,real_t>
          (rows_, 0, nullptr, nullptr, lvls_-1, leafs_.data(), perm_.data(),
           lrows_, ho_bf_, options_, stats_, msh_, kerquant_, ptree_,
           nullptr, nullptr, nullptr);
      } else {
        BPACK_set_I_option<scalar_t>(options_, "Nmin_leaf", opts.leaf_size());
        BPACK_set_I_option<scalar_t>(options_, "xyzsort", 1);
        BPACK_set_I_option<scalar_t>(options_, "nogeo", 0);
        // pass the data points to ButterflyPACK, let ButterflyPACK
        // figure out the permutation etc
        int root_size = rows_;
        BPACK_construct_init<scalar_t,real_t>
          (rows_, K.d(), K.data().data(), nullptr, 0, &root_size,
           perm_.data(), lrows_, ho_bf_, options_, stats_, msh_,
           kerquant_, ptree_, nullptr, nullptr, nullptr);
      }
      if (opts.verbose())
        BPACK_printoptions<scalar_t>(options_, ptree_);
      perm_init();
      dist_init();
      KernelCommPtrs<real_t> KC{&K, c_};
      BPACK_construct_element_compute<scalar_t>
        (ho_bf_, options_, stats_, msh_, kerquant_,
         ptree_, &(BPACK_kernel_evaluation<scalar_t>),
         &(BPACK_kernel_block_evaluation<scalar_t>), &KC);
      // if (opts.geo() != 1) {
      //   K.permutation() = perm();
      //   K.permute();
      // }
    }

    template<typename scalar_t> BPACKMatrix<scalar_t>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const std::function<scalar_t(int i, int j)>& Aelem,
     const opts_t& opts) : BPACKMatrix<scalar_t>(c, tree, opts) {
      // 1 = block extraction, 0 = element
      BPACK_set_I_option<scalar_t>(options_, "elem_extract", 0);
      BPACK_construct_element_compute<scalar_t>
        (ho_bf_, options_, stats_, msh_, kerquant_,
         ptree_, &(BPACK_element_evaluation<scalar_t>), nullptr,
         const_cast<std::function<scalar_t(int i, int j)>*>(&Aelem));
    }

    template<typename scalar_t> BPACKMatrix<scalar_t>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const elem_blocks_t& Aelem, const opts_t& opts)
      : BPACKMatrix<scalar_t>(c, tree, opts) {
      // 1 = block extraction, 0 = element
      BPACK_set_I_option<scalar_t>(options_, "elem_extract", 1);
      BPACK_construct_element_compute<scalar_t>
        (ho_bf_, options_, stats_, msh_, kerquant_,
         ptree_, nullptr, &(BPACK_block_evaluation_seq<scalar_t>),
         const_cast<elem_blocks_t*>(&Aelem));
    }

    template<typename scalar_t> BPACKMatrix<scalar_t>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const mult_t& Amult, const opts_t& opts)
      : BPACKMatrix<scalar_t>(c, tree, opts) {
      compress(Amult);
    }

    template<typename scalar_t> BPACKMatrix<scalar_t>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const opts_t& opts, const BPACKMatrix* process_tree_owner) {
      rows_ = cols_ = tree.size;
      structured::ClusterTree full_tree(tree);
      int min_lvl = 2 + std::ceil(std::log2(c.size()));
      lvls_ = std::max(min_lvl, full_tree.levels());
      full_tree.expand_complete_levels(lvls_);
      leafs_ = full_tree.template leaf_sizes<int>();
      c_ = &c;
      if (c_->is_null()) return;
      Fcomm_ = MPI_Comm_c2f(c_->comm());
      options_init(opts, process_tree_owner);
      perm_.resize(rows_);
      BPACK_construct_init<scalar_t,real_t>
        (rows_, 0, nullptr, nullptr, lvls_-1, leafs_.data(), perm_.data(),
         lrows_, ho_bf_, options_, stats_, msh_, kerquant_, ptree_,
         nullptr, nullptr, nullptr);
      perm_init();
      dist_init();
    }

    template<typename scalar_t> BPACKMatrix<scalar_t>::BPACKMatrix
    (const MPIComm& c, int n, const real_t* coords, int d,
     const opts_t& opts, const BPACKMatrix* process_tree_owner) {
      if (!opts.use_h2())
        throw std::invalid_argument
          ("BPACKMatrix: the coordinate constructor needs opts.use_h2()");
      if (d < 1 || d > 3)
        throw std::invalid_argument
          ("BPACKMatrix: an H2 takes 1 to 3 dimensional points");
      rows_ = cols_ = n;
      h2_ = true;
      h2_dim_ = d;
      h2_compression_only_ = opts.compression_only();
      c_ = &c;
      if (c_->is_null()) return;
      Fcomm_ = MPI_Comm_c2f(c_->comm());
      options_init(opts, process_tree_owner);
      perm_.resize(rows_);
      // format 7 reads the points and ignores nlevel and the tree: it builds
      // its own Morton tree and hands back the permutation and this rank's
      // row count
      int root_size = rows_;
      BPACK_construct_init<scalar_t,real_t>
        (rows_, d, const_cast<real_t*>(coords), nullptr, 0, &root_size,
         perm_.data(), lrows_, ho_bf_, options_, stats_, msh_, kerquant_,
         ptree_, nullptr, nullptr, nullptr);
      perm_init();
      dist_init();
      h2_redist_init();
    }

    template<typename integer_t> struct AdmInfo {
      std::pair<std::vector<int>,std::vector<int>> maps;
      const DenseMatrix<bool>* adm;
    };

    // template<typename integer_t> void BPACK_admissibility_query
    // (int* m, int* n, int* admissible, C2Fptr fdata) {
    //   auto& info = *static_cast<AdmInfo<integer_t>*>(fdata);
    //   auto& adm = *(info.adm);
    //   auto& map0 = info.maps.first;
    //   auto& map1 = info.maps.second;
    //   int r = *m - 1, c = *n - 1;
    //   bool a = true;
    //   for (int j=map0[c]; j<=map1[c] && a; j++)
    //     for (int i=map0[r]; i<=map1[r] && a; i++)
    //       a = a && adm(i, j);
    //   *admissible = a;
    // }

    template<typename scalar_t> template<typename integer_t>
    BPACKMatrix<scalar_t>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const CSRGraph<integer_t>& graph, const opts_t& opts,
     const BPACKMatrix* process_tree_owner) {
      rows_ = cols_ = tree.size;
      structured::ClusterTree full_tree(tree);
      int min_lvl = 2 + std::ceil(std::log2(c.size()));
      lvls_ = std::max(min_lvl, full_tree.levels());
      full_tree.expand_complete_levels(lvls_);
      leafs_ = full_tree.template leaf_sizes<int>();
      c_ = &c;
      if (c_->is_null()) return;
      Fcomm_ = MPI_Comm_c2f(c_->comm());
      options_init(opts, process_tree_owner);
      perm_.resize(rows_);
      BPACK_set_I_option<scalar_t>(options_, "nogeo", 3);
      int knn = opts.knn_hodlrbf();
      BPACK_set_I_option<scalar_t>(options_, "knn", knn);
      DenseMatrix<int> nns(knn, rows_);
      { TIMER_TIME(TaskType::NEIGHBOR_SEARCH, 0, t_knn);
        nns.fill(0);
        int B = std::max(1, (rows_ + params::num_threads - 1) / params::num_threads);
#pragma omp parallel for schedule(static, 1)
        for (int lo=0; lo<rows_; lo+=B) {
          std::vector<bool> mark(rows_, false);
          std::vector<int> q(knn+1);
          for (int i=lo; i<std::min(lo+B, rows_); i++) {
            int qfront = 0, qback = 0, nn = 0;
            q[qback++] = i;
            mark[i] = true;
            while (nn < knn && qfront < qback) {
              auto k = q[qfront++];
              const auto hi = graph.ind() + graph.ptr(k+1);
              for (auto pl=graph.ind()+graph.ptr(k); pl!=hi; pl++) {
                auto l = *pl;
                if (!mark[l]) {
                  nns(nn++, i) = l+1; // found a new neighbor
                  if (nn == knn) break;
                  mark[l] = true;
                  q[qback++] = l;
                }
              }
            }
            for (int l=0; l<qback; l++) mark[q[l]] = false;
          }
        }
      }
      { TIMER_TIME(TaskType::CONSTRUCT_INIT, 0, t_construct_h);
        BPACK_construct_init<scalar_t,real_t>
          (rows_, 0, nullptr, nns.data(), lvls_-1, leafs_.data(), perm_.data(),
           lrows_, ho_bf_, options_, stats_, msh_, kerquant_, ptree_,
           nullptr, nullptr, nullptr);
      }
      perm_init();
      dist_init();
    }


    std::unique_lock<std::recursive_mutex> gpu_call_lock(bool gpu) {
      static std::recursive_mutex m;
      return gpu ? std::unique_lock<std::recursive_mutex>(m)
        : std::unique_lock<std::recursive_mutex>();
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::options_init
    (const opts_t& opts, const BPACKMatrix* process_tree_owner) {
      gpu_ = opts.use_gpu() > 0;
      if (process_tree_owner) {
        int comparison = MPI_UNEQUAL;
        if (!process_tree_owner->process_tree_)
          throw std::invalid_argument("Cannot share an empty process tree");
        MPI_Comm_compare(c_->comm(), process_tree_owner->c_->comm(), &comparison);
        if (comparison != MPI_IDENT && comparison != MPI_CONGRUENT)
          throw std::invalid_argument
            ("Process-tree sharing requires the same ordered MPI group");
        process_tree_ = process_tree_owner->process_tree_;
      } else process_tree_ = BPACK_shared_process_tree<scalar_t>(*c_);
      ptree_ = process_tree_.get();

      // Matrix-specific data remain private to this block.
      BPACK_createoptions<scalar_t>(options_);
      BPACK_createstats<scalar_t>(stats_);

      // set hodlr options
      BPACK_set_I_option<scalar_t>(options_, "verbosity", opts.verbose() ? 2 : -2);
      // BPACK_set_I_option<scalar_t>(options_, "Nbundle", 8);
      // BPACK_set_I_option<scalar_t>(options_, "rmax", 10000);
      BPACK_set_I_option<scalar_t>(options_, "nogeo", 1);
      BPACK_set_I_option<scalar_t>(options_, "Nmin_leaf", rows_);
      // set RecLR_leaf to 2 for RRQR at bottom level of Hierarchical BACA
      BPACK_set_I_option<scalar_t>(options_, "RecLR_leaf", opts.lr_leaf()); // 5 = new version of BACA
      BPACK_set_I_option<scalar_t>(options_, "BACA_Batch", opts.BACA_block_size());
      BPACK_set_I_option<scalar_t>(options_, "xyzsort", 0);
      BPACK_set_I_option<scalar_t>(options_, "elem_extract", 1); // block extraction
      // set ErrFillFull to 1 to check acc for extraction code
      //BPACK_set_I_option<scalar_t>(options_, "ErrFillFull", opts.verbose() ? 1 : 0);
      BPACK_set_I_option<scalar_t>(options_, "ErrFillFull", 0);
      BPACK_set_I_option<scalar_t>(options_, "rank0", opts.rank_guess());
      BPACK_set_I_option<scalar_t>(options_, "less_adapt", opts.less_adapt()); // 0 or 1
      // (-1, the H2 family's auto, is resolved by the front for F12 and
      // F21; anywhere else it is 0)
      BPACK_set_I_option<scalar_t>(options_, "forwardN15flag", std::max(0, opts.BF_entry_n15())); // 0, 1, 2, 3
      // forwardN15flag 3 (tree-based adaptive sampling) runs with pattern
      // computation 1, and ButterflyPACK only asserts that in debug builds,
      // so a Release run would silently sample with the default pat_comp 3
      if (opts.BF_entry_n15() == 3)
        BPACK_set_I_option<scalar_t>(options_, "pat_comp", 1);
      BPACK_set_I_option<scalar_t>(options_, "cpp", 1);
      BPACK_set_D_option<scalar_t>(options_, "sample_para", opts.BF_sampling_parameter());
      BPACK_set_D_option<scalar_t>(options_, "sample_para_outer", opts.BF_sampling_parameter());
      BPACK_set_D_option<scalar_t>(options_, "rankrate", opts.rank_rate());
      if (opts.butterfly_levels() > 0)
        BPACK_set_I_option<scalar_t>(options_, "LRlevel", opts.butterfly_levels());
      BPACK_set_D_option<scalar_t>(options_, "tol_comp", opts.rel_tol());
      BPACK_set_D_option<scalar_t>(options_, "tol_rand", opts.rel_tol());
      BPACK_set_D_option<scalar_t>(options_, "tol_Rdetect", 0.1*opts.rel_tol());
      // (set only when used: ButterflyPACK without its GPU backend
      // does not know the option)
      if (opts.use_gpu() > 0)
        BPACK_set_I_option<scalar_t>(options_, "HODLR_use_gpu", opts.use_gpu());
      if (opts.use_h2()) {
        // H2 (format 7) overrides what does not apply to it.  It clusters the
        // points itself, so Nmin_leaf is a real leaf size here rather than
        // rows_, and nogeo stays 0; sym=0 needs the unstructured backend;
        // entries come through the block callback (elem_extract 2), and
        // c_bpack_factor does the compression, either alone (precon 2) or
        // with the factorization.
        BPACK_set_I_option<scalar_t>(options_, "format", 7);
        BPACK_set_I_option<scalar_t>(options_, "sym", 0);
        BPACK_set_I_option<scalar_t>(options_, "H2_unstructured", 1);
        BPACK_set_I_option<scalar_t>(options_, "nogeo", 0);
        // An H2 refuses a leaf larger than the matrix, and a front's
        // separator can be smaller than the leaf size the options ask for.
        // The leaf also fixes the tree's depth: ButterflyPACK counts the
        // doublings of llround(Nmin_leaf^(1/dim)) that still fit in
        // llround(N^(1/dim)) (calc_num_levels in core/butterfly_init.hpp) and
        // only ever makes the tree deeper afterwards.  One level -- the root
        // its own leaf -- leaves no level-1 transition, so the root box's
        // Schur complement is never assembled and the factorization throws
        // "Root box schur complement not allocated".  Shrink the leaf until
        // the tree has two levels, which needs
        // llround(leaf^(1/dim)) <= llround(N^(1/dim)) / 2.  Measured: a 3D
        // H2 of N points and leaf L needs N >= 2^dim * L, so 343 points with
        // leaf 64 died while 512 did not.  Fronts large enough for the leaf
        // they asked for are untouched.  Below about 2^(2 dim) points no leaf
        // gives two levels; such a front is far smaller than any separator
        // an H2 front is built from.
        int h2_leaf = std::min(opts.leaf_size(), rows_);
        const int h2_dim = h2_dim_ > 0 ? h2_dim_ : 3;
        const std::int64_t g =
          std::int64_t(std::llround(std::pow(double(rows_), 1. / h2_dim)));
        std::int64_t gl = std::min<std::int64_t>
          (std::llround(std::pow(double(h2_leaf), 1. / h2_dim)), g / 2);
        if (gl >= 2) {
          std::int64_t shrunk = 1;
          for (int i=0; i<h2_dim; i++) shrunk *= gl;
          h2_leaf = int(std::min<std::int64_t>(shrunk, h2_leaf));
        }
        BPACK_set_I_option<scalar_t>(options_, "Nmin_leaf", h2_leaf);
        // 1: the blocks are fetched in rounds, one collective callback call
        // each, as the HODLR path does.  With 2 an H2 calls the callback from
        // every thread as it needs an entry, and this caller's is not
        // re-entrant: it extracts from the children's contribution blocks
        // and, for F22, from the Schur complement, both through ButterflyPACK.
        BPACK_set_I_option<scalar_t>(options_, "elem_extract", 1);
        BPACK_set_I_option<scalar_t>(options_, "precon",
                                     opts.compression_only() ? 2 : 1);
        // ButterflyPACK leaves these at defaults that suit its own drivers;
        // a sweep of all five on a 200^3 Poisson front (4 ranks, one GPU
        // node, 1e-3) picked this configuration.  The streamed sketch with
        // the lazy Schur takes 9% off F11's factorization (12.8 -> 11.7 s a
        // rank) and 1.8% off the peak memory, and LU with partial pivoting
        // for the X_RR pivots another 0.6% of memory at no cost in time;
        // none of them changes the ranks or the preconditioner's quality.
        // They are also the three H2_partial requires, so they stay fixed
        // rather than becoming knobs.  H2_lazy_schur=2 only validates
        // together with H2_use_sketch=2.
        BPACK_set_I_option<scalar_t>(options_, "H2_use_sketch", 2);
        BPACK_set_I_option<scalar_t>(options_, "H2_lazy_schur", 2);
        BPACK_set_I_option<scalar_t>(options_, "H2_XRR_factor", 1);
        // the two that are worth tuning per problem: lossy factors (GPU
        // only) and the ID proxy mode, both off by default
        // (2 compresses the dense fronts only, not the H2 fronts)
        BPACK_set_I_option<scalar_t>(options_, "H2_compress_factors",
                                     opts.H2_compress_factors() == 1 ? 1 : 0);
        BPACK_set_I_option<scalar_t>(options_, "H2_ID_proxy",
                                     opts.H2_ID_proxy());
        // H2_partial: F11 is the leading n11 points, F22 the rest, and the
        // object serves the Schur complement of F22 instead of factoring it.
        // All three H2_ID_proxy modes work here (ButterflyPACK 99f9b43); the
        // requirement is the tree-order handle from c_bpack_construct_init,
        // which the H2 constructor below uses.
        if (opts.H2_partial() > 0) {
          if (opts.H2_partial() >= rows_)
            throw std::invalid_argument
              ("H2_partial must be smaller than the matrix: F22 would be empty");
          BPACK_set_I_option<scalar_t>(options_, "H2_partial", opts.H2_partial());
          h2_partial_ = opts.H2_partial();
        }
        // An absolute tolerance for the IDs: ButterflyPACK's rank rule is
        // |R_kk| > max(tol_comp |R_11|, tol_comp H2_s_op), so an absolute
        // floor of abs_tol is H2_s_op = abs_tol / tol_comp.  abs_tol 0
        // (the H2 default) leaves the floor off, as ButterflyPACK does.
        BPACK_set_D_option<scalar_t>
          (options_, "H2_s_op", opts.abs_tol() > 0 && opts.rel_tol() > 0
           ? double(opts.abs_tol()) / double(opts.rel_tol()) : 0.);
        if (opts.use_gpu() > 0) {
          // the H2 backend, not the HODLR one: BPACK_gpu_check_options
          // requires format 1, so leaving HODLR_use_gpu set would stop the run
          BPACK_set_I_option<scalar_t>(options_, "HODLR_use_gpu", 0);
          BPACK_set_I_option<scalar_t>(options_, "H2_use_gpu", opts.use_gpu());
          // A compression-only H2 (a four-block front's F22) serves a
          // one-rank caller's host blocks from the device: its values from
          // the blocks the compression kept there, downloaded once.  The
          // host path computes them no faster and then packs, routes and
          // unpacks them on the one rank (Poisson 200^3, 4 ranks: those
          // three were 90 of the 124 rank-s the children's blocks took).
          if (opts.compression_only())
            BPACK_set_I_option<scalar_t>(options_, "H2_extract", 1);
        }
      }
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::set_sampling_parameter(double sample_param) {
      BPACK_set_D_option<scalar_t>(options_, "sample_para", sample_param);
      BPACK_set_D_option<scalar_t>(options_, "sample_para_outer", sample_param);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::set_BACA_block(int bsize) {
      BPACK_set_I_option<scalar_t>(options_, "BACA_Batch", bsize);
    }


    // perm_ is ButterflyPACK's new2old, 1-based: perm_[tree] = caller.  Both
    // orders are distributed by dist_, so rank r holds caller rows and tree
    // rows [dist_[r], dist_[r+1]); the value a tree row needs is generally
    // on another rank.  perm_ and dist_ are known in full everywhere, so both
    // ends derive the exchange without communicating: for the tree rows of q,
    // in increasing order, the rank owning the caller row sends it, and q
    // receives those in that same order.  Reversing the two lists gives the
    // opposite direction, so one pair covers both.
    template<typename scalar_t> void BPACKMatrix<scalar_t>::h2_redist_init() {
      auto P = c_->size();
      if (P == 1) return;
      auto rank = c_->rank();
      h2_send_.assign(P, {});
      h2_recv_.assign(P, {});
      auto caller_owner = [&](int row) {
        return int(std::distance
                   (dist_.begin(),
                    std::upper_bound(dist_.begin(), dist_.end(), row)) - 1);
      };
      for (int q=0; q<P; q++)
        for (int t=dist_[q]; t<dist_[q+1]; t++) {
          auto caller = perm_[t] - 1;
          auto p = caller_owner(caller);
          if (p == rank) h2_send_[q].push_back(caller - dist_[rank]);
          if (q == rank) h2_recv_[p].push_back(t - dist_[rank]);
        }
    }

    template<typename scalar_t> void BPACKMatrix<scalar_t>::h2_to_tree
    (const DenseM_t& X, DenseM_t& T) const {
      auto P = c_->size();
      if (P == 1) {
        for (std::size_t j=0; j<X.cols(); j++)
          for (int i=0; i<lrows_; i++)
            T(i, j) = X(perm_[i]-1, j);
        return;
      }
      auto nc = X.cols();
      std::vector<std::vector<scalar_t>> sbuf(P);
      for (int q=0; q<P; q++) {
        sbuf[q].reserve(h2_send_[q].size() * nc);
        for (auto i : h2_send_[q])
          for (std::size_t j=0; j<nc; j++) sbuf[q].push_back(X(i, j));
      }
      std::vector<scalar_t> rbuf;
      std::vector<scalar_t*> pbuf;
      c_->all_to_all_v(sbuf, rbuf, pbuf);
      for (int p=0; p<P; p++)
        for (auto i : h2_recv_[p])
          for (std::size_t j=0; j<nc; j++) T(i, j) = *pbuf[p]++;
    }

    template<typename scalar_t> void BPACKMatrix<scalar_t>::h2_from_tree
    (const DenseM_t& T, DenseM_t& X) const {
      auto P = c_->size();
      if (P == 1) {
        for (std::size_t j=0; j<T.cols(); j++)
          for (int i=0; i<lrows_; i++)
            X(perm_[i]-1, j) = T(i, j);
        return;
      }
      auto nc = T.cols();
      std::vector<std::vector<scalar_t>> sbuf(P);
      for (int p=0; p<P; p++) {
        sbuf[p].reserve(h2_recv_[p].size() * nc);
        for (auto i : h2_recv_[p])
          for (std::size_t j=0; j<nc; j++) sbuf[p].push_back(T(i, j));
      }
      std::vector<scalar_t> rbuf;
      std::vector<scalar_t*> pbuf;
      c_->all_to_all_v(sbuf, rbuf, pbuf);
      for (int q=0; q<P; q++)
        for (auto i : h2_send_[q])
          for (std::size_t j=0; j<nc; j++) X(i, j) = *pbuf[q]++;
    }

    template<typename scalar_t> void BPACKMatrix<scalar_t>::perm_init() {
      iperm_.resize(rows_);
      c_->broadcast(perm_);
      for (int i=1; i<=rows_; i++)
        iperm_[perm_[i-1]-1] = i;
    }

    template<typename scalar_t> void BPACKMatrix<scalar_t>::dist_init() {
      auto P = c_->size();
      auto rank = c_->rank();
      dist_.resize(P+1);
      dist_[rank+1] = lrows_;
      c_->all_gather(dist_.data()+1, 1);
      for (int p=0; p<P; p++) dist_[p+1] += dist_[p];
    }

    template<typename scalar_t> BPACKMatrix<scalar_t>::~BPACKMatrix() {
      clear();
    }

    template<typename scalar_t> void BPACKMatrix<scalar_t>::clear() {
      if (stats_) BPACK_deletestats<scalar_t>(stats_);
      if (msh_) BPACK_deletemesh<scalar_t>(msh_);
      if (kerquant_) BPACK_deletekernelquant<scalar_t>(kerquant_);
      if (ho_bf_) BPACK_delete<scalar_t>(ho_bf_);
      if (options_) BPACK_deleteoptions<scalar_t>(options_);
      ho_bf_ = options_ = stats_ = msh_ = kerquant_ = ptree_ = nullptr;
      // Release grids only after all matrix-specific handles are destroyed.
      process_tree_.reset();
    }

    template<typename scalar_t> BPACKMatrix<scalar_t>&
    BPACKMatrix<scalar_t>::operator=(BPACKMatrix<scalar_t>&& h) {
      if (this == &h) return *this;
      clear();
      process_tree_ = std::move(h.process_tree_);
      ho_bf_ = h.ho_bf_;       h.ho_bf_ = nullptr;
      options_ = h.options_;   h.options_ = nullptr;
      stats_ = h.stats_;       h.stats_ = nullptr;
      msh_ = h.msh_;           h.msh_ = nullptr;
      kerquant_ = h.kerquant_; h.kerquant_ = nullptr;
      ptree_ = h.ptree_;       h.ptree_ = nullptr;
      Fcomm_ = h.Fcomm_;
      c_ = h.c_;
      rows_ = h.rows_;
      cols_ = h.cols_;
      lrows_ = h.lrows_;
      lvls_ = h.lvls_;
      h2_ = h.h2_;
      h2_compression_only_ = h.h2_compression_only_;
      gpu_ = h.gpu_;
      h2_partial_ = h.h2_partial_;
      cb_whole_ = h.cb_whole_;
      h2_dim_ = h.h2_dim_;
      std::swap(h2_elem_, h.h2_elem_);
      std::swap(h2_send_, h.h2_send_);
      std::swap(h2_recv_, h.h2_recv_);
      std::swap(h2_delem_, h.h2_delem_);
      std::swap(h2_dsketch_, h.h2_dsketch_);
      std::swap(h2_dsketch_device_, h.h2_dsketch_device_);
      std::swap(h2_delem_device_, h.h2_delem_device_);
      std::swap(h2_gloc_, h.h2_gloc_);
      std::swap(h2_gnull_, h.h2_gnull_);
      std::swap(h2_delem_ptrs_, h.h2_delem_ptrs_);
      std::swap(perm_, h.perm_);
      std::swap(iperm_, h.iperm_);
      std::swap(dist_, h.dist_);
      std::swap(leafs_, h.leafs_);
      // the struct handed to ButterflyPACK points at this object's copy of
      // the callback, so it has to follow the swap
      for (auto* m : {this, &h})
        if (m->h2_delem_ptrs_) {
          m->h2_delem_ptrs_->Aelem = &m->h2_delem_;
          m->h2_delem_ptrs_->Asketch = m->h2_dsketch_ ? &m->h2_dsketch_ : nullptr;
          m->h2_delem_ptrs_->Asketch_device =
            m->h2_dsketch_device_ ? &m->h2_dsketch_device_ : nullptr;
          m->h2_delem_ptrs_->Aelem_device =
            m->h2_delem_device_ ? &m->h2_delem_device_ : nullptr;
        }
      return *this;
    }

    template<typename scalar_t> double
    BPACKMatrix<scalar_t>::get_stat(const std::string& name) const {
      if (!stats_) return 0;
      return BPACK_get_stat<scalar_t>(stats_, name);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::print_stats() {
      if (!stats_) return;
      BPACK_printstats<scalar_t>(stats_, ptree_);
    }

    template<typename scalar_t> void BPACK_matvec_routine
    (const char* op, int* nin, int* nout, int* nvec,
     const scalar_t* X, scalar_t* Y, C2Fptr func) {
      auto A = static_cast<typename BPACKMatrix<scalar_t>::mult_t*>(func);
      DenseMatrixWrapper<scalar_t> Yw(*nout, *nvec, Y, *nout),
        Xw(*nin, *nvec, const_cast<scalar_t*>(X), *nin);
      (*A)(c2T(*op), Xw, Yw);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::compress(const mult_t& Amult) {
      if (c_->is_null()) return;
      C2Fptr f = static_cast<void*>(const_cast<mult_t*>(&Amult));
      BPACK_construct_matvec_compute<scalar_t>
        (ho_bf_, options_, stats_, msh_, kerquant_, ptree_,
         &(BPACK_matvec_routine<scalar_t>), f);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::compress
    (const mult_t& Amult, int rank_guess) {
      BPACK_set_I_option<scalar_t>(options_, "rank0", rank_guess);
      compress(Amult);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::compress(const delem_blocks_t& Aelem) {
      // An H2 reads its entries in c_bpack_factor, not here, so the callback
      // has to outlive this call; the grids do too, as the blocks handed to
      // it are wrappers on them (see the elem_blocks_t overload).  factor()
      // releases the grids once it has read the entries.
      if (h2_) {
        h2_delem_ = Aelem;
        h2_gloc_.reset(new BLACSGrid(MPIComm(MPI_COMM_SELF), 1));
        h2_gnull_.reset(new BLACSGrid(MPIComm(MPI_COMM_NULL), 1));
        h2_delem_ptrs_.reset(new AelemCommPtrs<scalar_t>
                             {&h2_delem_, c_, h2_gloc_.get(), h2_gnull_.get(),
                              h2_dsketch_ ? &h2_dsketch_ : nullptr,
                              h2_dsketch_device_ ? &h2_dsketch_device_ : nullptr,
                              h2_delem_device_ ? &h2_delem_device_ : nullptr});
        BPACK_construct_element_compute<scalar_t>
          (ho_bf_, options_, stats_, msh_, kerquant_, ptree_,
           &(BPACK_element_evaluation<scalar_t>),
           &(BPACK_block_evaluation<scalar_t>), h2_delem_ptrs_.get());
        if (h2_compression_only_)
          BPACK_factor<scalar_t>(ho_bf_, options_, stats_, ptree_, msh_);
        return;
      }
      BLACSGrid gloc(MPIComm(MPI_COMM_SELF), 1),
        gnull(MPIComm(MPI_COMM_NULL), 1);
      AelemCommPtrs<scalar_t> AC{&Aelem, c_, &gloc, &gnull};
      BPACK_construct_element_compute<scalar_t>
        (ho_bf_, options_, stats_, msh_, kerquant_, ptree_,
         &(BPACK_element_evaluation<scalar_t>),
         &(BPACK_block_evaluation<scalar_t>), &AC);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::compress
    (const delem_blocks_t& Aelem, const delem_sketch_t& Asketch) {
      // (ButterflyPACK reads the callbacks when the construction sets up
      // its collective rounds, so they are set first)
      if (h2_ && Asketch) {
        h2_dsketch_ = Asketch;
        BPACK_set_sketch_callbacks<scalar_t>
          (ho_bf_, &(BPACK_sketch_evaluation<scalar_t,false>),
           &(BPACK_sketch_evaluation<scalar_t,true>));
      }
      compress(Aelem);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::compress
    (const delem_blocks_t& Aelem, const delem_sketch_t& Asketch,
     const delem_sketch_device_t& Asketch_device,
     const delem_blocks_device_t& Aelem_device) {
      if (h2_ && Asketch && Asketch_device) {
        h2_dsketch_device_ = Asketch_device;
        BPACK_set_sketch_device_callback<scalar_t>
          (ho_bf_, &(BPACK_sketch_evaluation_device<scalar_t>));
      }
      if (h2_ && Aelem_device) {
        h2_delem_device_ = Aelem_device;
        BPACK_set_block_device_callback<scalar_t>
          (ho_bf_, &(BPACK_block_evaluation_device<scalar_t>));
      }
      compress(Aelem, Asketch);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::compress(const elem_blocks_t& Aelem) {
      // An H2 only stores the callback here and reads the entries in
      // c_bpack_factor, so it keeps its own copy: the caller's lambda is
      // usually a local of the routine that compresses and factors.
      const elem_blocks_t* A = &Aelem;
      if (h2_) {
        h2_elem_ = Aelem;
        A = &h2_elem_;
      }
      C2Fptr f = static_cast<void*>(const_cast<elem_blocks_t*>(A));
      BPACK_construct_element_compute<scalar_t>
        (ho_bf_, options_, stats_, msh_, kerquant_, ptree_,
         &(BPACK_element_evaluation<scalar_t>),
         &(BPACK_block_evaluation_seq<scalar_t>), f);
      // compression-only (precon 2): nothing else will call factor()
      if (h2_ && h2_compression_only_)
        BPACK_factor<scalar_t>(ho_bf_, options_, stats_, ptree_, msh_);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::mult
    (Trans op, const DenseM_t& X, DenseM_t& Y) const {
      if (c_->is_null()) return;
      // ButterflyPACK takes ld == rows; a DenseMatrixWrapper view
      // (e.g. part of a multi-column right-hand side) has a larger ld
      if (X.cols() > 1 && ((X.rows() && X.ld() != X.rows()) ||
                            (Y.rows() && Y.ld() != Y.rows()))) {
        DenseM_t Xc(X), Yc(Y.rows(), Y.cols());
        mult(op, Xc, Yc);
        Y.copy(Yc);
        return;
      }
      auto lock = gpu_call_lock(gpu_);
      if (h2_) {
        DenseM_t Xt(lrows_, X.cols()), Yt(lrows_, X.cols());
        h2_to_tree(X, Xt);
        BPACK_mult(char(op), Xt.data(), Yt.data(), lrows_, lrows_, X.cols(),
                   ho_bf_, options_, stats_, ptree_);
        h2_from_tree(Yt, Y);
        return;
      }
      BPACK_mult(char(op), X.data(), Y.data(), lrows_, lrows_, X.cols(),
                 ho_bf_, options_, stats_, ptree_);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::mult
    (Trans op, const DistM_t& X, DistM_t& Y) const {
      if (c_->is_null()) return;
      DenseM_t Y1D(lrows_, X.cols());
      {
        auto X1D = redistribute_2D_to_1D(X);
        // an H2's rows are in the tree's order: go through the 1D mult, which
        // permutes, rather than calling ButterflyPACK on the caller's order
        if (h2_) mult(op, X1D, Y1D);
        else {
          auto lock = gpu_call_lock(gpu_);
          BPACK_mult(char(op), X1D.data(), Y1D.data(), lrows_, lrows_,
                     X.cols(), ho_bf_, options_, stats_, ptree_);
        }
      }
      redistribute_1D_to_2D(Y1D, Y);
    }

    template<typename scalar_t> bool
    BPACKMatrix<scalar_t>::inv_mult_device
    (Trans op, int nrhs, const scalar_t* B, int ldb, scalar_t* X, int ldx,
     void* stream) const {
      if (c_->is_null() || !h2_ || !gpu_ || nrhs <= 0)
        return false;
      auto lock = gpu_call_lock(gpu_);
      // (perm_, the same on every rank: row i of the tree's order is the
      // caller's row perm_[i] - 1, both orders split over the ranks by
      // dist_, as h2_to_tree and h2_from_tree take them)
      return BPACK_inv_mult_device
        (char(op), B, std::max(ldb, 1), X, std::max(ldx, 1), lrows_, nrhs,
         perm_.data(), stream, ho_bf_, options_, stats_, ptree_);
    }

    template<typename scalar_t> long long int
    BPACKMatrix<scalar_t>::inv_mult
    (Trans op, const DenseM_t& X, DenseM_t& Y) const {
      if (c_->is_null()) return 0;
      // ld == rows required, see mult
      if (X.cols() > 1 && ((X.rows() && X.ld() != X.rows()) ||
                            (Y.rows() && Y.ld() != Y.rows()))) {
        DenseM_t Xc(X), Yc(Y.rows(), Y.cols());
        auto flops = inv_mult(op, Xc, Yc);
        Y.copy(Yc);
        return flops;
      }
      auto lock = gpu_call_lock(gpu_);
      if (h2_) {
        DenseM_t Xt(lrows_, X.cols()), Yt(lrows_, X.cols());
        h2_to_tree(X, Xt);
        BPACK_inv_mult
          (char(op), Xt.data(), Yt.data(), lrows_, lrows_, X.cols(),
           ho_bf_, options_, stats_, ptree_);
        h2_from_tree(Yt, Y);
        return get_stat("Flop_C_Mult");
      }
      BPACK_inv_mult
        (char(op), X.data(), Y.data(), lrows_, lrows_, X.cols(),
         ho_bf_, options_, stats_, ptree_);
      long long int flops = get_stat("Flop_C_Mult");
#if 0
      DenseM_t R(X.rows(), X.cols()), E(X.rows(), X.cols());
      mult(op, Y, R);                     // R = A*Y
      flops += get_stat("Flop_C_Mult");
      R.scale_and_add(scalar_t(-1.), X);  // R = X - A*Y, residual
      flops += R.rows() * R.cols();
      BPACK_inv_mult
        (char(op), R.data(), E.data(), lrows_, lrows_, X.cols(),
         ho_bf_, options_, stats_, ptree_);
      flops += get_stat("Flop_C_Mult");
#endif
      return flops;
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::clear_entry_addend() {
      if (kerquant_) BPACK_clear_entry_addend<scalar_t>(kerquant_);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::factor() {
      if (c_->is_null()) return;
      BPACK_factor<scalar_t>(ho_bf_, options_, stats_, ptree_, msh_);
      // The H2 has read its entries: the one-rank grid the blocks were
      // wrapped on goes (a BLACS grid holds four communicators, MPICH allows
      // about 4096 a process, and a rank keeps hundreds of sequential H2
      // fronts until the solve).  The callbacks refuse a later request
      // (BPACK_block_evaluation).  A compression-only H2 is not factored
      // here and keeps them.
      if (h2_ && !h2_compression_only_ && h2_delem_ptrs_) {
        h2_delem_ptrs_->gl = nullptr;
        h2_delem_ptrs_->g0 = nullptr;
        h2_gloc_.reset();
        h2_gnull_.reset();
      }
    }

    template<typename scalar_t> long long int
    BPACKMatrix<scalar_t>::solve(const DenseM_t& B, DenseM_t& X) const {
      if (c_->is_null()) return 0;
      return inv_mult(Trans::N, B, X);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::solve(DenseM_t& B) const {
      if (c_->is_null()) return;
      DenseM_t X(B.rows(), B.cols());
      inv_mult(Trans::N, B, X);
      B.copy(X);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::partial_forward(const DenseM_t& B,
                                           DenseM_t& out2) const {
      if (c_->is_null()) return;
      const int n22 = partial_schur_rows();
      if (!h2_partial_)
        throw std::logic_error("partial_forward needs a partial factorization");
      assert(int(B.rows()) == lrows_ && int(out2.rows()) == n22);
      // A solve's vectors over all the points are in the H2's own order, as
      // mult and inv_mult do; out2 is not, being indexed by F22 position in
      // input order like the Schur complement itself.
      DenseM_t Bt(lrows_, B.cols());
      h2_to_tree(B, Bt);
      auto lock = gpu_call_lock(gpu_);
      BPACK_partial_forward<scalar_t>
        (out2.data(), Bt.data(), lrows_, n22, B.cols(),
         ho_bf_, options_, stats_, ptree_);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::partial_backward(DenseM_t& X,
                                            const DenseM_t& X2) const {
      if (c_->is_null()) return;
      const int n22 = partial_schur_rows();
      if (!h2_partial_)
        throw std::logic_error("partial_backward needs a partial factorization");
      assert(int(X.rows()) == lrows_ && int(X2.rows()) == n22);
      // ... and the F11 part comes back in the H2's order
      DenseM_t Xt(lrows_, X.cols());
      {
        auto lock = gpu_call_lock(gpu_);
        BPACK_partial_backward<scalar_t>
          (Xt.data(), X2.data(), lrows_, n22, X.cols(),
           ho_bf_, options_, stats_, ptree_);
      }
      h2_from_tree(Xt, X);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::prepare_solve() const {
      if (!gpu_ || c_->is_null()) return;
      // a cb_whole matrix is never solved through -- its front eliminates
      // nothing -- and it is deliberately NOT factored, so neither branch
      // below would be legal on it
      if (cb_whole_) return;
      DenseM_t B(lrows_, 1), X(lrows_, 1);
      B.zero();
      if (h2_partial_) {
        DenseM_t out2(partial_schur_rows(), 1);
        partial_forward(B, out2);
        out2.zero();
        partial_backward(X, out2);
      } else inv_mult(Trans::N, B, X);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::partial_schur_extract
    (const std::vector<std::size_t>& I, const std::vector<std::size_t>& J,
     DenseM_t& B) const {
      if (c_->is_null()) return;
      if (!h2_partial_)
        throw std::logic_error("the Schur complement needs a partial factorization");
      assert(B.rows() == I.size() && B.cols() == J.size());
      // c_bpack_partial_schur_extract takes 0-based indices into the N22 x
      // N22 Schur complement and hands them to partial_schur_entries, which
      // checks 0 <= f < N22.  The other route to the same values,
      // c_bpack_extractelement, is the Fortran-facing one and is 1-based --
      // do not carry a conversion over from it.
      std::vector<int> rows(I.size()), cols(J.size());
      for (std::size_t i=0; i<I.size(); i++) rows[i] = int(I[i]);
      for (std::size_t j=0; j<J.size(); j++) cols[j] = int(J[j]);
      auto lock = gpu_call_lock(gpu_);
      BPACK_partial_schur_extract<scalar_t>
        (B.data(), rows.data(), int(rows.size()),
         cols.data(), int(cols.size()), ho_bf_, options_);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::partial_schur_mult(const DenseM_t& X2,
                                              DenseM_t& Y2) const {
      if (c_->is_null()) return;
      const int n22 = partial_schur_rows();
      if (!h2_partial_)
        throw std::logic_error("the Schur complement needs a partial factorization");
      assert(int(X2.rows()) == n22 && int(Y2.rows()) == n22 &&
             X2.cols() == Y2.cols());
      auto lock = gpu_call_lock(gpu_);
      BPACK_partial_schur_mult<scalar_t>
        (Y2.data(), X2.data(), n22, X2.cols(), ho_bf_, options_);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::partial_schur_release() {
      if (c_->is_null() || !h2_partial_) return;
      auto lock = gpu_call_lock(gpu_);
      BPACK_partial_schur_release<scalar_t>(ho_bf_, options_);
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::solve(DistM_t& B) const {
      if (c_->is_null()) return;
      auto B1D = redistribute_2D_to_1D(B);
      DenseM_t X1D(lrows_, B.cols());
      inv_mult(Trans::N, B1D, X1D);
      redistribute_1D_to_2D(X1D, B);
    }

    template<typename scalar_t> long long int
    BPACKMatrix<scalar_t>::solve(const DistM_t& B, DistM_t& X) const {
      if (c_->is_null()) return 0;
      DenseM_t X1D(lrows_, X.cols());
      long long int flops = 0;
      {
        auto B1D = redistribute_2D_to_1D(B);
        flops = inv_mult(Trans::N, B1D, X1D);
      }
      redistribute_1D_to_2D(X1D, X);
      return flops;
    }

    // Format 7 serves an intersection to a single rank, so a destination
    // spread over a 2D grid is filled in two steps: each block is extracted
    // whole onto one rank, then placed into the 2D blocks by a single
    // exchange.  The owner walks its block in column-major order pushing each
    // entry to the rank that holds it, and the receiver walks its local part
    // of the block in the same order, so only values travel -- the convention
    // ExtendAdd uses.  Blocks go to grid ranks only: a grid can be smaller
    // than the communicator (2 x 2 out of 5), and an inactive rank has no
    // local part to receive.
    template<typename scalar_t> void BPACKMatrix<scalar_t>::h2_extract_2d
    (const VecVec_t& I, const VecVec_t& J, std::vector<DistM_t>& B) {
      const int Ninter = I.size(), P = c_->size(), rank = c_->rank();
      const int prows = B[0].nprows(), ngrid = prows * B[0].npcols();
      int total_rows = 0, total_cols = 0;
      std::int64_t total_dat = 0;
      for (auto Ik : I) total_rows += Ik.size();
      for (auto Jk : J) total_cols += Jk.size();
      std::unique_ptr<int[]> iwork
        (new int[total_rows + total_cols + 3*Ninter + 3*P]);
      auto allrows = iwork.get();
      auto allcols = allrows + total_rows;
      auto rowidx = allcols + total_cols;
      auto colidx = rowidx + Ninter;
      auto pgids = colidx + Ninter;
      auto pmaps = pgids + Ninter;
      for (int p=0; p<P; p++) {
        pmaps[p] = 1;          // one row ...
        pmaps[P+p] = 1;        // ... by one column
        pmaps[2*P+p] = p;      // held by rank p
      }
      for (int k=0, i=0, j=0; k<Ninter; k++) {
        rowidx[k] = I[k].size();
        colidx[k] = J[k].size();
        pgids[k] = k % ngrid;  // spread the blocks over the grid's ranks
        if (pgids[k] == rank)
          total_dat += std::int64_t(rowidx[k]) * colidx[k];
        for (auto l : I[k]) { assert(int(l) < rows_); allrows[i++] = l+1; }
        for (auto l : J[k]) { assert(int(l) < cols_); allcols[j++] = l+1; }
      }
      ExtractionOutput<scalar_t> alldat_loc(total_dat);
      BPACK_extract_elements<scalar_t>
        (ho_bf_, options_, msh_, stats_, ptree_, Ninter,
         total_rows, total_cols, total_dat, allrows, allcols,
         alldat_loc.get(), rowidx, colidx, pgids, P, pmaps);
      // the destination of a row or column once per block, not the
      // block-cyclic arithmetic once per entry
      std::vector<std::vector<scalar_t>> sbuf(P);
      std::size_t ndest = 0;
      for (int k=0; k<Ninter; k++)
        if (pgids[k] == rank) ndest += rowidx[k] + colidx[k];
      std::vector<int> dst(ndest);
      {
        std::vector<std::size_t> cnt(P, 0);
        std::size_t at = 0;
        for (int k=0; k<Ninter; k++) {
          if (pgids[k] != rank) continue;
          const int m = rowidx[k], n = colidx[k];
          int *dr = dst.data() + at, *dc = dr + m;
          at += m + n;
          for (int i=0; i<m; i++) dr[i] = B[k].rowg2p(i);
          for (int j=0; j<n; j++) dc[j] = B[k].colg2p(j) * prows;
          for (int j=0; j<n; j++)
            for (int i=0; i<m; i++) cnt[dr[i] + dc[j]]++;
        }
        for (int p=0; p<P; p++) sbuf[p].reserve(cnt[p]);
      }
      auto ptr = alldat_loc.get();
      {
        std::size_t at = 0;
        for (int k=0; k<Ninter; k++) {
          if (pgids[k] != rank) continue;
          const int m = rowidx[k], n = colidx[k];
          const int *dr = dst.data() + at, *dc = dr + m;
          at += m + n;
          for (int j=0; j<n; j++)
            for (int i=0; i<m; i++)
              sbuf[dr[i] + dc[j]].push_back(ptr[i + std::size_t(j)*m]);
          ptr += std::size_t(m) * n;
        }
      }
      std::vector<scalar_t> rbuf;
      std::vector<scalar_t*> pbuf;
      c_->all_to_all_v(sbuf, rbuf, pbuf);
      for (int k=0; k<Ninter; k++) {
        auto& Bk = B[k];
        if (!Bk.active()) continue;
        auto& from = pbuf[pgids[k]];
        for (int lj=0; lj<Bk.lcols(); lj++)
          for (int li=0; li<Bk.lrows(); li++)
            Bk(li, lj) = *from++;
      }
    }

    template<typename scalar_t> void BPACKMatrix<scalar_t>::extract_elements_owned
    (const VecVec_t& I, const VecVec_t& J, const std::vector<int>& owner,
     std::vector<DenseM_t>& B) {
      if (!h2_)
        throw std::logic_error
          ("BPACKMatrix::extract_elements_owned: only for an H2");
      const int Ninter = I.size(), P = c_->size(), rank = c_->rank();
      B.clear();
      B.resize(Ninter);
      if (!Ninter) return;
      int total_rows = 0, total_cols = 0;
      std::int64_t total_dat = 0;
      for (auto& Ik : I) total_rows += Ik.size();
      for (auto& Jk : J) total_cols += Jk.size();
      std::unique_ptr<int[]> iwork
        (new int[total_rows + total_cols + 3*Ninter + 3*P]);
      auto allrows = iwork.get();
      auto allcols = allrows + total_rows;
      auto rowidx = allcols + total_cols;
      auto colidx = rowidx + Ninter;
      auto pgids = colidx + Ninter;
      auto pmaps = pgids + Ninter;
      for (int p=0; p<P; p++) {
        pmaps[p] = 1;          // one row ...
        pmaps[P+p] = 1;        // ... by one column
        pmaps[2*P+p] = p;      // held by rank p
      }
      for (int k=0, i=0, j=0; k<Ninter; k++) {
        rowidx[k] = I[k].size();
        colidx[k] = J[k].size();
        pgids[k] = owner[k];
        if (owner[k] == rank)
          total_dat += std::int64_t(rowidx[k]) * colidx[k];
        for (auto l : I[k]) { assert(int(l) < rows_); allrows[i++] = l+1; }
        for (auto l : J[k]) { assert(int(l) < cols_); allcols[j++] = l+1; }
      }
      ExtractionOutput<scalar_t> alldat_loc(total_dat);
      BPACK_extract_elements<scalar_t>
        (ho_bf_, options_, msh_, stats_, ptree_, Ninter,
         total_rows, total_cols, total_dat, allrows, allcols,
         alldat_loc.get(), rowidx, colidx, pgids, P, pmaps);
      // (this rank's blocks in request order, each column major)
      auto ptr = alldat_loc.get();
      for (int k=0; k<Ninter; k++) {
        if (owner[k] != rank) continue;
        B[k] = DenseM_t(rowidx[k], colidx[k]);
        std::copy(ptr, ptr + std::size_t(rowidx[k])*colidx[k], B[k].data());
        ptr += std::size_t(rowidx[k]) * colidx[k];
      }
    }

    template<typename scalar_t> void BPACKMatrix<scalar_t>::extract_sketches_owned
    (const VecVec_t& I, const VecVec_t& J, const std::vector<SketchOmega>& W,
     const std::vector<int>& owner, bool transposed,
     std::vector<DenseM_t>& Y) {
      if (!h2_)
        throw std::logic_error
          ("BPACKMatrix::extract_sketches_owned: only for an H2");
      const int ns = I.size(), P = c_->size(), rank = c_->rank();
      Y.clear();
      Y.resize(ns);
      if (!ns) return;
      std::vector<int> allrows, allcols, rowidx(ns), colidx(ns), dims(ns),
        oidx(ns), orow, odest, pgids(ns), pmaps(3*P);
      std::vector<double> oval;
      std::int64_t total_dat = 0;
      for (int p=0; p<P; p++) {
        pmaps[p] = 1;          // one row ...
        pmaps[P+p] = 1;        // ... by one column
        pmaps[2*P+p] = p;      // held by rank p
      }
      {
        std::size_t nr = 0, nc = 0, ne = 0;
        for (int k=0; k<ns; k++) {
          nr += I[k].size();
          nc += J[k].size();
          ne += W[k].row.size();
        }
        allrows.reserve(nr);
        allcols.reserve(nc);
        orow.reserve(ne);
        odest.reserve(ne);
        oval.reserve(ne);
      }
      for (int k=0; k<ns; k++) {
        rowidx[k] = I[k].size();
        colidx[k] = J[k].size();
        dims[k] = W[k].d;
        oidx[k] = W[k].row.size();
        pgids[k] = owner[k];
        if (owner[k] == rank) total_dat += std::int64_t(dims[k]) * colidx[k];
        for (auto l : I[k]) allrows.push_back(l+1);
        for (auto l : J[k]) allcols.push_back(l+1);
        for (std::size_t e=0; e<W[k].row.size(); e++) {
          orow.push_back(W[k].row[e]+1);
          odest.push_back(W[k].dest[e]+1);
          oval.push_back(W[k].val[e]);
        }
      }
      ExtractionOutput<scalar_t> alldat_loc(total_dat);
      BPACK_extract_sketches<scalar_t>
        (ho_bf_, options_, msh_, stats_, ptree_, ns, allrows.size(),
         allcols.size(), oval.size(), total_dat, allrows.data(),
         allcols.data(), rowidx.data(), colidx.data(), dims.data(),
         oidx.data(), orow.data(), odest.data(), oval.data(),
         alldat_loc.get(), pgids.data(), P, pmaps.data(), transposed);
      // (this rank's sketches in request order, each column major)
      auto ptr = alldat_loc.get();
      for (int k=0; k<ns; k++) {
        if (owner[k] != rank) continue;
        Y[k] = DenseM_t(dims[k], colidx[k]);
        std::copy(ptr, ptr + std::size_t(dims[k])*colidx[k], Y[k].data());
        ptr += std::size_t(dims[k]) * colidx[k];
      }
    }

    template<typename scalar_t> bool
    BPACKMatrix<scalar_t>::extract_sketches_device
    (const VecVec_t& I, const VecVec_t& J, const std::vector<SketchOmega>& W,
     bool transposed, const std::vector<SketchTarget>& Y,
     const std::vector<std::vector<int>>& cols, void* stream) {
      if (!h2_ || c_->size() != 1) return false;
      const int ns = I.size();
      if (!ns) return true;
      std::vector<int> allrows, allcols, rowidx(ns), colidx(ns), dims(ns),
        oidx(ns), orow, odest, dcols;
      std::vector<double> oval;
      std::vector<void*> dout(ns);
      std::vector<std::int64_t> ldo(ns);
      {
        std::size_t nr = 0, nc = 0, ne = 0;
        for (int k=0; k<ns; k++) {
          nr += I[k].size();
          nc += J[k].size();
          ne += W[k].row.size();
        }
        allrows.reserve(nr);
        allcols.reserve(nc);
        dcols.reserve(nc);
        orow.reserve(ne);
        odest.reserve(ne);
        oval.reserve(ne);
      }
      for (int k=0; k<ns; k++) {
        assert(cols[k].size() == J[k].size());
        rowidx[k] = I[k].size();
        colidx[k] = J[k].size();
        dims[k] = W[k].d;
        oidx[k] = W[k].row.size();
        dout[k] = Y[k].p;
        ldo[k] = Y[k].ld;
        for (auto l : I[k]) allrows.push_back(l+1);
        for (auto l : J[k]) allcols.push_back(l+1);
        dcols.insert(dcols.end(), cols[k].begin(), cols[k].end());
        for (std::size_t e=0; e<W[k].row.size(); e++) {
          orow.push_back(W[k].row[e]+1);
          odest.push_back(W[k].dest[e]+1);
          oval.push_back(W[k].val[e]);
        }
      }
      return BPACK_extract_sketches_device<scalar_t>
        (ho_bf_, options_, ptree_, ns, allrows.size(), allcols.size(),
         oval.size(), allrows.data(), allcols.data(), rowidx.data(),
         colidx.data(), dims.data(), oidx.data(), orow.data(), odest.data(),
         oval.data(), transposed, dout.data(), ldo.data(), dcols.data(),
         stream);
    }

    template<typename scalar_t> bool
    BPACKMatrix<scalar_t>::extract_elements_device
    (const VecVec_t& I, const VecVec_t& J, const std::vector<SketchTarget>& B,
     const std::vector<std::vector<int>>& rows,
     const std::vector<std::vector<int>>& cols, void* stream) {
      if (!h2_ || c_->size() != 1) return false;
      const int ni = I.size();
      if (!ni) return true;
      std::vector<int> allrows, allcols, rowidx(ni), colidx(ni), drows, dcols;
      std::vector<void*> dout(ni);
      std::vector<std::int64_t> ldo(ni);
      {
        std::size_t nr = 0, nc = 0;
        for (int k=0; k<ni; k++) {
          nr += I[k].size();
          nc += J[k].size();
        }
        allrows.reserve(nr);
        allcols.reserve(nc);
        drows.reserve(nr);
        dcols.reserve(nc);
      }
      for (int k=0; k<ni; k++) {
        assert(rows[k].size() == I[k].size() && cols[k].size() == J[k].size());
        rowidx[k] = I[k].size();
        colidx[k] = J[k].size();
        dout[k] = B[k].p;
        ldo[k] = B[k].ld;
        for (auto l : I[k]) allrows.push_back(l+1);
        for (auto l : J[k]) allcols.push_back(l+1);
        drows.insert(drows.end(), rows[k].begin(), rows[k].end());
        dcols.insert(dcols.end(), cols[k].begin(), cols[k].end());
      }
      return BPACK_extract_elements_device<scalar_t>
        (ho_bf_, options_, ptree_, ni, allrows.size(), allcols.size(),
         allrows.data(), allcols.data(), rowidx.data(), colidx.data(),
         dout.data(), ldo.data(), drows.data(), dcols.data(), stream);
    }

    template<typename scalar_t> void BPACKMatrix<scalar_t>::extract_elements
    (const VecVec_t& I, const VecVec_t& J, std::vector<DistM_t>& B) {
      if (I.empty()) return;
      assert(I.size() == J.size() && I.size() == B.size());
      // On a 2D grid ButterflyPACK lays a block out in 32 x 32 blocks
      // (nbslpk). With another STRUMPACK_PBLAS_BLOCKSIZE (512 with SLATE) its
      // local sizes are not those of B: each block whole on one rank, then
      // placed into B's own layout.
      const bool own_layout = DistM_t::default_MB != 32 || DistM_t::default_NB != 32;
      if ((h2_ || own_layout) && (B[0].nprows() != 1 || B[0].npcols() != 1)) {
        h2_extract_2d(I, J, B);
        return;
      }
      int Ninter = I.size(), total_rows = 0, total_cols = 0, total_dat = 0;
      int pmaps[3] = {B[0].nprows(), B[0].npcols(), 0};
      for (auto Ik : I) total_rows += Ik.size();
      for (auto Jk : J) total_cols += Jk.size();
      std::unique_ptr<int[]> iwork
        (new int[total_rows + total_cols + 3*Ninter]);
      auto allrows = iwork.get();
      auto allcols = allrows + total_rows;
      auto rowidx = allcols + total_cols;
      auto colidx = rowidx + Ninter;
      auto pgids = colidx + Ninter;
      for (int k=0, i=0, j=0; k<Ninter; k++) {
        assert(B[k].nprows() == pmaps[0]);
        assert(B[k].npcols() == pmaps[1]);
        total_dat += B[k].lrows()*B[k].lcols();
        rowidx[k] = I[k].size();
        colidx[k] = J[k].size();
        pgids[k] = 0;
        for (auto l : I[k]) { assert(int(l) < rows_); allrows[i++] = l+1; }
        for (auto l : J[k]) { assert(int(l) < cols_); allcols[j++] = l+1; }
      }
      std::unique_ptr<scalar_t[]> alldat_loc(new scalar_t[total_dat]);
      auto ptr = alldat_loc.get();
      BPACK_extract_elements<scalar_t>
        (ho_bf_, options_, msh_, stats_, ptree_, Ninter,
         total_rows, total_cols, total_dat, allrows, allcols,
         ptr, rowidx, colidx, pgids, 1, pmaps);
      for (auto& Bk : B) {
        auto m = Bk.lcols();
        auto n = Bk.lrows();
        auto Bdata = Bk.data();
        auto Bld = Bk.ld();
        for (int j=0; j<m; j++)
          for (int i=0; i<n; i++)
            Bdata[i+j*Bld] = *ptr++;
      }
    }

    template<typename scalar_t> void BPACKMatrix<scalar_t>::extract_elements
    (const VecVec_t& I, const VecVec_t& J, std::vector<DenseM_t>& B) {
      if (I.empty()) return;
      assert(I.size() == J.size() && I.size() == B.size());
      int Ninter = I.size(), total_rows = 0, total_cols = 0, total_dat = 0;
      int pmaps[3] = {1, 1, 0};
      for (auto Ik : I) total_rows += Ik.size();
      for (auto Jk : J) total_cols += Jk.size();
      std::unique_ptr<int[]> iwork
        (new int[total_rows + total_cols + 3*Ninter]);
      auto allrows = iwork.get();
      auto allcols = allrows + total_rows;
      auto rowidx = allcols + total_cols;
      auto colidx = rowidx + Ninter;
      auto pgids = colidx + Ninter;
      for (int k=0, i=0, j=0; k<Ninter; k++) {
        total_dat += B[k].rows()*B[k].cols();
        rowidx[k] = I[k].size();
        colidx[k] = J[k].size();
        pgids[k] = 0;
        for (auto l : I[k]) { assert(int(l) < rows_); allrows[i++] = l+1; }
        for (auto l : J[k]) { assert(int(l) < cols_); allcols[j++] = l+1; }
      }
      std::unique_ptr<scalar_t[]> alldat_loc(new scalar_t[total_dat]);
      auto ptr = alldat_loc.get();
      BPACK_extract_elements<scalar_t>
        (ho_bf_, options_, msh_, stats_, ptree_, Ninter,
         total_rows, total_cols, total_dat, allrows, allcols,
         ptr, rowidx, colidx, pgids, 1, pmaps);
      for (auto& Bk : B) {
        auto m = Bk.cols();
        auto n = Bk.rows();
        auto Bdata = Bk.data();
        auto Bld = Bk.ld();
        for (std::size_t j=0; j<m; j++)
          for (std::size_t i=0; i<n; i++)
            Bdata[i+j*Bld] = *ptr++;
      }
    }

    template<typename scalar_t> void BPACKMatrix<scalar_t>::extract_elements
    (const Vec_t& I, const Vec_t& J, DenseM_t& B) {
      int m = I.size(), n = J.size(), pgids = 0;
      if (m == 0 || n == 0) return;
      int pmaps[3] = {1, 1, 0};
      std::vector<int> Ii, Ji;
      Ii.assign(I.begin(), I.end());
      Ji.assign(J.begin(), J.end());
      for (auto& i : Ii) i++;
      for (auto& j : Ji) j++;
      BPACK_extract_elements<scalar_t>
        (ho_bf_, options_, msh_, stats_, ptree_, 1, m, n, m*n,
         Ii.data(), Ji.data(), B.data(), &m, &n, &pgids, 1, pmaps);
    }

    template<typename scalar_t> DistributedMatrix<scalar_t>
    BPACKMatrix<scalar_t>::dense(const BLACSGrid* g) const {
      DistM_t A(g, rows_, cols_), I(g, cols_, cols_);
      I.eye();
      mult(Trans::N, I, A);
      return A;
    }

    template<typename scalar_t> DenseMatrix<scalar_t>
    BPACKMatrix<scalar_t>::gather_from_1D(const DenseM_t& A) const {
      // TODO avoid going through 2D
      assert(A.rows() == lrows());
      BLACSGrid g(*c_);
      DistM_t A2D(&g, rows_, A.cols());
      redistribute_1D_to_2D(A, A2D);
      return A2D.gather();
    }

    template<typename scalar_t> DenseMatrix<scalar_t>
    BPACKMatrix<scalar_t>::all_gather_from_1D(const DenseM_t& A) const {
      // TODO avoid going through 2D
      assert(A.rows() == lrows());
      BLACSGrid g(*c_);
      DistM_t A2D(&g, rows_, A.cols());
      redistribute_1D_to_2D(A, A2D);
      return A2D.all_gather();
    }

    template<typename scalar_t> DenseMatrix<scalar_t>
    BPACKMatrix<scalar_t>::scatter_to_1D(const DenseM_t& A) const {
      // TODO avoid going through 2D
      assert(A.rows() == rows());
      BLACSGrid g(*c_);
      DistM_t A2D(&g, rows_, A.cols());
      copy(rows_, A.cols(), A, 0, A2D, 0, 0, A2D.ctxt_all());
      return redistribute_2D_to_1D(A2D);
    }

    template<typename scalar_t> DenseMatrix<scalar_t>
    BPACKMatrix<scalar_t>::redistribute_2D_to_1D(const DistM_t& R2D) const {
      DenseM_t R1D(lrows_, R2D.cols());
      redistribute_2D_to_1D(R2D, R1D);
      return R1D;
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::redistribute_2D_to_1D
    (const DistM_t& R2D, DenseM_t& R1D) const {
      TIMER_TIME(TaskType::REDIST_2D_TO_HSS, 0, t_redist);
      if (c_->is_null()) return;
      const auto P = c_->size();
      const auto rank = c_->rank();
      // for (int p=0; p<P; p++)
      //   copy(dist_[rank+1]-dist_[rank], R2D.cols(), R2D, dist_[rank], 0,
      //        R1D, p, R2D.grid()->ctxt_all());
      // return;
      const auto Rcols = R2D.cols();
      int R2Drlo, R2Drhi, R2Dclo, R2Dchi;
      R2D.lranges(R2Drlo, R2Drhi, R2Dclo, R2Dchi);
      const auto Rlcols = R2Dchi - R2Dclo;
      const auto Rlrows = R2Drhi - R2Drlo;
      const auto nprows = R2D.nprows();
      std::vector<std::vector<scalar_t>> sbuf(P);
      if (R2D.active()) {
        // global, local, proc
        std::vector<std::tuple<int,int,int>> glp(Rlrows);
        {
          std::vector<std::size_t> count(P);
          for (int r=R2Drlo; r<R2Drhi; r++) {
            auto gr = R2D.rowl2g(r);
            auto p = -1 + std::distance
              (dist_.begin(), std::upper_bound
               (dist_.begin(), dist_.end(), gr));
            glp[r-R2Drlo] = std::tuple<int,int,int>{gr, r, p};
            count[p] += Rlcols;
          }
          std::sort(glp.begin(), glp.end());
          for (int p=0; p<P; p++)
            sbuf[p].reserve(count[p]);
        }
        for (int r=R2Drlo; r<R2Drhi; r++)
          for (int c=R2Dclo, lr=std::get<1>(glp[r-R2Drlo]),
                 p=std::get<2>(glp[r-R2Drlo]); c<R2Dchi; c++)
            sbuf[p].push_back(R2D(lr,c));
      }
      std::vector<scalar_t,NoInit<scalar_t>> rbuf;
      std::vector<scalar_t*> pbuf;
      c_->all_to_all_v(sbuf, rbuf, pbuf);
      assert(int(R1D.rows()) == lrows_ && int(R1D.cols()) == Rcols);
      if (lrows_) {
        std::vector<int> src_c(Rcols);
        for (int c=0; c<Rcols; c++)
          src_c[c] = R2D.colg2p_fixed(c)*nprows;
        for (int r=0; r<lrows_; r++) {
          auto gr = r + dist_[rank];
          auto src_r = R2D.rowg2p_fixed(gr);
          for (int c=0; c<Rcols; c++)
            R1D(r, c) = *(pbuf[src_r + src_c[c]]++);
        }
      }
    }

    template<typename scalar_t> void
    BPACKMatrix<scalar_t>::redistribute_1D_to_2D
    (const DenseM_t& S1D, DistM_t& S2D) const {
      TIMER_TIME(TaskType::REDIST_2D_TO_HSS, 0, t_redist);
      if (c_->is_null()) return;
      const int rank = c_->rank();
      const int P = c_->size();
      const int cols = S1D.cols();
      int S2Drlo, S2Drhi, S2Dclo, S2Dchi;
      S2D.lranges(S2Drlo, S2Drhi, S2Dclo, S2Dchi);
      const auto nprows = S2D.nprows();
      std::vector<std::vector<scalar_t>> sbuf(P);
      assert(int(S1D.rows()) == lrows_);
      assert(int(S1D.rows()) == dist_[rank+1] - dist_[rank]);
      if (lrows_) {
        std::vector<std::tuple<int,int,int>> glp(lrows_);
        for (int r=0; r<lrows_; r++) {
          auto gr = r + dist_[rank];
          assert(gr >= 0 && gr < S2D.rows());
          glp[r] = std::tuple<int,int,int>{gr,r,S2D.rowg2p_fixed(gr)};
        }
        std::sort(glp.begin(), glp.end());
        std::vector<int> pc(cols);
        for (int c=0; c<cols; c++)
          pc[c] = S2D.colg2p_fixed(c)*nprows;
        {
          std::vector<std::size_t> count(P);
          for (int r=0; r<lrows_; r++)
            for (int c=0, pr=std::get<2>(glp[r]); c<cols; c++)
              count[pr+pc[c]]++;
          for (int p=0; p<P; p++)
            sbuf[p].reserve(count[p]);
        }
        for (int r=0; r<lrows_; r++)
          for (int c=0, lr=std::get<1>(glp[r]),
                 pr=std::get<2>(glp[r]); c<cols; c++)
            sbuf[pr+pc[c]].push_back(S1D(lr,c));
      }
      std::vector<scalar_t,NoInit<scalar_t>> rbuf;
      std::vector<scalar_t*> pbuf;
      c_->all_to_all_v(sbuf, rbuf, pbuf);
      if (S2D.active()) {
        for (int r=S2Drlo; r<S2Drhi; r++) {
          auto gr = S2D.rowl2g(r);
          auto p = -1 + std::distance
            (dist_.begin(), std::upper_bound(dist_.begin(), dist_.end(), gr));
          assert(p < P && p >= 0);
          for (int c=S2Dclo; c<S2Dchi; c++) {
            auto tmp = *(pbuf[p]++);
            S2D(r,c) = tmp;
          }
        }
      }
    }

    // explicit instantiations
    template class BPACKMatrix<float>;
    template class BPACKMatrix<double>;
    template class BPACKMatrix<std::complex<float>>;
    template class BPACKMatrix<std::complex<double>>;

    // explicit instantiations for the integer type in the CSRGraph
    template BPACKMatrix<float>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const CSRGraph<int>& graph, const opts_t& opts,
     const BPACKMatrix* process_tree_owner);
    template BPACKMatrix<double>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const CSRGraph<int>& graph, const opts_t& opts,
     const BPACKMatrix* process_tree_owner);
    template BPACKMatrix<std::complex<float>>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const CSRGraph<int>& graph, const opts_t& opts,
     const BPACKMatrix* process_tree_owner);
    template BPACKMatrix<std::complex<double>>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const CSRGraph<int>& graph, const opts_t& opts,
     const BPACKMatrix* process_tree_owner);

    template BPACKMatrix<float>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const CSRGraph<long>& graph, const opts_t& opts,
     const BPACKMatrix* process_tree_owner);
    template BPACKMatrix<double>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const CSRGraph<long>& graph, const opts_t& opts,
     const BPACKMatrix* process_tree_owner);
    template BPACKMatrix<std::complex<float>>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const CSRGraph<long>& graph, const opts_t& opts,
     const BPACKMatrix* process_tree_owner);
    template BPACKMatrix<std::complex<double>>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const CSRGraph<long>& graph, const opts_t& opts,
     const BPACKMatrix* process_tree_owner);

    template BPACKMatrix<float>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const CSRGraph<long long int>& graph, const opts_t& opts,
     const BPACKMatrix* process_tree_owner);
    template BPACKMatrix<double>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const CSRGraph<long long int>& graph, const opts_t& opts,
     const BPACKMatrix* process_tree_owner);
    template BPACKMatrix<std::complex<float>>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const CSRGraph<long long int>& graph, const opts_t& opts,
     const BPACKMatrix* process_tree_owner);
    template BPACKMatrix<std::complex<double>>::BPACKMatrix
    (const MPIComm& c, const structured::ClusterTree& tree,
     const CSRGraph<long long int>& graph, const opts_t& opts,
     const BPACKMatrix* process_tree_owner);

  } // end namespace bpack
} // end namespace strumpack
