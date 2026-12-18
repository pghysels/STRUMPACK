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
#include <algorithm>
#include <limits>
#include <numeric>

#include "StrumpackSparseSolverMPIDist.hpp"
#include "misc/TaskTimer.hpp"
#include "misc/Tools.hpp"
#include "sparse/EliminationTreeMPIDist.hpp"
#include "sparse/fronts/Front.hpp"
#include "iterative/IterativeSolversMPI.hpp"
#include "sparse/ordering/MatrixReorderingMPI.hpp"
#include "sparse/Redistribute.hpp"
#include "sparse/fronts/Front.hpp"

namespace strumpack {

  template<typename scalar_t,typename integer_t>
  SparseSolverMPIDist<scalar_t,integer_t>::
  SparseSolverMPIDist(MPI_Comm comm, bool verbose) :
    SparseSolverMPIDist<scalar_t,integer_t>
    (comm, 0, nullptr, verbose) {
  }

  template<typename scalar_t,typename integer_t>
  SparseSolverMPIDist<scalar_t,integer_t>::
  ~SparseSolverMPIDist() = default;

  template<typename scalar_t,typename integer_t>
  SparseSolverMPIDist<scalar_t,integer_t>::
  SparseSolverMPIDist
  (MPI_Comm comm, int argc, char* argv[], bool verbose) :
    SparseSolverBase<scalar_t,integer_t>
    (argc, argv, verbose, !mpi_rank(comm)), comm_(comm) {
    if (opts_.verbose() && is_root_)
      std::cout << "# using " << comm_.size()
                << " MPI processes" << std::endl;
#if defined(STRUMPACK_USE_SLATE_SCALAPACK)
    int thread_level;
    MPI_Query_thread(&thread_level);
    if (thread_level != MPI_THREAD_MULTIPLE && !mpi_rank(comm))
      std::cerr << "WARNING: MPI_THREAD_MULTIPLE is required for SLATE"
                << std::endl;
#else
    if (opts_.use_gpu() && !mpi_rank(comm))
      std::cerr
        << "-------------------------------------------------------" << std::endl
        << "WARNING: SLATE is required for full GPU support." << std::endl
        << "SLATE is a GPU-capable replacement for ScaLAPACK, see" << std::endl
        << "   https://github.com/icl-utk-edu/slate" << std::endl
        << "Configure with -DTPL_ENABLE_SLATE=ON" << std::endl
        << "and set the SLATE_DIR environment variable." << std::endl
        << "-------------------------------------------------------" << std::endl;
#endif
  }

  template<typename scalar_t,typename integer_t> MPI_Comm
  SparseSolverMPIDist<scalar_t,integer_t>::comm() const {
    return comm_.comm();
  }

  template<typename scalar_t,typename integer_t>
  MatrixReordering<scalar_t,integer_t>*
  SparseSolverMPIDist<scalar_t,integer_t>::reordering() {
    return nd_mpi_.get();
  }
  template<typename scalar_t,typename integer_t>
  const MatrixReordering<scalar_t,integer_t>*
  SparseSolverMPIDist<scalar_t,integer_t>::reordering() const {
    return nd_mpi_.get();
  }

  template<typename scalar_t,typename integer_t> void
  SparseSolverMPIDist<scalar_t,integer_t>::broadcast_matrix
  (const CSRMatrix<scalar_t,integer_t>& A) {
    mat_mpi_.reset
      (new CSRMatrixMPI<scalar_t,integer_t>(&A, comm_, true));
    this->factored_ = this->reordered_ = false;
  }

  template<typename scalar_t,typename integer_t> void
  SparseSolverMPIDist<scalar_t,integer_t>::broadcast_csr_matrix
  (integer_t N, const integer_t* row_ptr, const integer_t* col_ind,
   const scalar_t* values, bool symmetric_pattern) {
    CSRMatrix<scalar_t,integer_t> mat_seq
      (N, row_ptr, col_ind, values, symmetric_pattern);
    mat_mpi_.reset
      (new CSRMatrixMPI<scalar_t,integer_t>(&mat_seq, comm_, true));
    this->factored_ = this->reordered_ = false;
  }

  template<typename scalar_t,typename integer_t> void
  SparseSolverMPIDist<scalar_t,integer_t>::set_matrix
  (const CSRMatrixMPI<scalar_t,integer_t>& A) {
    mat_mpi_.reset(new CSRMatrixMPI<scalar_t,integer_t>(A));
    this->factored_ = this->reordered_ = false;
  }

  template<typename scalar_t,typename integer_t> void
  SparseSolverMPIDist<scalar_t,integer_t>::set_distributed_csr_matrix
  (integer_t local_rows, const integer_t* row_ptr, const integer_t* col_ind,
   const scalar_t* values, const integer_t* dist, bool symmetric_pattern) {
    mat_mpi_.reset
      (new CSRMatrixMPI<scalar_t,integer_t>
       (local_rows, row_ptr, col_ind, values, dist,
        comm_, symmetric_pattern));
    this->factored_ = this->reordered_ = false;
  }

  template<typename scalar_t,typename integer_t> void
  SparseSolverMPIDist<scalar_t,integer_t>::set_MPIAIJ_matrix
  (integer_t local_rows, const integer_t* d_ptr, const integer_t* d_ind,
   const scalar_t* d_val, const integer_t* o_ptr, const integer_t* o_ind,
   const scalar_t* o_val, const integer_t* garray) {
    mat_mpi_.reset
      (new CSRMatrixMPI<scalar_t,integer_t>
       (local_rows, d_ptr, d_ind, d_val, o_ptr, o_ind, o_val,
        garray, comm_));
    this->factored_ = this->reordered_ = false;
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  SparseSolverMPIDist<scalar_t,integer_t>::set_coordinates
  (const double* xyz, int dim) {
    if (!mat_mpi_) return ReturnCode::MATRIX_NOT_SET;
    return set_coordinates(xyz, mat_mpi_->local_rows(), dim);
  }

  // (no matrix needed: gather_coordinates makes the distribution from the
  // ranks' counts and checks it against the matrix's)
  template<typename scalar_t,typename integer_t> ReturnCode
  SparseSolverMPIDist<scalar_t,integer_t>::set_coordinates
  (const double* xyz, integer_t points, int dim) {
    this->check_coordinate_dim(dim);
    if (points < 0)
      throw std::invalid_argument
        ("set_coordinates: a negative number of points, "
         + std::to_string(points));
    xyz_local_.assign(xyz, xyz + std::size_t(points) * dim);
    xyz_dist_.clear();
    this->xyz_.clear();
    this->xyz_rows_.clear();
    this->xyz_dim_ = dim;
    return this->coordinates_set();
  }

  // The rows whose points this rank's H2 fronts will ask for, fetched from
  // the ranks holding them in one exchange.  Rows are requested in sorted
  // order, and a block distribution makes the owners ascend with them, so
  // the sorted rows are the request buffer as they are, and the replies,
  // placed in rank order, line up with them.  (Not MPIComm::all_to_all_v:
  // it places what it receives starting from the receiving rank.)
  template<typename scalar_t,typename integer_t> bool
  SparseSolverMPIDist<scalar_t,integer_t>::gather_coordinates() {
    const int d = this->xyz_dim_, P = comm_.size(), rank = comm_.rank();
    // the rows the ranks gave points for, which must be the matrix's
    // distribution (permute leaves it as the application set it, so it
    // is the application's, also after a reordering); the same on every
    // rank, so all of them return here or none
    integer_t mine = integer_t(xyz_local_.size() / d);
    xyz_dist_.assign(P + 1, 0);
    MPI_Allgather(&mine, 1, mpi_type<integer_t>(), xyz_dist_.data() + 1, 1,
                  mpi_type<integer_t>(), comm_.comm());
    std::partial_sum(xyz_dist_.begin(), xyz_dist_.end(), xyz_dist_.begin());
    const auto& md = mat_mpi_->dist();
    if (!std::equal(xyz_dist_.begin(), xyz_dist_.end(), md.begin(), md.end()))
      return false;
    std::vector<integer_t> rows;
    if (tree_mpi_dist_ && tree_mpi_dist_->root())
      tree_mpi_dist_->root()->coordinate_indices(opts_, rows);
    // (the rows of this rank's fronts, all held in local_iperm)
    const auto& ip = nd_mpi_->local_iperm();
    for (auto& r : rows) r = ip[r];
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    // rows asked of each rank (nask), rows each rank asks of this one
    // (nget), and where they start
    std::vector<int> nask(P, 0), nget(P), dask(P, 0), dget(P, 0);
    for (auto r : rows)
      nask[std::upper_bound(xyz_dist_.begin(), xyz_dist_.end(), r)
           - xyz_dist_.begin() - 1]++;
    MPI_Alltoall(nask.data(), 1, MPI_INT, nget.data(), 1, MPI_INT,
                 comm_.comm());
    if (std::max(rows.size(), std::accumulate
                 (nget.begin(), nget.end(), std::size_t(0))) >
        std::size_t(std::numeric_limits<int>::max()))
      throw std::overflow_error
        ("set_coordinates: over 2^31 points to exchange on one rank");
    for (int p=1; p<P; p++) {
      dask[p] = dask[p-1] + nask[p-1];
      dget[p] = dget[p-1] + nget[p-1];
    }
    const std::size_t total = std::size_t(dget[P-1]) + nget[P-1];
    std::vector<integer_t> asked(total);
    MPI_Alltoallv(rows.data(), nask.data(), dask.data(), mpi_type<integer_t>(),
                  asked.data(), nget.data(), dget.data(),
                  mpi_type<integer_t>(), comm_.comm());
    const integer_t lo = xyz_dist_[rank];
    std::vector<double> reply(total * d);
    for (std::size_t i=0; i<total; i++)
      std::copy_n(xyz_local_.data() + std::size_t(asked[i] - lo) * d, d,
                  reply.data() + i * d);
    MPI_Datatype point;
    MPI_Type_contiguous(d, MPI_DOUBLE, &point);
    MPI_Type_commit(&point);
    this->xyz_.resize(rows.size() * d);
    MPI_Alltoallv(reply.data(), nget.data(), dget.data(), point,
                  this->xyz_.data(), nask.data(), dask.data(), point,
                  comm_.comm());
    MPI_Type_free(&point);
    this->xyz_rows_ = std::move(rows);
    if (opts_.verbose()) {
      const auto most = comm_.reduce
        ((long long)(this->xyz_rows_.size()), MPI_MAX);
      if (this->is_root_)
        std::cout << "#   - coordinates: at most "
                  << number_format_with_commas(most) << " of "
                  << number_format_with_commas(mat_mpi_->size())
                  << " points fetched on a rank, for its H2 fronts"
                  << std::endl;
    }
    return true;
  }

  template<typename scalar_t,typename integer_t> integer_t
  SparseSolverMPIDist<scalar_t,integer_t>::input_row(integer_t i) const {
    return nd_mpi_->local_iperm()[i];
  }

  template<typename scalar_t,typename integer_t> void
  SparseSolverMPIDist<scalar_t,integer_t>::update_matrix_values
  (const CSRMatrixMPI<scalar_t,integer_t>& A) {
    if (!(mat_mpi_ && A.local_rows() == mat_mpi_->local_rows() &&
          A.local_nnz() <= mat_mpi_->local_nnz())) {
      // matrix() has been made symmetric, can have more nonzeros
      this->print_wrong_sparsity_error();
      return;
    }
    mat_mpi_.reset(new CSRMatrixMPI<scalar_t,integer_t>(A));
    redistribute_values();
  }

  template<typename scalar_t,typename integer_t> void
  SparseSolverMPIDist<scalar_t,integer_t>::update_matrix_values
  (integer_t local_rows, const integer_t* row_ptr, const integer_t* col_ind,
   const scalar_t* values, const integer_t* dist, bool symmetric_pattern) {
    if (!(mat_mpi_ && local_rows == mat_mpi_->local_rows() &&
          row_ptr[local_rows]-row_ptr[0] <= mat_mpi_->local_nnz())) {
      // matrix() has been made symmetric, can have more nonzeros
      this->print_wrong_sparsity_error();
      return;
    }
    mat_mpi_.reset
      (new CSRMatrixMPI<scalar_t,integer_t>
       (local_rows, row_ptr, col_ind, values, dist,
        comm_, symmetric_pattern));
    redistribute_values();
  }

  template<typename scalar_t,typename integer_t> void
  SparseSolverMPIDist<scalar_t,integer_t>::update_MPIAIJ_matrix_values
  (integer_t local_rows, const integer_t* d_ptr, const integer_t* d_ind,
   const scalar_t* d_val, const integer_t* o_ptr, const integer_t* o_ind,
   const scalar_t* o_val, const integer_t* garray) {
    if (!(mat_mpi_ && local_rows == mat_mpi_->local_rows())) {
      // matrix() has been made symmetric, can have more nonzeros
      this->print_wrong_sparsity_error();
      return;
    }
    mat_mpi_.reset
      (new CSRMatrixMPI<scalar_t,integer_t>
       (local_rows, d_ptr, d_ind, d_val, o_ptr, o_ind, o_val,
        garray, comm_));
    redistribute_values();
  }

  template<typename scalar_t,typename integer_t> void
  SparseSolverMPIDist<scalar_t,integer_t>::redistribute_values() {
    if (this->reordered_) {
      matrix()->apply_matching(this->matching_);
      matrix()->equilibrate(this->equil_);
      matrix()->symmetrize_sparsity();
      tree_mpi_dist_->update_values(opts_, *mat_mpi_, *nd_mpi_);
      if (opts_.compression() != CompressionType::NONE)
        separator_reordering();
    }
    this->factored_ = false;
  }

  template<typename scalar_t,typename integer_t> void
  SparseSolverMPIDist<scalar_t,integer_t>::setup_reordering() {
    nd_mpi_.reset
      (new MatrixReorderingMPI<scalar_t,integer_t>
       (mat_mpi_->size(), comm_));
  }

  template<typename scalar_t,typename integer_t> int
  SparseSolverMPIDist<scalar_t,integer_t>::compute_reordering
  (const int* p, int base, int nx, int ny, int nz,
   int components, int width) {
    if (p) return nd_mpi_->set_permutation(opts_, *mat_mpi_, p, base);
    return nd_mpi_->nested_dissection
      (opts_, *mat_mpi_, nx, ny, nz, components, width);
  }

  template<typename scalar_t,typename integer_t> void
  SparseSolverMPIDist<scalar_t,integer_t>::separator_reordering() {
    if (opts_.replace_tiny_pivots() && opts_.matching() == MatchingJob::NONE) {
      auto shifted_mat = mat_mpi_->add_missing_diagonal(opts_.pivot_threshold());
      tree_mpi_dist_->separator_reordering(opts_, *shifted_mat);
    } else
      tree_mpi_dist_->separator_reordering(opts_, *mat_mpi_);
  }

  template<typename scalar_t,typename integer_t> void
  SparseSolverMPIDist<scalar_t,integer_t>::setup_tree() {
    if (opts_.replace_tiny_pivots() && opts_.matching() == MatchingJob::NONE) {
      auto shifted_mat = mat_mpi_->add_missing_diagonal(opts_.pivot_threshold());
      tree_mpi_dist_.reset
        (new EliminationTreeMPIDist<scalar_t,integer_t>
         (opts_, *shifted_mat, *nd_mpi_, comm_));
    } else
      tree_mpi_dist_.reset
        (new EliminationTreeMPIDist<scalar_t,integer_t>
         (opts_, *mat_mpi_, *nd_mpi_, comm_));
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  SparseSolverMPIDist<scalar_t,integer_t>::solve_internal
  (int nrhs, const scalar_t* b, int ldb,
   scalar_t* x, int ldx, bool use_initial_guess) {
    if (!nrhs) return ReturnCode::SUCCESS;
    auto N = mat_mpi_->local_rows();
    assert(ldb >= N);
    assert(ldx >= N);
    assert(nrhs >= 1);
    auto B = ConstDenseMatrixWrapperPtr(N, nrhs, b, ldb);
    DenseMW_t X(N, nrhs, x, N);
    return this->solve(*B, X, use_initial_guess);
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  SparseSolverMPIDist<scalar_t,integer_t>::solve_internal
  (const DenseM_t& b, DenseM_t& x, bool use_initial_guess) {
    using real_t = typename RealType<scalar_t>::value_type;

    // reordering has to be called, even for the iterative solvers
    if (!this->reordered_) {
      ReturnCode ierr = this->reorder();
      if (ierr != ReturnCode::SUCCESS) return ierr;
    }

    // factor needs to be called, except for the non-preconditioned
    // solvers
    if (!this->factored_ &&
        opts_.Krylov_solver() != KrylovSolver::GMRES &&
        opts_.Krylov_solver() != KrylovSolver::BICGSTAB) {
      ReturnCode ierr = this->factor();
      if (ierr != ReturnCode::SUCCESS) return ierr;
    }

    assert(std::size_t(mat_mpi_->local_rows()) == b.rows());
    assert(b.rows() == x.rows());
    assert(b.cols() == x.cols());
    TaskTimer t("solve");
    this->perf_counters_start();
    t.start();
    auto nloc = x.rows();
    this->Krylov_its_ = 0;

    auto bloc = b;
    if (opts_.matching() == MatchingJob::MAX_DIAGONAL_PRODUCT_SCALING)
      bloc.scale_rows_real(this->matching_.R);
    if (this->equil_.type == EquilibrationType::ROW ||
        this->equil_.type == EquilibrationType::BOTH)
      bloc.scale_rows_real(this->equil_.R);

    if (use_initial_guess &&
        opts_.Krylov_solver() != KrylovSolver::DIRECT) {
      if (opts_.matching() == MatchingJob::MAX_DIAGONAL_PRODUCT_SCALING ||
          this->equil_.type == EquilibrationType::COLUMN ||
          this->equil_.type == EquilibrationType::BOTH) {
        std::vector<real_t> C(nloc, 1.);
        if (this->equil_.type == EquilibrationType::COLUMN ||
            this->equil_.type == EquilibrationType::BOTH)
          for (std::size_t i=0; i<nloc; i++)
            C[i] /= this->equil_.C[i + mat_mpi_->begin_row()];
        if (opts_.matching() == MatchingJob::MAX_DIAGONAL_PRODUCT_SCALING)
          for (std::size_t i=0; i<nloc; i++)
            C[i] /= this->matching_.C[i + mat_mpi_->begin_row()];
        x.scale_rows_real(C);

        // TODO this needs to apply the (inverse) matching permutation!!
      }
    }

    auto spmv = [&](const scalar_t* x, scalar_t* y) {
      mat_mpi_->spmv(x, y);
    };

    auto gmres =
      [&](const std::function<void(scalar_t*)>& prec) {
        assert(x.cols() == 1);
        iterative::GMResMPI<scalar_t>
          (comm_, spmv, prec, nloc, x.data(), bloc.data(),
           opts_.rel_tol(), opts_.abs_tol(),
           this->Krylov_its_, opts_.maxit(),
           opts_.gmres_restart(), opts_.GramSchmidt_type(),
           use_initial_guess, opts_.verbose() && is_root_);
      };
    auto bicgstab =
      [&](const std::function<void(scalar_t*)>& prec) {
        assert(x.cols() == 1);
        iterative::BiCGStabMPI<scalar_t>
          (comm_, spmv, prec, nloc, x.data(), bloc.data(),
           opts_.rel_tol(), opts_.abs_tol(),
           this->Krylov_its_, opts_.maxit(),
           use_initial_guess, opts_.verbose() && is_root_);
      };
    auto MFsolve =
      [&](scalar_t* w) {
        DenseMW_t X(nloc, x.cols(), w, x.ld());
        tree()->multifrontal_solve_dist(X, mat_mpi_->dist());
      };
    auto refine =
      [&]() {
        iterative::IterativeRefinementMPI<scalar_t,integer_t>
          (comm_, *mat_mpi_,
           [&](DenseM_t& w) {
             tree()->multifrontal_solve_dist(w, mat_mpi_->dist()); },
           x, bloc, opts_.rel_tol(), opts_.abs_tol(),
           this->Krylov_its_, opts_.maxit(),
           use_initial_guess, opts_.verbose() && is_root_);
      };

    switch (opts_.Krylov_solver()) {
    case KrylovSolver::AUTO: {
      if (opts_.compression() != CompressionType::NONE && x.cols() == 1)
        gmres(MFsolve);
      else refine();
    }; break;
    case KrylovSolver::REFINE: {
      refine();
    }; break;
    case KrylovSolver::GMRES: {
      gmres([](scalar_t*){});
    }; break;
    case KrylovSolver::PREC_GMRES: {
      gmres(MFsolve);
    }; break;
    case KrylovSolver::BICGSTAB: {
      bicgstab([](scalar_t*){});
    }; break;
    case KrylovSolver::PREC_BICGSTAB: {
      bicgstab(MFsolve);
    }; break;
    case KrylovSolver::DIRECT: {
      // TODO bloc is already a copy, avoid extra copy?
      x = bloc;
      tree()->multifrontal_solve_dist(x, mat_mpi_->dist());
    }; break;
    }

    if (this->equil_.type == EquilibrationType::COLUMN ||
        this->equil_.type == EquilibrationType::BOTH)
      x.scale_rows_real(this->equil_.C.data() + mat_mpi_->begin_row());
    if (opts_.matching() != MatchingJob::NONE) {
      permute_vector(x, this->matching_.Q, mat_mpi_->dist(), comm_);
      if (opts_.matching() == MatchingJob::MAX_DIAGONAL_PRODUCT_SCALING)
        x.scale_rows_real(this->matching_.C.data() + mat_mpi_->begin_row());
    }

    t.stop();
    this->perf_counters_stop("DIRECT/GMRES solve");
    this->print_solve_stats(t);
    return ReturnCode::SUCCESS;
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  SparseSolverMPIDist<scalar_t,integer_t>::solve_internal
  (const scalar_t* b, scalar_t* x, bool use_initial_guess) {
    auto N = mat_mpi_->local_rows();
    auto B = ConstDenseMatrixWrapperPtr(N, 1, b, N);
    DenseMW_t X(N, 1, x, N);
    return this->solve(*B, X, use_initial_guess);
  }

  template<typename scalar_t,typename integer_t> void
  SparseSolverMPIDist<scalar_t,integer_t>::perf_counters_stop
  (const std::string& s) {
    if (opts_.verbose()) {
#if defined(STRUMPACK_USE_PAPI)
      float rtime1=0., ptime1=0., mflops=0.;
      long_long flpops1=0;
#pragma omp parallel reduction(+:flpops1) reduction(max:rtime1) \
  reduction(max:ptime1)
      PAPI_flops(&rtime1, &ptime1, &flpops1, &mflops);
      float papi_total_flops = flpops1 - this->flpops_;
      papi_total_flops = comm_.all_reduce(papi_total_flops, MPI_SUM);

      // TODO memory usage with PAPI

      if (is_root_) {
        std::cout << "# " << s << " PAPI stats:" << std::endl;
        std::cout << "#   - total flops = " << papi_total_flops << std::endl;
        std::cout << "#   - flop rate = "
                  <<  papi_total_flops/(rtime1-this->rtime_)/1e9
                  << " GFlops/s" << std::endl;
        std::cout << "#   - real time = " << rtime1-this->rtime_
                  << " sec" << std::endl;
        std::cout << "#   - processor time = " << ptime1-this->ptime_
                  << " sec" << std::endl;
      }
#endif
#if defined(STRUMPACK_COUNT_FLOPS)
      auto df = params::flops - this->f0_;
      long long int flopsbytes[2] = {df, params::bytes_moved - this->b0_};
      comm_.all_reduce(flopsbytes, 2, MPI_SUM);
      this->ftot_ = flopsbytes[0];
      this->btot_ = flopsbytes[1];
      this->fmin_ = comm_.all_reduce(df, MPI_MIN);
      this->fmax_ = comm_.all_reduce(df, MPI_MAX);
#endif
    }
  }

  template<typename scalar_t,typename integer_t> void
  SparseSolverMPIDist<scalar_t,integer_t>::
  reduce_flop_counters() const {
#if defined(STRUMPACK_COUNT_FLOPS)
    std::array<long long int,19> flops = {
      params::random_flops.load(),
      params::ID_flops.load(),
      params::QR_flops.load(),
      params::ortho_flops.load(),
      params::reduce_sample_flops.load(),
      params::update_sample_flops.load(),
      params::extraction_flops.load(),
      params::CB_sample_flops.load(),
      params::sparse_sample_flops.load(),
      params::ULV_factor_flops.load(),
      params::schur_flops.load(),
      params::full_rank_flops.load(),
      params::f11_fill_flops.load(),
      params::f12_fill_flops.load(),
      params::f21_fill_flops.load(),
      params::f22_fill_flops.load(),
      params::f21_mult_flops.load(),
      params::invf11_mult_flops.load(),
      params::f12_mult_flops.load()
    };
    comm_.reduce(flops.data(), flops.size(), MPI_SUM);
    params::random_flops = flops[0];
    params::ID_flops = flops[1];
    params::QR_flops = flops[2];
    params::ortho_flops = flops[3];
    params::reduce_sample_flops = flops[4];
    params::update_sample_flops = flops[5];
    params::extraction_flops = flops[6];
    params::CB_sample_flops = flops[7];
    params::sparse_sample_flops = flops[8];
    params::ULV_factor_flops = flops[9];
    params::schur_flops = flops[10];
    params::full_rank_flops = flops[11];
    params::f11_fill_flops = flops[12];
    params::f12_fill_flops = flops[13];
    params::f21_fill_flops = flops[14];
    params::f22_fill_flops = flops[15];
    params::f21_mult_flops = flops[16];
    params::invf11_mult_flops = flops[17];
    params::f12_mult_flops = flops[18];
#endif
  }

  template<typename scalar_t,typename integer_t> void
  SparseSolverMPIDist<scalar_t,integer_t>::
  delete_factors_internal() {
    tree_mpi_dist_->delete_factors();
  }

  template<typename scalar_t,typename integer_t> DenseMatrix<scalar_t>
  SparseSolverMPIDist<scalar_t,integer_t>::schur_complement_internal() {
    using real_t = typename RealType<scalar_t>::value_type;
    // gathered on the root (see SparseSolver::schur_complement_internal)
    auto S = tree()->root()->schur_complement();
    const auto& s = this->schur_;
    const auto& eq = this->equil_;
    bool row = eq.type == EquilibrationType::ROW ||
      eq.type == EquilibrationType::BOTH;
    bool col = eq.type == EquilibrationType::COLUMN ||
      eq.type == EquilibrationType::BOTH;
    if (!row && !col) return S;
    // the row scaling of the Schur variables, from the processes
    // holding their rows
    std::vector<real_t> Rs(s.size(), 0.);
    if (row) {
      integer_t lo = mat_mpi_->begin_row(), hi = mat_mpi_->end_row();
      for (std::size_t i=0; i<s.size(); i++)
        if (s[i] >= lo && s[i] < hi) Rs[i] = eq.R[s[i]-lo];
      comm_.all_reduce(Rs, MPI_SUM);
    }
    for (std::size_t j=0; j<S.cols(); j++)
      for (std::size_t i=0; i<S.rows(); i++)
        S(i,j) /= (row ? Rs[i] : 1) * (col ? eq.C[s[j]] : 1);
    return S;
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  SparseSolverMPIDist<scalar_t,integer_t>::schur_solve_internal
  (const DenseM_t& b, DenseM_t& x, bool expand) {
    const auto& s = this->schur_;
    const auto& eq = this->equil_;
    bool row = eq.type == EquilibrationType::ROW ||
      eq.type == EquilibrationType::BOTH;
    bool col = eq.type == EquilibrationType::COLUMN ||
      eq.type == EquilibrationType::BOTH;
    integer_t lo = mat_mpi_->begin_row(), hi = mat_mpi_->end_row();
    DenseM_t v(b), xs;
    if (row) v.scale_rows_real(eq.R);
    if (expand) {
      xs = DenseM_t(s.size(), v.cols());
      for (std::size_t i=0; i<s.size(); i++)
        if (s[i] >= lo && s[i] < hi)
          for (std::size_t j=0; j<v.cols(); j++) {
            xs(i, j) = x(s[i]-lo, j);
            v(s[i]-lo, j) = col ? xs(i, j) / eq.C[s[i]] : xs(i, j);
          }
    }
    tree_mpi_dist_->schur_solve_dist(v, mat_mpi_->dist(), expand);
    if (expand) {
      x.copy(v);
      if (col) x.scale_rows_real(eq.C.data() + lo);
      // the given values, not their unscaled equilibrated ones
      for (std::size_t i=0; i<s.size(); i++)
        if (s[i] >= lo && s[i] < hi)
          for (std::size_t j=0; j<v.cols(); j++)
            x(s[i]-lo, j) = xs(i, j);
    } else {
      x.zero();
      for (std::size_t i=0; i<s.size(); i++)
        if (s[i] >= lo && s[i] < hi)
          for (std::size_t j=0; j<v.cols(); j++)
            x(s[i]-lo, j) = row ?
              v(s[i]-lo, j) / eq.R[s[i]-lo] : v(s[i]-lo, j);
    }
    return ReturnCode::SUCCESS;
  }

  // explicit template instantiations
  template class SparseSolverMPIDist<float,int>;
  template class SparseSolverMPIDist<double,int>;
  template class SparseSolverMPIDist<std::complex<float>,int>;
  template class SparseSolverMPIDist<std::complex<double>,int>;

  template class SparseSolverMPIDist<float,long int>;
  template class SparseSolverMPIDist<double,long int>;
  template class SparseSolverMPIDist<std::complex<float>,long int>;
  template class SparseSolverMPIDist<std::complex<double>,long int>;

  template class SparseSolverMPIDist<float,long long int>;
  template class SparseSolverMPIDist<double,long long int>;
  template class SparseSolverMPIDist<std::complex<float>,long long int>;
  template class SparseSolverMPIDist<std::complex<double>,long long int>;

} // end namespace strumpack
