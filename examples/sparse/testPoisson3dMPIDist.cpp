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
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>
#include "StrumpackSparseSolverMPIDist.hpp"
#include "sparse/CSRMatrix.hpp"
#include "misc/TaskTimer.hpp"

typedef double scalar;

using namespace strumpack;

// The 7-point Laplacian on an n^3 grid, unknown ind = z + y n + x n^2,
// assembled by each rank for its own block of rows: no rank holds the
// whole matrix (at 800^3 it has 3.6e9 nonzeros, more than an int counts
// and than CSRMatrixMPI's scatter from the root, with int counts and
// displacements, can send).  integer is int while the nonzeros fit, else
// int64_t (see main).
template<typename integer> void
solve(int n, int nrhs, int argc, char* argv[]) {
  int rank, P;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &P);

  StrumpackSparseSolverMPIDist<scalar,integer> spss(MPI_COMM_WORLD);
  spss.options().set_matching(MatchingJob::NONE);
  spss.options().set_reordering_method(ReorderingStrategy::GEOMETRIC);
  spss.options().set_from_command_line(argc, argv);

  const integer nn = n, n2 = nn * nn, N = nn * n2;
  std::vector<integer> dist(P+1);
  for (int p=0; p<=P; p++)
    dist[p] = integer((long long)N * p / P);
  const integer begin = dist[rank], end = dist[rank+1];
  std::vector<integer> ptr(end - begin + 1), ind;
  std::vector<scalar> val;
  ind.reserve(7 * std::size_t(end - begin));
  val.reserve(7 * std::size_t(end - begin));
  auto add = [&](integer j, scalar v) { ind.push_back(j); val.push_back(v); };
  ptr[0] = 0;
  for (integer row=begin; row<end; row++) {
    const integer zdim = row % nn, ydim = row / nn % nn, xdim = row / n2;
    add(row, 6.0);
    if (zdim > 0)    add(row-1, -1.0);   // left
    if (zdim < nn-1) add(row+1, -1.0);   // right
    if (ydim > 0)    add(row-nn, -1.0);  // front
    if (ydim < nn-1) add(row+nn, -1.0);  // back
    if (xdim > 0)    add(row-n2, -1.0);  // up
    if (xdim < nn-1) add(row+n2, -1.0);  // down
    ptr[row-begin+1] = integer(ind.size());
  }
  CSRMatrixMPI<scalar,integer> Adist
    (end - begin, ptr.data(), ind.data(), val.data(), dist.data(),
     MPI_COMM_WORLD, true);
  // (the matrix keeps its own copy)
  std::vector<integer>().swap(ptr);
  std::vector<integer>().swap(ind);
  std::vector<scalar>().swap(val);

  auto n_local = Adist.local_rows();
  DenseMatrix<scalar> b(n_local, nrhs), x(n_local, nrhs),
    x_exact(n_local, nrhs);
#if 1
  x_exact.random();
  Adist.spmv(x_exact, b);
#else
  // pick 2 sources in the domain
  long long int sources[2] =
    {n/2 + n * (n/2) + n*n * (n/3),
     n/2 + n * (2*n/3) + n*n * (n/2)};
  auto begin_row = Adist.dist()[rank];
  auto end_row = Adist.dist()[rank+1];
  b.zero();
  for (auto i : sources)
    if (i >= begin_row && i < end_row)
      for (std::size_t j=0; j<b.cols(); j++)
        b(i - begin_row, j) = 1.;
#endif

  // The coordinates of the unknowns, which H2 fronts need: a GEOMETRIC
  // reordering finds them from the grid, any other ordering (METIS,
  // ParMETIS, ...) takes them from here, each rank its own rows.  Unknown
  // ind is at (ind % n, ind / n % n, ind / n^2), as the GEOMETRIC
  // ordering places it.  Given with their count, they can come before the
  // matrix (as an application that sets the matrix at factor time needs).
  if (spss.options().compression() == CompressionType::H2 &&
      spss.options().reordering_method() != ReorderingStrategy::GEOMETRIC) {
    const long long begin = Adist.dist()[rank];
    std::vector<double> xyz(3 * std::size_t(n_local));
    for (integer i=0; i<n_local; i++) {
      const long long ind = begin + i, m = n;
      xyz[3*i] = ind % m;  xyz[3*i+1] = ind / m % m;
      xyz[3*i+2] = ind / (m * m);
    }
    spss.set_coordinates(xyz.data(), n_local, 3);
  }
  spss.set_matrix(Adist);
  spss.reorder(n, n, n);
  spss.factor();
  spss.solve(b, x);

  auto scaled_res = Adist.max_scaled_residual(x, b);
  x.scaled_add(-1., x_exact);
  auto relerr = x.normF() / x_exact.normF();
  if (!rank) {
    std::cout << "# COMPONENTWISE SCALED RESIDUAL = "
              << scaled_res << std::endl;
    std::cout << "# relative error = ||x-x_exact||_F/||x_exact||_F = "
              << relerr << std::endl;
  }
}

int main(int argc, char* argv[]) {
  int thread_level, rank;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &thread_level);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (thread_level != MPI_THREAD_MULTIPLE && rank == 0)
    std::cout << "MPI implementation does not support MPI_THREAD_MULTIPLE, "
      " which might be required for PT-Scotch and/or SLATE" << std::endl;
  {
    int n = 30, nrhs = 1;
    if (argc > 1) n = atoi(argv[1]); // get grid size
    else std::cout << "# please provide grid size" << std::endl;
    // get number of right-hand sides
    if (argc > 2) nrhs = std::max(1, atoi(argv[2]));
    // 32-bit indices while the nonzeros fit in an int (n <= 674)
    const long long N = 1LL * n * n * n, nnz = 7 * N - 6LL * n * n;
    const bool wide = nnz > std::numeric_limits<int>::max();
    if (!rank)
      std::cout << "solving 3D " << n << "^3 Poisson problem"
                << " with " << nrhs << " right hand sides"
                << (wide ? ", 64-bit indices" : "") << std::endl;
    if (wide) solve<std::int64_t>(n, nrhs, argc, argv);
    else solve<int>(n, nrhs, argc, argv);
  }
  TimerList::Finalize();   // STRUMPACK_TASK_TIMERS is ON in this build: the
                           // per-task table, summed and min/max over the ranks
  scalapack::Cblacs_exit(1);
  MPI_Finalize();
  return 0;
}
