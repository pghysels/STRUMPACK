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
#include <cstring>
#include <iostream>
using namespace std;

#include "StrumpackSparseSolver.hpp"
#include "misc/RandomWrapper.hpp"
#include "sparse/CSRMatrix.hpp"

using namespace strumpack;

#define ERROR_TOLERANCE 1e2
#define SOLVE_TOLERANCE 1e-12

// With Cholesky(), or with the options of the CUDA solver for symmetric
// positive definite matrices and factor(), which is LU without CUDA. If
// gpu is false, or in a build without GPU support, Cholesky() must
// factor every front by Cholesky.
template <typename scalar_t, typename integer_t>
int test_SPD_solver(int argc, const char *const argv[],
                    CSRMatrix<scalar_t, integer_t> &A, bool Cholesky,
                    bool gpu = true) {
  using real_t = typename RealType<scalar_t>::value_type;
  StrumpackSparseSolver<scalar_t, integer_t> spss;
  spss.options().set_from_command_line(argc, argv);
  if (!gpu)
    spss.options().disable_gpu();

  int N = A.size();
  vector<scalar_t> b(N), x(N), x_exact(N);
  {
    auto rgen = random::make_default_random_generator<real_t>();
    for (auto &xi : x_exact)
      xi = rgen->get();
  }
  A.spmv(x_exact.data(), b.data());

  spss.options().set_Krylov_solver(KrylovSolver::DIRECT);
  if (Cholesky) {
    spss.set_matrix(A);
    if (spss.Cholesky() != ReturnCode::SUCCESS) {
      cout << "problem during Cholesky factorization of the matrix." << endl;
      return 1;
    }
    size_t n, nLU;
    spss.Cholesky_fronts(n, nLU);
    if (!spss.options().use_gpu() && (n == 0 || nLU != 0)) {
      cout << "NOT FACTORED BY CHOLESKY!" << endl;
      return 1;
    }
  } else {
    spss.set_lower_triangle_matrix(A);
    spss.options().enable_symmetric();
    spss.options().enable_positive_definite();
    spss.options().set_matching(strumpack::MatchingJob::NONE);
    if (spss.reorder() != ReturnCode::SUCCESS) {
      cout << "problem with reordering of the matrix." << endl;
      return 1;
    }
    if (spss.factor() != ReturnCode::SUCCESS) {
      cout << "problem during factorization of the matrix." << endl;
      return 1;
    }
  }
  spss.solve(b.data(), x.data());

  auto comp_scal_res = A.max_scaled_residual(x.data(), b.data());
  cout << "# COMPONENTWISE SCALED RESIDUAL = " << comp_scal_res << endl;

  blas::axpy(N, scalar_t(-1.), x_exact.data(), 1, x.data(), 1);
  auto nrm_error = blas::nrm2(N, x.data(), 1);
  auto nrm_x_exact = blas::nrm2(N, x_exact.data(), 1);
  cout << "# RELATIVE ERROR = " << (nrm_error / nrm_x_exact) << endl;

  if (comp_scal_res > ERROR_TOLERANCE * spss.options().rel_tol()) {
    cout << "RESIDUAL TOO LARGE!" << endl;
    return 1;
  }
  return 0;
}

template <typename real_t, typename integer_t>
int read_matrix_and_run_tests(int argc, const char *const argv[]) {
  string f(argv[1]);
  CSRMatrix<real_t, integer_t> A;
  if (A.read_matrix_market(f) == 0)
    return test_SPD_solver(argc, argv, A, false) +
           test_SPD_solver(argc, argv, A, true);
  else {
    CSRMatrix<complex<real_t>, integer_t> Acomplex;
    if (Acomplex.read_matrix_market(f)) {
      std::cerr << "Could not read matrix from file." << std::endl;
      return 1;
    }
    return test_SPD_solver(argc, argv, Acomplex, false) +
           test_SPD_solver(argc, argv, Acomplex, true);
  }
}

// the 7-point Laplacian of an n^3 grid
CSRMatrix<double, int> Laplacian3d(int n) {
  int N = n * n * n;
  vector<int> ptr(1, 0), ind;
  vector<double> val;
  for (int r = 0; r < N; r++) {
    int x = r % n, y = (r / n) % n, z = r / (n * n);
    auto add = [&](bool inside, int c, double v) {
      if (inside) {
        ind.push_back(c);
        val.push_back(v);
      }
    };
    add(z > 0, r - n * n, -1.);
    add(y > 0, r - n, -1.);
    add(x > 0, r - 1, -1.);
    add(true, r, 6.);
    add(x < n - 1, r + 1, -1.);
    add(y < n - 1, r + n, -1.);
    add(z < n - 1, r + n * n, -1.);
    ptr.push_back(ind.size());
  }
  return CSRMatrix<double, int>(N, ptr.data(), ind.data(), val.data());
}

int main(int argc, char *argv[]) {
  if (argc < 2) {
    cout
        << "Solve a linear system with a matrix given in matrix market format\n"
        << "using the sequential/multithreaded C++ STRUMPACK interface.\n\n"
        << "Usage: \n\t./testMMdouble bcsstm08.mtx" << endl;
    return 1;
  }
  cout << "# Running with:\n# ";
#if defined(_OPENMP)
  cout << "OMP_NUM_THREADS=" << omp_get_max_threads() << " ";
#endif
  for (int i = 0; i < argc; i++)
    cout << argv[i] << " ";
  cout << endl;

  int ierr = 0;
  // ierr = read_matrix_and_run_tests<float,int>(argc, argv);
  // if (ierr) return ierr;
  ierr = read_matrix_and_run_tests<double, int>(argc, argv);
  if (ierr)
    return ierr;
  // ierr = read_matrix_and_run_tests<float,long long int>(argc, argv);
  // if (ierr) return ierr;
  ierr = read_matrix_and_run_tests<double, long long int>(argc, argv);
  if (ierr)
    return ierr;
  auto A = Laplacian3d(12);
  return test_SPD_solver(argc, argv, A, true, false);
}
