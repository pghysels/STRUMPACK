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
// Cholesky factorization of the dense fronts (enable_symmetric() and
// enable_positive_definite(), MatchingJob::NONE) against LU, with the
// distributed (SparseSolverMPIDist) and the sequential solver, for
// float, double, complex<float> and complex<double>, and 32 and 64 bit
// integers. The matrix is the 7-point Laplacian of an n^3 grid, made
// Hermitian for a complex scalar type by a coupling of modulus 1 in the
// x direction (which keeps the spectrum of the real Laplacian). The
// checks, against LU on the same matrix:
//  - positive definite: no front falls back to LU, the solutions agree,
//    the factors have fewer nonzeros, the inertia is (0, 0, N) and the
//    pivot growth of the sequential solver is LU's;
//  - one diagonal entry shifted down (one negative eigenvalue): exactly
//    one front, the one of that unknown, is factored by LU;
//  - the whole diagonal shifted down by 1 (indefinite): some fronts fall
//    back, not all; by 12 (negative definite): all of them, the
//    distributed fronts at the top of the tree among them;
//  - singular, one unknown decoupled with a zero diagonal entry, with
//    replace_tiny_pivots: one front falls back, factor() returns what it
//    returns with LU, and the solutions agree;
//  - a dense matrix positive definite but for its last pivot: one front
//    by LU, restored exactly, so the solution is LU's to the bit.
// In each case the counts of SparseSolverBase::Cholesky_fronts() are
// checked, and the solutions agree to a tolerance scaled by the machine
// epsilon of the scalar type.
#include <iostream>
#include <vector>
#include <complex>
#include <limits>
using namespace std;

#include "StrumpackSparseSolver.hpp"
#include "StrumpackSparseSolverMPIDist.hpp"
#include "sparse/CSRMatrix.hpp"
#include "sparse/CSRMatrixMPI.hpp"
#include "dense/DistributedVector.hpp"
#include "misc/RandomWrapper.hpp"
using namespace strumpack;

// the Laplacian with the diagonal entry of row shift_row (all rows if
// shift_row < 0) shifted down by shift; with decouple, row and column
// shift_row have only their diagonal entry (set to 6 - shift)
template<typename scalar_t,typename integer_t> CSRMatrix<scalar_t,integer_t>
Laplacian3d(int n, scalar_t cx, double shift, integer_t shift_row,
            bool decouple=false) {
  integer_t N = integer_t(n) * n * n;
  vector<integer_t> ptr(N+1), ind;
  vector<scalar_t> val;
  for (integer_t r=0; r<N; r++) {
    integer_t x = r % n, y = (r / n) % n, z = r / (n * n);
    auto add = [&](integer_t c, scalar_t v) {
      if (decouple && (r == shift_row || c == shift_row) && r != c)
        return;
      ind.push_back(c);
      val.push_back(v);
    };
    if (z > 0) add(r - n * n, -1.);
    if (y > 0) add(r - n, -1.);
    if (x > 0) add(r - 1, -blas::my_conj(cx));
    bool shifted = (r == shift_row || shift_row < 0);
    add(r, scalar_t(6. - (shifted ? shift : 0.)));
    if (x < n-1) add(r + 1, -cx);
    if (y < n-1) add(r + n, -1.);
    if (z < n-1) add(r + n * n, -1.);
    ptr[r+1] = ind.size();
  }
  return CSRMatrix<scalar_t,integer_t>(N, ptr.data(), ind.data(), val.data());
}

// The dense I - (s/N) p p^H with p_i = cx^i (|cx| = 1): eigenvalues 1
// and 1 - s, and its leading principal blocks of order k positive
// definite for k < N/s. With 1 < s < N/(N-1) only the last pivot of
// its Cholesky factorization is not positive. The lower triangle is
// the exact conjugate of the upper one.
template<typename scalar_t,typename integer_t> CSRMatrix<scalar_t,integer_t>
rank_one_update(integer_t N, scalar_t cx, double s) {
  vector<scalar_t> p(N, scalar_t(1.));
  for (integer_t i=1; i<N; i++) p[i] = p[i-1] * cx;
  vector<integer_t> ptr(N+1), ind(N * N);
  vector<scalar_t> val(N * N);
  for (integer_t i=0; i<N; i++) {
    ptr[i+1] = (i + 1) * N;
    for (integer_t j=0; j<N; j++) ind[i*N+j] = j;
    val[i*N+i] = scalar_t(1. - s / N);
    for (integer_t j=i+1; j<N; j++) {
      val[i*N+j] = -scalar_t(s / N) * p[i] * blas::my_conj(p[j]);
      val[j*N+i] = blas::my_conj(val[i*N+j]);
    }
  }
  return CSRMatrix<scalar_t,integer_t>(N, ptr.data(), ind.data(), val.data());
}

// Solve A x = b by LU or with the Cholesky fronts (chol); x, b: the
// local rows of the distributed solver, or all rows. Returns the code of
// factor(); the counts of the fronts (n, nLU) and of the factors'
// nonzeros (nnz).
template<typename scalar_t,typename Solver> ReturnCode
solve(Solver& s, bool chol, bool replace_tiny, const scalar_t* b,
      scalar_t* x, size_t& n, size_t& nLU, long long& nnz) {
  s.options().set_verbose(false);
  s.options().set_matching(MatchingJob::NONE);
  s.options().set_Krylov_solver(KrylovSolver::DIRECT);
  if (replace_tiny) s.options().enable_replace_tiny_pivots();
  if (chol) {
    s.options().enable_symmetric();
    s.options().enable_positive_definite();
  }
  ReturnCode ef = ReturnCode::SUCCESS;
  if (s.reorder() != ReturnCode::SUCCESS ||
      ((ef = s.factor()) != ReturnCode::SUCCESS && !replace_tiny) ||
      s.solve(b, x) != ReturnCode::SUCCESS) {
    cout << "problem with the reordering, factorization or solve" << endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  s.Cholesky_fronts(n, nLU);
  nnz = s.factor_nonzeros();
  return ef;
}

// the fronts expected to be factored by LU instead of Cholesky
enum class FallBack { NONE, ONE, SOME, ALL };

// A Cholesky front stores ds^2 + ds du factor nonzeros and an LU front
// ds^2 + 2 ds du (ds, du: the sizes of its separator and of its update
// block; the ds of the n fronts add up to N). So with no front by LU,
// nnzLU - nnz is the sum of ds du (> 0) and 2 nnz - nnzLU the sum of
// ds^2 (>= N^2 / n); with every front by LU, nnz = nnzLU.
int check(const string& name, double rel, double tol, size_t n,
          size_t nLU, FallBack fb, long long nnz, long long nnzLU,
          long long N) {
  cout << "# " << name << ": fronts = " << n << ", factored by LU = "
       << nLU << ", relative difference to LU = " << rel
       << ", factor nonzeros = " << nnz << " (LU " << nnzLU << ")"
       << endl;
  bool fronts = (fb == FallBack::NONE) ? nLU == 0 :
    (fb == FallBack::ONE) ? nLU == 1 :
    (fb == FallBack::SOME) ? nLU >= 1 && nLU < n : nLU == n;
  bool nonzeros = (nLU == n) ? nnz == nnzLU :
    nnz < nnzLU &&
    (fb != FallBack::NONE || (2 * nnz - nnzLU) * (long long)n >= N * N);
  if (!(rel <= tol) || n == 0 || !fronts || !nonzeros) {
    cout << name << ": TEST FAILED" << endl;
    return 1;
  }
  return 0;
}

// With no front by LU, every pivot is positive: the inertia is the one
// of LU, (0, 0, N), and the largest pivot L_ii^2 is the largest |U_ii|
// of LU (no row interchanges on this matrix), so the pivot growth of
// the sequential solver is LU's. The inertia is collective.
template<typename scalar_t,typename integer_t> int
check_SPD(const string& name, SparseSolverBase<scalar_t,integer_t>& lu,
          SparseSolverBase<scalar_t,integer_t>& chol, integer_t N,
          bool pivot_growth, double eps) {
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  integer_t neg[2], zero[2], pos[2];
  bool ok = lu.inertia(neg[0], zero[0], pos[0]) == ReturnCode::SUCCESS &&
    chol.inertia(neg[1], zero[1], pos[1]) == ReturnCode::SUCCESS &&
    neg[0] == 0 && zero[0] == 0 && pos[0] == N &&
    neg[1] == 0 && zero[1] == 0 && pos[1] == N;
  scalar_t pg[2] = {0., 0.};
  if (pivot_growth)
    ok = ok && lu.pivot_growth(pg[0]) == ReturnCode::SUCCESS &&
      chol.pivot_growth(pg[1]) == ReturnCode::SUCCESS &&
      abs(pg[1] - pg[0]) <= 1e4 * eps * abs(pg[0]);
  if (!rank) {
    cout << "# " << name << ": inertia (" << neg[1] << ", " << zero[1]
         << ", " << pos[1] << "), LU (" << neg[0] << ", " << zero[0]
         << ", " << pos[0] << ")";
    if (pivot_growth)
      cout << ", pivot growth " << abs(pg[1]) << " (LU " << abs(pg[0])
           << ")";
    cout << endl;
    if (!ok) cout << name << ": TEST FAILED" << endl;
  }
  return ok ? 0 : 1;
}

// Solve with LU and with the Cholesky fronts, distributed and then
// sequential (on rank 0 only), and compare (check), with the inertia and
// the pivot growth if no front is expected to fall back (check_SPD).
// tol is relative to the machine epsilon of the scalar type. With
// replace_tiny, the tiny pivots are replaced and factor() may return
// another code than SUCCESS, the same for LU and Cholesky; b is zero in
// row zero_row (if >= 0).
template<typename scalar_t,typename integer_t> int
test_SPD(const string& name, const CSRMatrix<scalar_t,integer_t>& A,
         FallBack fb, double tol, bool replace_tiny=false,
         integer_t zero_row=-1) {
  using real_t = typename RealType<scalar_t>::value_type;
  const double eps = numeric_limits<real_t>::epsilon();
  int rank, fails = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (!rank) cout << "# " << name << endl;
  vector<scalar_t> b(A.size()), xLU(A.size()), xC(A.size());
  auto rgen = random::make_default_random_generator<real_t>();
  for (auto& bi : b) bi = rgen->get();
  if (zero_row >= 0) b[zero_row] = 0.;
  {
    CSRMatrixMPI<scalar_t,integer_t> Adist(&A, MPI_COMM_WORLD, false);
    auto lo = Adist.begin_row(), m = Adist.local_rows();
    vector<scalar_t> bl(b.begin()+lo, b.begin()+lo+m), xl(m), xlC(m);
    size_t n0, nLU0, n1, nLU1;
    long long nnz0, nnz1;
    StrumpackSparseSolverMPIDist<scalar_t,integer_t> lu(MPI_COMM_WORLD, false),
      chol(MPI_COMM_WORLD, false);
    lu.set_matrix(Adist);
    chol.set_matrix(Adist);
    auto e0 = solve(lu, false, replace_tiny, bl.data(), xl.data(),
                    n0, nLU0, nnz0);
    auto e1 = solve(chol, true, replace_tiny, bl.data(), xlC.data(),
                    n1, nLU1, nnz1);
    auto nrmLU = norm2(xl, MPIComm());
    blas::axpy(m, scalar_t(-1.), xl.data(), 1, xlC.data(), 1);
    auto nrmd = norm2(xlC, MPIComm());
    if (n0 || nLU0 || e0 != e1) fails++;
    if (!rank)
      fails += check("distributed", nrmd / nrmLU, tol * eps, n1, nLU1, fb,
                     nnz1, nnz0, A.size());
    if (fb == FallBack::NONE)
      fails += check_SPD("distributed", lu, chol, A.size(), false, eps);
  }
  if (!rank) {
    size_t n0, nLU0, n1, nLU1;
    long long nnz0, nnz1;
    StrumpackSparseSolver<scalar_t,integer_t> lu(false), chol(false);
    lu.set_matrix(A);
    chol.set_matrix(A);
    auto e0 = solve(lu, false, replace_tiny, b.data(), xLU.data(),
                    n0, nLU0, nnz0);
    auto e1 = solve(chol, true, replace_tiny, b.data(), xC.data(),
                    n1, nLU1, nnz1);
    if (n0 || nLU0 || e0 != e1) {
      cout << "sequential: LU counted Cholesky fronts, or factor() returned"
           << " another code: TEST FAILED" << endl;
      fails++;
    }
    auto nrmLU = blas::nrm2(A.size(), xLU.data(), 1);
    blas::axpy(A.size(), scalar_t(-1.), xLU.data(), 1, xC.data(), 1);
    fails += check("sequential", blas::nrm2(A.size(), xC.data(), 1) / nrmLU,
                   tol * eps, n1, nLU1, fb, nnz1, nnz0, A.size());
    if (fb == FallBack::NONE)
      fails += check_SPD("sequential", lu, chol, A.size(), true, eps);
  }
  MPI_Bcast(&fails, 1, MPI_INT, 0, MPI_COMM_WORLD);
  return fails;
}

template<typename scalar_t,typename integer_t> int
test_all(int n, scalar_t cx) {
  auto L = [&](double shift, integer_t row, bool decouple=false) {
    return Laplacian3d<scalar_t,integer_t>(n, cx, shift, row, decouple);
  };
  // the decoupled unknown of the singular matrix, and its zero
  // right-hand side, so that the other unknowns make the solution
  const integer_t N = 200, Nd = integer_t(n) * n * n / 2;
  // tolerances in units of the machine epsilon; the condition number of
  // the shifted Laplacians grows with the shift
  return test_SPD("positive definite", L(0., -1), FallBack::NONE, 1e4) +
    test_SPD("one negative eigenvalue", L(12., 0), FallBack::ONE, 1e5) +
    test_SPD("indefinite", L(1., -1), FallBack::SOME, 1e6) +
    test_SPD("negative definite", L(12., -1), FallBack::ALL, 1e6) +
    test_SPD("singular", L(6., Nd, true), FallBack::ONE, 1e5, true, Nd) +
    test_SPD("positive definite but for the last pivot",
             rank_one_update<scalar_t,integer_t>(N, cx, 1. + .5 / (N - 1)),
             FallBack::ONE, 0.);
}

int main(int argc, char* argv[]) {
  int thread_level, rank;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &thread_level);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int n = (argc > 1) ? stoi(argv[1]) : 16;
  if (!rank)
    cout << "# Cholesky fronts against LU on an " << n << "^3 grid"
         << endl;
  int ierr = test_all<double,int>(n, 1.) +
    test_all<complex<double>,int>(n, polar(1., .3)) +
    test_all<float,int>(n, 1.f) +
    test_all<complex<float>,int>(n, polar(1.f, .3f)) +
    test_all<double,long long int>(n, 1.);
  if (!rank)
    cout << (ierr ? "TEST FAILED" : "TEST PASSED") << endl;
  scalapack::Cblacs_exit(1);
  MPI_Finalize();
  return ierr;
}
