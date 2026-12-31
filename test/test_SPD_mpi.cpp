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
// Cholesky(), the Cholesky factorization of the dense fronts, against
// factor(), LU, with the distributed (SparseSolverMPIDist) and the
// sequential solver, for float, double, complex<float> and
// complex<double>, and 32 and 64 bit integers, on the CPU. The matrix
// is the 7-point Laplacian of a 16^3 grid, made Hermitian for a complex
// scalar type by a coupling of modulus 1 in the x direction (which
// keeps the spectrum of the real Laplacian). The checks, against LU on
// the same matrix:
//  - positive definite: no front falls back to LU, the solutions agree,
//    the factors have fewer nonzeros, the inertia is (0, 0, N) and the
//    pivot growth of the sequential solver is LU's;
//  - one diagonal entry shifted down (one negative eigenvalue): exactly
//    one front, the one of that unknown, is factored by LU;
//  - the whole diagonal shifted down by 1 (indefinite): some fronts fall
//    back, not all; by 12 (negative definite): all of them, the
//    distributed fronts at the top of the tree among them, each
//    restored exactly, so the solution is LU's to the bit;
//  - shifted down between the smallest eigenvalue of the Laplacian and
//    that on half the cube, with the geometric nested dissection: only
//    the root is not positive definite, and is factored by LU from the
//    update blocks of its children, distributed fronts on 4 or more
//    processes, factored by Cholesky;
//  - singular, one unknown decoupled with a zero diagonal entry, with
//    replace_tiny_pivots: one front falls back, Cholesky() returns what
//    factor() returns, and the solutions agree;
//  - a dense matrix positive definite but for its last pivot: one front
//    by LU, restored exactly, so the solution is LU's to the bit;
//  - for a complex scalar type, the diagonal shifted by an imaginary
//    number (not Hermitian): every front by LU.
// In each case the counts of SparseSolverBase::Cholesky_fronts() are
// checked, the solutions, with one and with two right-hand sides, agree
// to a tolerance scaled by the machine epsilon of the scalar type, and
// their componentwise backward error is small, or at most 10 times that
// of LU (on the indefinite matrices). On a 12^3 grid, also:
//  - the matrix values updated from positive definite to indefinite and
//    back, refactored, with selective inversion of the distributed
//    fronts;
//  - the Schur complement onto a plane of the grid (set_schur_variables);
//  - sequences of factor(), Cholesky(), reorder(), set_matrix() and
//    update_matrix_values() with one solver object and the default
//    options, see test_calls.
#include <iostream>
#include <vector>
#include <complex>
#include <limits>
#include <cmath>
#include <algorithm>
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
Laplacian3d(int n, scalar_t cx, scalar_t shift, integer_t shift_row,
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
    add(r, scalar_t(6.) - (shifted ? shift : scalar_t(0.)));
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

// The options of the LU and of the Cholesky solvers. Cholesky() uses no
// matching, this gives LU the same ordering.
template<typename Solver> void
set_options(Solver& s, bool replace_tiny=false) {
  s.options().set_verbose(false);
  s.options().disable_gpu();
  s.options().set_matching(MatchingJob::NONE);
  s.options().set_Krylov_solver(KrylovSolver::DIRECT);
  if (replace_tiny) s.options().enable_replace_tiny_pivots();
}

template<typename Solver> ReturnCode factor(Solver& s, bool chol) {
  return chol ? s.Cholesky() : s.factor();
}

// Solve A x = b by LU or by Cholesky (chol), with the geometric nested
// dissection of an ngeo^3 grid if ngeo > 0, from a call to reorder();
// b and x: three columns of m rows (the local rows of the distributed
// solver, or all rows), the first one solved alone and the other two
// together. Returns the code of the factorization; the counts of the
// fronts (n, nLU) and of the factors' nonzeros (nnz).
template<typename scalar_t,typename Solver> ReturnCode
solve(Solver& s, bool chol, bool replace_tiny, int ngeo, int m,
      const scalar_t* b, scalar_t* x, size_t& n, size_t& nLU,
      long long& nnz) {
  set_options(s, replace_tiny);
  if (ngeo) s.options().set_reordering_method(ReorderingStrategy::GEOMETRIC);
  ReturnCode ef = ReturnCode::SUCCESS;
  if ((ngeo && s.reorder(ngeo, ngeo, ngeo) != ReturnCode::SUCCESS) ||
      ((ef = factor(s, chol)) != ReturnCode::SUCCESS && !replace_tiny) ||
      s.solve(b, x) != ReturnCode::SUCCESS ||
      s.solve(2, b+m, m, x+m, m) != ReturnCode::SUCCESS) {
    cout << "problem with the reordering, factorization or solve" << endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  s.Cholesky_fronts(n, nLU);
  nnz = s.factor_nonzeros();
  return ef;
}

// the largest componentwise backward error of the three columns of x
template<typename scalar_t,typename Matrix> double
backward_error(const Matrix& A, int m, const scalar_t* b,
               const scalar_t* x) {
  double be = 0.;
  for (int j=0; j<3; j++)
    be = max(be, double(A.max_scaled_residual(x+j*m, b+j*m)));
  return be;
}

// the fronts expected to be factored by LU instead of Cholesky
enum class FallBack { NONE, ONE, SOME, ALL };

// A Cholesky front stores ds^2 + ds du factor nonzeros and an LU front
// ds^2 + 2 ds du (ds, du: the sizes of its separator and of its update
// block; the ds of the n fronts add up to N). So with no front by LU,
// nnzLU - nnz is the sum of ds du (> 0) and 2 nnz - nnzLU the sum of
// ds^2 (>= N^2 / n); with every front by LU, nnz = nnzLU.
int check(const string& name, double rel, double tol, double be,
          double beLU, double tol_be, size_t n, size_t nLU, FallBack fb,
          long long nnz, long long nnzLU, long long N) {
  cout << "# " << name << ": fronts = " << n << ", factored by LU = "
       << nLU << ", relative difference to LU = " << rel
       << ", backward error = " << be << " (LU " << beLU << ")"
       << ", factor nonzeros = " << nnz << " (LU " << nnzLU << ")"
       << endl;
  bool fronts = (fb == FallBack::NONE) ? nLU == 0 :
    (fb == FallBack::ONE) ? nLU == 1 :
    (fb == FallBack::SOME) ? nLU >= 1 && nLU < n : nLU == n;
  bool nonzeros = (nLU == n) ? nnz == nnzLU :
    nnz < nnzLU &&
    (fb != FallBack::NONE || (2 * nnz - nnzLU) * (long long)n >= N * N);
  if (!(rel <= tol) || !(be <= max(tol_be, 10 * beLU)) || n == 0 ||
      !fronts || !nonzeros) {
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

// Solve by LU and by Cholesky, distributed and then sequential (on
// rank 0 only), and compare (check), with the inertia and the pivot
// growth if no front is expected to fall back (check_SPD). tol is
// relative to the machine epsilon of the scalar type, and so is the
// bound on the backward errors. With replace_tiny, the tiny pivots are
// replaced and factor() and Cholesky() may return another code than
// SUCCESS, the same for both; b is zero in row zero_row (if >= 0). With
// ngeo > 0, the geometric nested dissection of an ngeo^3 grid.
template<typename scalar_t,typename integer_t> int
test_SPD(const string& name, const CSRMatrix<scalar_t,integer_t>& A,
         FallBack fb, double tol, bool replace_tiny=false,
         integer_t zero_row=-1, int ngeo=0) {
  using real_t = typename RealType<scalar_t>::value_type;
  const double eps = numeric_limits<real_t>::epsilon(), tol_be = 1e2;
  int rank, fails = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (!rank) cout << "# " << name << endl;
  const integer_t N = A.size();
  // three right-hand sides, see solve
  vector<scalar_t> b(3*N), xLU(3*N), xC(3*N);
  auto rgen = random::make_default_random_generator<real_t>();
  for (auto& bi : b) bi = rgen->get();
  if (zero_row >= 0)
    for (int j=0; j<3; j++) b[zero_row+j*N] = 0.;
  {
    CSRMatrixMPI<scalar_t,integer_t> Adist(&A, MPI_COMM_WORLD, false);
    const integer_t lo = Adist.begin_row(), m = Adist.local_rows();
    vector<scalar_t> bl(3*m), xl(3*m), xlC(3*m);
    for (int j=0; j<3; j++)
      copy(b.begin()+j*N+lo, b.begin()+j*N+lo+m, bl.begin()+j*m);
    size_t n0, nLU0, n1, nLU1;
    long long nnz0, nnz1;
    StrumpackSparseSolverMPIDist<scalar_t,integer_t> lu(MPI_COMM_WORLD, false),
      chol(MPI_COMM_WORLD, false);
    lu.set_matrix(Adist);
    chol.set_matrix(Adist);
    auto e0 = solve(lu, false, replace_tiny, ngeo, m, bl.data(), xl.data(),
                    n0, nLU0, nnz0);
    auto e1 = solve(chol, true, replace_tiny, ngeo, m, bl.data(),
                    xlC.data(), n1, nLU1, nnz1);
    auto be = backward_error(Adist, m, bl.data(), xlC.data()),
      beLU = backward_error(Adist, m, bl.data(), xl.data());
    auto nrmLU = norm2(xl, MPIComm());
    blas::axpy(3*m, scalar_t(-1.), xl.data(), 1, xlC.data(), 1);
    auto nrmd = norm2(xlC, MPIComm());
    if (n0 || nLU0 || e0 != e1) fails++;
    if (!rank)
      fails += check("distributed", nrmd / nrmLU, tol * eps, be, beLU,
                     tol_be * eps, n1, nLU1, fb, nnz1, nnz0, N);
    if (fb == FallBack::NONE)
      fails += check_SPD("distributed", lu, chol, N, false, eps);
  }
  if (!rank) {
    size_t n0, nLU0, n1, nLU1;
    long long nnz0, nnz1;
    StrumpackSparseSolver<scalar_t,integer_t> lu(false), chol(false);
    lu.set_matrix(A);
    chol.set_matrix(A);
    auto e0 = solve(lu, false, replace_tiny, ngeo, N, b.data(), xLU.data(),
                    n0, nLU0, nnz0);
    auto e1 = solve(chol, true, replace_tiny, ngeo, N, b.data(), xC.data(),
                    n1, nLU1, nnz1);
    if (n0 || nLU0 || e0 != e1) {
      cout << "sequential: LU counted Cholesky fronts, or Cholesky()"
           << " returned another code: TEST FAILED" << endl;
      fails++;
    }
    auto be = backward_error(A, N, b.data(), xC.data()),
      beLU = backward_error(A, N, b.data(), xLU.data());
    auto nrmLU = blas::nrm2(3*N, xLU.data(), 1);
    blas::axpy(3*N, scalar_t(-1.), xLU.data(), 1, xC.data(), 1);
    fails += check("sequential", blas::nrm2(3*N, xC.data(), 1) / nrmLU,
                   tol * eps, be, beLU, tol_be * eps, n1, nLU1, fb, nnz1,
                   nnz0, N);
    if (fb == FallBack::NONE)
      fails += check_SPD("sequential", lu, chol, N, true, eps);
  }
  MPI_Bcast(&fails, 1, MPI_INT, 0, MPI_COMM_WORLD);
  return fails;
}

// The values of A0 updated to those of A1 and back (the same sparsity
// pattern), refactored by solve(), by LU after factor() and by Cholesky
// after Cholesky(), distributed with selective inversion, and
// sequential. fb0, fb1: the fronts expected to fall back with A0, A1.
template<typename scalar_t,typename integer_t> int
test_refactor(const CSRMatrix<scalar_t,integer_t>& A0,
              const CSRMatrix<scalar_t,integer_t>& A1, FallBack fb0,
              FallBack fb1, double tol0, double tol1) {
  using real_t = typename RealType<scalar_t>::value_type;
  const double eps = numeric_limits<real_t>::epsilon();
  int rank, fails = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (!rank) cout << "# refactorization, positive definite -> indefinite"
                  << " -> positive definite" << endl;
  const integer_t N = A0.size();
  vector<scalar_t> b(N);
  auto rgen = random::make_default_random_generator<real_t>();
  for (auto& bi : b) bi = rgen->get();
  const vector<FallBack> fb = {fb0, fb1, fb0};
  const vector<double> tol = {tol0, tol1, tol0};
  // compare with LU, and check the counts of the fronts
  auto compare = [&](const string& name, double rel, int i, size_t n,
                     size_t nLU) {
    bool fronts = (fb[i] == FallBack::NONE) ? nLU == 0 :
      (fb[i] == FallBack::SOME) ? nLU >= 1 && nLU < n : nLU == n;
    cout << "# " << name << " " << i << ": fronts = " << n
         << ", factored by LU = " << nLU << ", relative difference to LU = "
         << rel << endl;
    if (!(rel <= tol[i] * eps) || n == 0 || !fronts) {
      cout << name << ": TEST FAILED" << endl;
      return 1;
    }
    return 0;
  };
  {
    CSRMatrixMPI<scalar_t,integer_t> D0(&A0, MPI_COMM_WORLD, false),
      D1(&A1, MPI_COMM_WORLD, false);
    const integer_t lo = D0.begin_row(), m = D0.local_rows();
    vector<scalar_t> bl(b.begin()+lo, b.begin()+lo+m), xl(m), xlC(m);
    StrumpackSparseSolverMPIDist<scalar_t,integer_t> lu(MPI_COMM_WORLD, false),
      chol(MPI_COMM_WORLD, false);
    set_options(lu);
    set_options(chol);
    lu.options().enable_selective_inversion();
    chol.options().enable_selective_inversion();
    lu.set_matrix(D0);
    chol.set_matrix(D0);
    factor(lu, false);
    factor(chol, true);
    for (int i=0; i<3; i++) {
      if (i) {
        lu.update_matrix_values(i == 1 ? D1 : D0);
        chol.update_matrix_values(i == 1 ? D1 : D0);
      }
      if (lu.solve(bl.data(), xl.data()) != ReturnCode::SUCCESS ||
          chol.solve(bl.data(), xlC.data()) != ReturnCode::SUCCESS) {
        cout << "problem with the factorization or solve" << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
      }
      size_t n, nLU;
      chol.Cholesky_fronts(n, nLU);
      auto nrmLU = norm2(xl, MPIComm());
      blas::axpy(m, scalar_t(-1.), xl.data(), 1, xlC.data(), 1);
      auto nrmd = norm2(xlC, MPIComm());
      if (!rank) fails += compare("distributed", nrmd / nrmLU, i, n, nLU);
    }
  }
  if (!rank) {
    vector<scalar_t> xLU(N), xC(N);
    StrumpackSparseSolver<scalar_t,integer_t> lu(false), chol(false);
    set_options(lu);
    set_options(chol);
    lu.set_matrix(A0);
    chol.set_matrix(A0);
    factor(lu, false);
    factor(chol, true);
    for (int i=0; i<3; i++) {
      if (i) {
        lu.update_matrix_values(i == 1 ? A1 : A0);
        chol.update_matrix_values(i == 1 ? A1 : A0);
      }
      if (lu.solve(b.data(), xLU.data()) != ReturnCode::SUCCESS ||
          chol.solve(b.data(), xC.data()) != ReturnCode::SUCCESS) {
        cout << "problem with the factorization or solve" << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
      }
      size_t n, nLU;
      chol.Cholesky_fronts(n, nLU);
      auto nrmLU = blas::nrm2(N, xLU.data(), 1);
      blas::axpy(N, scalar_t(-1.), xLU.data(), 1, xC.data(), 1);
      fails += compare("sequential", blas::nrm2(N, xC.data(), 1) / nrmLU,
                       i, n, nLU);
    }
  }
  MPI_Bcast(&fails, 1, MPI_INT, 0, MPI_COMM_WORLD);
  return fails;
}

// The Schur complement onto the variables vars, by LU and by Cholesky,
// distributed and sequential. It is assembled from the update blocks of
// the fronts, which must be Hermitian in full. Schur variables do not
// allow matching, Cholesky() does not use it whatever the option.
template<typename scalar_t,typename integer_t> int
test_Schur(const CSRMatrix<scalar_t,integer_t>& A,
           const vector<integer_t>& vars, double tol) {
  using real_t = typename RealType<scalar_t>::value_type;
  const double eps = numeric_limits<real_t>::epsilon();
  const auto job = MatchingJob::MAX_DIAGONAL_PRODUCT_SCALING;
  int rank, fails = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (!rank) cout << "# Schur complement onto " << vars.size()
                  << " variables" << endl;
  // the relative difference, and whether S is Hermitian
  auto compare = [&](const string& name, const DenseMatrix<scalar_t>& SLU,
                     const DenseMatrix<scalar_t>& S) {
    double d = 0., nrm = 0., h = 0.;
    for (size_t j=0; j<S.cols(); j++)
      for (size_t i=0; i<S.rows(); i++) {
        d = max(d, double(abs(S(i, j) - SLU(i, j))));
        nrm = max(nrm, double(abs(SLU(i, j))));
        h = max(h, double(abs(S(i, j) - blas::my_conj(S(j, i)))));
      }
    cout << "# " << name << ": relative difference to LU = " << d / nrm
         << ", |S - S^H| / |S| = " << h / nrm << endl;
    if (S.rows() != vars.size() || !(d <= tol * eps * nrm) ||
        !(h <= tol * eps * nrm)) {
      cout << name << ": TEST FAILED" << endl;
      return 1;
    }
    return 0;
  };
  {
    CSRMatrixMPI<scalar_t,integer_t> Adist(&A, MPI_COMM_WORLD, false);
    StrumpackSparseSolverMPIDist<scalar_t,integer_t> lu(MPI_COMM_WORLD, false),
      chol(MPI_COMM_WORLD, false);
    DenseMatrix<scalar_t> SLU, S;
    for (auto s : {&lu, &chol}) {
      set_options(*s);
      if (s == &chol) s->options().set_matching(job);
      s->set_matrix(Adist);
      s->set_schur_variables(vars.size(), vars.data());
      factor(*s, s == &chol);
    }
    if (lu.get_schur_complement(SLU) != ReturnCode::SUCCESS ||
        chol.get_schur_complement(S) != ReturnCode::SUCCESS) {
      cout << "problem with the Schur complement" << endl;
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (!rank) fails += compare("distributed", SLU, S);
  }
  if (!rank) {
    StrumpackSparseSolver<scalar_t,integer_t> lu(false), chol(false);
    DenseMatrix<scalar_t> SLU, S;
    for (auto s : {&lu, &chol}) {
      set_options(*s);
      if (s == &chol) s->options().set_matching(job);
      s->set_matrix(A);
      s->set_schur_variables(vars.size(), vars.data());
      factor(*s, s == &chol);
    }
    if (lu.get_schur_complement(SLU) != ReturnCode::SUCCESS ||
        chol.get_schur_complement(S) != ReturnCode::SUCCESS) {
      cout << "problem with the Schur complement" << endl;
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    fails += compare("sequential", SLU, S);
  }
  MPI_Bcast(&fails, 1, MPI_INT, 0, MPI_COMM_WORLD);
  return fails;
}

// Sequences of calls with the solver object s and the default options,
// so that LU uses matching and equilibration. A and B are positive
// definite, B = D A D badly scaled, and C is not symmetric; all have
// the same sparsity pattern. Nothing of the previous factorizations may
// be left in the solutions. After each step: whether the matrix was
// factored by Cholesky, the componentwise backward error, and after
// Cholesky the inertia, which is not available after a matching.
template<typename Solver,typename Matrix> int
test_calls(const string& name, Solver& s, const Matrix& A, const Matrix& B,
           const Matrix& C, int m, bool root) {
  vector<double> b(m), x(m);
  auto rgen = random::make_default_random_generator<double>();
  for (auto& bi : b) bi = rgen->get();
  int fails = 0;
  auto solve = [&](const string& calls, const Matrix& M, bool chol) {
    auto err = s.solve(b.data(), x.data());
    double be = M.max_scaled_residual(x.data(), b.data());
    size_t n, nLU;
    s.Cholesky_fronts(n, nLU);
    bool ok = err == ReturnCode::SUCCESS && be <= 1e-11 &&
      (chol ? n > 0 && nLU == 0 : n == 0);
    if (chol) {
      int neg, zero, pos;
      ok = s.inertia(neg, zero, pos) == ReturnCode::SUCCESS && ok &&
        neg == 0 && zero == 0 && pos == M.size();
    }
    if (root) {
      cout << "# " << name << ": " << calls << " solve(): "
           << (n ? "Cholesky" : "LU") << ", backward error = " << be << endl;
      if (!ok) cout << name << ": TEST FAILED" << endl;
    }
    if (!ok) fails++;
  };
  s.options().disable_gpu();
  s.options().set_Krylov_solver(KrylovSolver::DIRECT);
  const auto job = s.options().matching();
  s.set_matrix(B);
  solve("set_matrix(B)", B, false);
  s.set_matrix(A);
  s.Cholesky();
  solve("set_matrix(A) Cholesky()", A, true);
  s.factor(); // it is already factored
  solve("factor()", A, true);
  s.update_matrix_values(B);
  solve("update_matrix_values(B)", B, true);
  s.update_matrix_values(C);
  s.factor();
  solve("update_matrix_values(C) factor()", C, false);
  s.update_matrix_values(A);
  solve("update_matrix_values(A)", A, false);
  s.update_matrix_values(A);
  s.Cholesky();
  solve("update_matrix_values(A) Cholesky()", A, true);
  s.set_matrix(B);
  s.Cholesky();
  solve("set_matrix(B) Cholesky()", B, true);
  size_t ns, nz;
  s.set_matrix(C);
  s.subnormals(ns, nz); // calls factor()
  solve("set_matrix(C) subnormals()", C, false);
  // the matching of reorder() makes the matrix unsymmetric
  s.set_matrix(A);
  s.reorder();
  s.Cholesky();
  solve("set_matrix(A) reorder() Cholesky()", A, false);
  // Cholesky() left the options as they were, and the solves do not
  // depend on a change after reorder()
  if (job == MatchingJob::NONE || s.options().matching() != job) {
    if (root) cout << name << ": options changed, TEST FAILED" << endl;
    fails++;
  }
  s.options().set_matching(MatchingJob::NONE);
  solve("set_matching(NONE)", A, false);
  s.set_matrix(A);
  s.reorder();
  s.Cholesky();
  solve("set_matrix(A) reorder() Cholesky()", A, true);
  // the equilibration of reorder() makes the matrix unsymmetric
  s.set_matrix(B);
  s.reorder();
  s.Cholesky();
  solve("set_matrix(B) reorder() Cholesky()", B, false);
  s.set_matrix(A);
  s.Cholesky();
  solve("set_matrix(A) Cholesky()", A, true);
  return fails;
}

// the smallest eigenvalue of the Laplacian (diagonal 6) of an nx x ny x
// nz grid
double lambda_min(int nx, int ny, int nz) {
  const double pi = 3.14159265358979323846;
  return 6. - 2. * (cos(pi / (nx + 1)) + cos(pi / (ny + 1)) +
                    cos(pi / (nz + 1)));
}

// The cases on an n^3 grid; with more, also the refactorization and
// the Schur complement on an n2^3 grid (they do not depend on the
// precision).
template<typename scalar_t,typename integer_t> int
test_all(int n, int n2, scalar_t cx, bool more) {
  auto L = [&](int n, scalar_t shift, integer_t row, bool decouple=false) {
    return Laplacian3d<scalar_t,integer_t>(n, cx, shift, row, decouple);
  };
  // the decoupled unknown of the singular matrix, and its zero
  // right-hand side, so that the other unknowns make the solution
  const integer_t N = 200, Nd = integer_t(n) * n * n / 2;
  // between the smallest eigenvalue of the cube and that of the halves
  // of it on each side of the root separator (at most n/2 x n x n)
  const double sroot = (lambda_min(n, n, n) + lambda_min(n/2, n, n)) / 2;
  // tolerances in units of the machine epsilon; the condition number of
  // the shifted Laplacians grows with the shift
  int fails =
    test_SPD("positive definite", L(n, 0., -1), FallBack::NONE, 1e4) +
    test_SPD("one negative eigenvalue", L(n, 12., 0), FallBack::ONE, 1e5) +
    test_SPD("indefinite", L(n, 1., -1), FallBack::SOME, 1e6) +
    test_SPD("negative definite", L(n, 12., -1), FallBack::ALL, 0.) +
    test_SPD("indefinite at the root", L(n, sroot, -1), FallBack::ONE,
             1e5, false, integer_t(-1), n) +
    test_SPD("singular", L(n, 6., Nd, true), FallBack::ONE, 1e5, true, Nd) +
    test_SPD("positive definite but for the last pivot",
             rank_one_update<scalar_t,integer_t>(N, cx, 1. + .5 / (N - 1)),
             FallBack::ONE, 0.);
  // a diagonal that is not real: not Hermitian (complex symmetric with
  // a Hermitian Laplacian), every front by LU
  if (is_complex<scalar_t>())
    fails += test_SPD("diagonal not real", L(n, sqrt(scalar_t(-.25)), -1),
                      FallBack::ALL, 1e4);
  if (more) {
    // the Schur variables: a plane of the grid
    vector<integer_t> plane(n2 * n2);
    for (int i=0; i<n2*n2; i++) plane[i] = integer_t(n2/2) * n2 * n2 + i;
    fails += test_refactor(L(n2, 0., -1), L(n2, 1., -1), FallBack::NONE,
                           FallBack::SOME, 1e4, 1e6) +
      test_Schur(L(n2, 0., -1), plane, 1e4);
  }
  return fails;
}

// test_calls with the distributed solver, and with the sequential one
// on rank 0
int test_calls(int n) {
  int rank, fails = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  auto A = Laplacian3d<double,int>(n, 1., 0., -1), B = A, C = A;
  for (int i=0; i<A.size(); i++)
    for (int k=A.ptr(i); k<A.ptr(i+1); k++) {
      const int j = A.ind(k);
      B.val(k) *= pow(10., i % 5) * pow(10., j % 5);
      if (j == i+1) C.val(k) = -.2;
    }
  if (!rank) cout << "# sequences of calls" << endl;
  {
    CSRMatrixMPI<double,int> Ad(&A, MPI_COMM_WORLD, false),
      Bd(&B, MPI_COMM_WORLD, false), Cd(&C, MPI_COMM_WORLD, false);
    StrumpackSparseSolverMPIDist<double,int> s(MPI_COMM_WORLD, false);
    fails += test_calls("distributed", s, Ad, Bd, Cd, Ad.local_rows(), !rank);
  }
  if (!rank) {
    StrumpackSparseSolver<double,int> s(false);
    fails += test_calls("sequential", s, A, B, C, A.size(), true);
  }
  MPI_Bcast(&fails, 1, MPI_INT, 0, MPI_COMM_WORLD);
  return fails;
}

int main(int argc, char* argv[]) {
  int thread_level, rank;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &thread_level);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  // the shifts and tolerances of the cases are chosen for these grids
  const int n = 16, n2 = 12;
  if (!rank)
    cout << "# Cholesky against LU on a " << n << "^3 grid" << endl;
  int ierr = test_all<double,int>(n, n2, 1., true) +
    test_all<complex<double>,int>(n, n2, polar(1., .3), true) +
    test_all<float,int>(n, n2, 1.f, false) +
    test_all<complex<float>,int>(n, n2, polar(1.f, .3f), false) +
    test_all<double,long long int>(n, n2, 1., false) +
    test_calls(n2);
  if (!rank)
    cout << (ierr ? "TEST FAILED" : "TEST PASSED") << endl;
  scalapack::Cblacs_exit(1);
  MPI_Finalize();
  return ierr;
}
