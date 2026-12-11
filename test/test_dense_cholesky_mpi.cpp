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
// The dense kernels of the Cholesky factorization of the fronts,
// against one BLAS or LAPACK call on the same data:
//  - sequential, on the root process, with the OpenMP task recursion
//    forced on: trsv_omp_task and trsm_omp_task with a transposed
//    triangle, herk_omp_task, potrf_omp_task (also failing at a late
//    pivot: the same info), and DenseMatrix::fill_hermitian;
//  - distributed, on all processes: DistributedMatrix::fill_hermitian
//    and DistributedMatrix::Cholesky, in one call and in panels (as
//    with more than one thread), also failing at a late pivot.
// The Cholesky factorizations must leave the strict upper triangle
// untouched, to the bit, also when they fail: the fronts restore a
// pivot block that is not positive definite from it.
#include <iostream>
#include <vector>
#include <complex>
#include <random>
#include <limits>
using namespace std;

#include "dense/BLASLAPACKOpenMPTask.hpp"
#include "dense/DistributedMatrix.hpp"
#include "StrumpackParameters.hpp"
using namespace strumpack;

int rank_ = 0;

template<typename scalar_t> scalar_t rnd(mt19937& g) {
  uniform_real_distribution<double> d(-1., 1.);
  return scalar_t(d(g));
}
template<> complex<float> rnd(mt19937& g) {
  uniform_real_distribution<float> d(-1., 1.);
  return complex<float>(d(g), d(g));
}
template<> complex<double> rnd(mt19937& g) {
  uniform_real_distribution<double> d(-1., 1.);
  return complex<double>(d(g), d(g));
}

// a complex number of modulus 1 for a complex scalar type
template<typename scalar_t> scalar_t unit() { return scalar_t(1.); }
template<> complex<float> unit() { return polar(1.f, .3f); }
template<> complex<double> unit() { return polar(1., .3); }

template<typename scalar_t> DenseMatrix<scalar_t>
random_matrix(int m, int n, mt19937& g) {
  DenseMatrix<scalar_t> A(m, n);
  for (int j=0; j<n; j++)
    for (int i=0; i<m; i++) A(i, j) = rnd<scalar_t>(g);
  return A;
}

// Hermitian positive definite: B B^H / n + I
template<typename scalar_t> DenseMatrix<scalar_t>
hpd_matrix(int n, mt19937& g) {
  using real_t = typename RealType<scalar_t>::value_type;
  auto B = random_matrix<scalar_t>(n, n, g);
  DenseMatrix<scalar_t> A(n, n);
  gemm(Trans::N, Trans::C, scalar_t(1./n), B, B, scalar_t(0.), A);
  for (int i=0; i<n; i++) A(i, i) = real_t(std::real(A(i, i))) + real_t(1.);
  A.fill_hermitian(UpLo::L);
  return A;
}

// I - (s/n) p p^H, p_i = c^i with |c| = 1: its leading block of order k
// is positive definite for k < n/s, so with s = n / (k0 - 1/2) the
// Cholesky factorization fails at pivot k0
template<typename scalar_t> DenseMatrix<scalar_t>
fails_at(int n, int k0) {
  const double s = n / (k0 - .5);
  vector<scalar_t> p(n, scalar_t(1.));
  for (int i=1; i<n; i++) p[i] = p[i-1] * unit<scalar_t>();
  DenseMatrix<scalar_t> A(n, n);
  for (int j=0; j<n; j++)
    for (int i=0; i<n; i++)
      A(i, j) = scalar_t(i == j) - scalar_t(s / n) * p[i] *
        blas::my_conj(p[j]);
  for (int i=0; i<n; i++) A(i, i) = std::real(A(i, i));
  return A;
}

template<typename scalar_t> double
rel_diff(const DenseMatrix<scalar_t>& A, const DenseMatrix<scalar_t>& B) {
  double d = 0., nrm = 0.;
  for (size_t j=0; j<A.cols(); j++)
    for (size_t i=0; i<A.rows(); i++) {
      d = max(d, double(abs(A(i, j) - B(i, j))));
      nrm = max(nrm, double(abs(B(i, j))));
    }
  return nrm == 0. ? d : d / nrm;
}

// strict upper triangle of A and B equal, to the bit
template<typename scalar_t> bool
same_upper(const DenseMatrix<scalar_t>& A, const DenseMatrix<scalar_t>& B) {
  for (size_t j=0; j<A.cols(); j++)
    for (size_t i=0; i<j; i++)
      if (A(i, j) != B(i, j)) return false;
  return true;
}

int report(const string& name, bool ok, double err=0.) {
  if (!ok)
    cout << name << ": TEST FAILED (relative difference " << err << ")"
         << endl;
  return ok ? 0 : 1;
}

template<typename scalar_t> int test_sequential(const string& type) {
  using real_t = typename RealType<scalar_t>::value_type;
  const double tol = 1e3 * numeric_limits<real_t>::epsilon();
  mt19937 g(1);
  int fails = 0;
  double worst = 0.;
  auto check = [&](const string& name, double err) {
    worst = max(worst, err);
    fails += report(type + " " + name, err <= tol, err);
  };
  // the task versions, run as tasks
  auto tasks = [](auto f) {
#pragma omp parallel
#pragma omp single
    f();
  };
  for (char ul : {'L', 'U'})
    for (char ta : {'T', 'C'})
      for (char d : {'N', 'U'}) {
        const int n = 333;
        auto A = random_matrix<scalar_t>(n, n, g);
        for (int i=0; i<n; i++) A(i, i) += scalar_t(2. * sqrt(n));
        auto x = random_matrix<scalar_t>(n, 1, g), xr = x;
        blas::trsv(ul, ta, d, n, A.data(), A.ld(), xr.data(), 1);
        tasks([&]() {
          trsv_omp_task(ul, ta, d, n, A.data(), A.ld(), x.data(), 1, 0); });
        check(string("trsv ") + ul + ta + d, rel_diff(x, xr));
      }
  for (char s : {'L', 'R'})
    for (char ta : {'T', 'C'})
      for (auto mn : {pair<int,int>{300, 41}, {41, 300}, {257, 263}}) {
        const int m = mn.first, n = mn.second, k = (s == 'L') ? m : n;
        auto A = random_matrix<scalar_t>(k, k, g);
        for (int i=0; i<k; i++) A(i, i) += scalar_t(2. * sqrt(k));
        auto B = random_matrix<scalar_t>(m, n, g), Br = B;
        const scalar_t alpha(.7);
        blas::trsm(s, 'L', ta, 'N', m, n, alpha, A.data(), A.ld(),
                   Br.data(), Br.ld());
        tasks([&]() {
          trsm_omp_task(s, 'L', ta, 'N', m, n, alpha, A.data(), A.ld(),
                        B.data(), B.ld(), 0); });
        check(string("trsm ") + s + 'L' + ta + 'N', rel_diff(B, Br));
      }
  {
    const int n = 311, k = 217;
    auto A = random_matrix<scalar_t>(n, k, g);
    auto C = random_matrix<scalar_t>(n, n, g), Cr = C, C0 = C;
    blas::herk('L', 'N', n, k, real_t(-.5), A.data(), A.ld(), real_t(.8),
               Cr.data(), Cr.ld());
    tasks([&]() {
      herk_omp_task('L', 'N', n, k, real_t(-.5), A.data(), A.ld(),
                    real_t(.8), C.data(), C.ld(), 0); });
    // compare the lower triangles, the upper one is not touched
    for (int j=0; j<n; j++)
      for (int i=0; i<j; i++) Cr(i, j) = C(i, j);
    check("herk_omp_task", rel_diff(C, Cr));
    fails += report(type + " herk_omp_task upper triangle",
                    same_upper(C, C0));
  }
  for (int n : {200, 459}) {
    auto A = hpd_matrix<scalar_t>(n, g), A0 = A, Ar = A;
    const int info_r = blas::potrf('L', n, Ar.data(), Ar.ld());
    int info = 0;
    tasks([&]() { info = A.Cholesky(0); });
    for (int j=0; j<n; j++)
      for (int i=0; i<j; i++) Ar(i, j) = A0(i, j);
    check("Cholesky n=" + to_string(n), rel_diff(A, Ar));
    fails += report(type + " Cholesky info", info == 0 && info_r == 0);
    fails += report(type + " Cholesky upper triangle", same_upper(A, A0));
  }
  {
    // fails at pivot 300 of 459: the same info as xPOTRF, and the
    // strict upper triangle untouched
    const int n = 459, k0 = 300;
    auto A = fails_at<scalar_t>(n, k0), A0 = A, Ar = A;
    const int info_r = blas::potrf('L', n, Ar.data(), Ar.ld());
    int info = 0;
    tasks([&]() { info = A.Cholesky(0); });
    fails += report(type + " Cholesky failing at pivot 300: info " +
                    to_string(info) + ", xPOTRF " + to_string(info_r),
                    info == k0 && info_r == k0);
    fails += report(type + " failed Cholesky upper triangle",
                    same_upper(A, A0));
  }
  for (int n : {1, 31, 32, 33, 100}) {
    for (UpLo ul : {UpLo::L, UpLo::U}) {
      auto A = random_matrix<scalar_t>(n, n, g), Ar = A;
      for (int j=0; j<n; j++)
        for (int i=0; i<j; i++) {
          if (ul == UpLo::L) Ar(i, j) = blas::my_conj(Ar(j, i));
          else Ar(j, i) = blas::my_conj(Ar(i, j));
        }
      A.fill_hermitian(ul);
      fails += report(type + " fill_hermitian n=" + to_string(n),
                      rel_diff(A, Ar) == 0.);
    }
  }
  cout << "# " << type << " sequential kernels: largest relative"
       << " difference " << worst << (fails ? " FAILED" : "") << endl;
  return fails;
}

template<typename scalar_t> int test_distributed(const string& type) {
  using real_t = typename RealType<scalar_t>::value_type;
  const double tol = 1e3 * numeric_limits<real_t>::epsilon();
  MPIComm comm;
  BLACSGrid grid(comm);
  mt19937 g(2);
  int fails = 0;
  // the entries of a gathered matrix are checked on the root
  auto check = [&](const string& name, bool ok) {
    int f = (rank_ == 0) ? report(type + " " + name, ok) : 0;
    fails += comm.all_reduce(f, MPI_MAX);
  };
  for (int n : {37, 300, 700}) {
    for (UpLo ul : {UpLo::L, UpLo::U}) {
      DenseMatrix<scalar_t> A, Ar;
      if (!rank_) {
        A = random_matrix<scalar_t>(n, n, g);
        Ar = A;
        for (int j=0; j<n; j++)
          for (int i=0; i<j; i++) {
            if (ul == UpLo::L) Ar(i, j) = blas::my_conj(Ar(j, i));
            else Ar(j, i) = blas::my_conj(Ar(i, j));
          }
      }
      DistributedMatrix<scalar_t> D(&grid, n, n);
      D.scatter(A);
      D.fill_hermitian(ul);
      auto Dg = D.gather();
      check("DistributedMatrix::fill_hermitian n=" + to_string(n),
            !rank_ ? rel_diff(Dg, Ar) == 0. : true);
    }
  }
  // in one PxPOTRF call (one thread) and in panels (more threads)
  const int threads = params::num_threads;
  for (int t : {1, 4}) {
    params::num_threads = t;
    const string how = (t == 1) ? " (one call)" : " (panels)";
    for (int n : {300, 700}) {
      DenseMatrix<scalar_t> A, Ar;
      if (!rank_) {
        A = hpd_matrix<scalar_t>(n, g);
        Ar = A;
        blas::potrf('L', n, Ar.data(), Ar.ld());
        for (int j=0; j<n; j++)
          for (int i=0; i<j; i++) Ar(i, j) = A(i, j);
      }
      DistributedMatrix<scalar_t> D(&grid, n, n);
      D.scatter(A);
      int info = D.Cholesky();
      auto Dg = D.gather();
      check("DistributedMatrix::Cholesky n=" + to_string(n) + how,
            info == 0 && (!rank_ ? rel_diff(Dg, Ar) <= tol &&
                          same_upper(Dg, A) : true));
    }
    {
      // fails at pivot 600 of 700, in the second panel
      const int n = 700, k0 = 600;
      DenseMatrix<scalar_t> A;
      if (!rank_) A = fails_at<scalar_t>(n, k0);
      DistributedMatrix<scalar_t> D(&grid, n, n);
      D.scatter(A);
      // the same info on all processes of the grid (a process outside
      // of the grid gets 0)
      int info = D.Cholesky();
      auto Dg = D.gather();
      check("DistributedMatrix::Cholesky failing at pivot 600" + how +
            ": info " + to_string(info),
            comm.all_reduce((!D.active() || info == k0) ? 1 : 0, MPI_MIN) &&
            (!rank_ ? same_upper(Dg, A) : true));
    }
  }
  params::num_threads = threads;
  if (!rank_)
    cout << "# " << type << " distributed kernels on " << comm.size()
         << " processes" << (fails ? " FAILED" : "") << endl;
  return fails;
}

int main(int argc, char* argv[]) {
  int thread_level;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &thread_level);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
  int fails = 0;
  {
    // the OpenMP task recursion of the kernels, also with one thread
    params::task_recursion_cutoff_level = 6;
    if (!rank_)
      fails = test_sequential<float>("float") +
        test_sequential<double>("double") +
        test_sequential<complex<float>>("complex<float>") +
        test_sequential<complex<double>>("complex<double>");
    MPI_Bcast(&fails, 1, MPI_INT, 0, MPI_COMM_WORLD);
    fails += test_distributed<double>("double") +
      test_distributed<complex<double>>("complex<double>");
  }
  if (!rank_) cout << (fails ? "TEST FAILED" : "TEST PASSED") << endl;
  scalapack::Cblacs_exit(1);
  MPI_Finalize();
  return fails;
}
