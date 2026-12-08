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
// Selective inversion of the distributed fronts, on a nearly singular
// matrix: A = C^T C - eps I (real) or C^T C - eps (1 + i) I (complex),
// with C the discrete curl on the interior edges of an m^3 cell grid (a
// large near null space of discrete gradients, like a low frequency
// Maxwell operator). One solver is factored several times (with
// update_matrix_values) with different options, and each factorization
// is used for a solve with 1 and with 2 right-hand sides. The checks do
// not depend on the separator tree:
//  - with the default limit, the residual is within a factor 10 of the
//    one without inversion,
//  - with a limit of 1e300 every distributed front is inverted, so the
//    solution differs from the one without inversion (more than one
//    process),
//  - with a limit of 0 (no inversion attempted) and of 1 (the inverses
//    are computed but rejected, the condition number is larger than 1)
//    the solution is bitwise identical to the one without inversion,
//  - after a factorization with inverted fronts, a refactorization with
//    a limit of 0, or with the option disabled, is bitwise identical to
//    no inversion, and a refactorization with 1e300 repeats the first
//    one with 1e300.
// Whether the default limit inverts some fronts and keeps others
// depends on the tree, and is only printed.
// With ZFP or SZ3, a well conditioned matrix (eps = -1, the default
// lossy accuracy is too coarse for the nearly singular one) is solved
// with the distributed fronts stored compressed (lossy, lossless,
// zfp_blr_hodlr, whose fronts are all dense at this size): such a
// front is not inverted, so the solution with a limit of 1e300 and
// with the default limit is bitwise identical to the one without
// inversion.
// L11 and U11 of a front are inverted separately. To put them on
// different sides of a limit, the ordering is given (nested dissection
// of an m^3 grid, so the fronts do not depend on the number of
// processes) and the matrix is I - 0.7 S - 0.01 W, with S the entries
// of the 7-point stencil above the diagonal in the elimination order
// and W those below it. There is no pivoting, L11 of every front is
// close to the identity, and U11 of the larger fronts is ill
// conditioned (paths of entries 0.7 in a separator plane): in the
// root front the condition numbers are about 2 and 3e4 (real) and 1.3
// and 1e3 (complex). With a limit of 100, L11 is inverted and U11 of
// the larger fronts is not. For the transposed matrix, U11 is inverted
// and L11 is not. In both cases the solution differs from the one
// without inversion (a factor is inverted) and from the one with a
// limit of 1e300 (a factor is not), and its residual is within a
// factor 10 of the one without inversion: a solve that takes one
// factor for the other, or an inverse for a factor, fails this.
// U11 is not inverted at all if a lower bound of its condition number
// (a pivot that is small compared to its row) is above the limit. In
// the two matrices above this bound stays below the limit, so U11 is
// inverted and then rejected. A third matrix, I - 0.7 S - 1e-4 W with
// entries -1000 instead of -0.7 in the first row of the root front,
// has a bound of about 2000 in the root front: the same checks hold
// with U11 skipped in the root front and rejected in the other ones.
#include <cmath>
#include <complex>
#include <cstring>
#include <map>
#include <vector>
#include <iostream>
using namespace std;

#include "StrumpackSparseSolverMPIDist.hpp"
using namespace strumpack;

// a matrix in CSR (real part)
struct CSR {
  int n = 0;
  std::vector<int> ptr, ind;
  std::vector<double> val;
};

// the curl-curl matrix (the diagonal includes -eps)
struct CurlCurl : CSR {
  CurlCurl(int m, double eps) {
    auto nid = [&](int i, int j, int k) {
      return i + (m+1) * (j + (m+1) * k);
    };
    auto interior = [&](int d, const int* c) {
      for (int e=0; e<3; e++) {
        if (c[e] < 0 || c[e] > m) return false;
        if (e == d) { if (c[e] >= m) return false; }
        else if (c[e] == 0 || c[e] == m) return false;
      }
      return true;
    };
    // interior edges: direction d, origin node (i,j,k)
    std::map<std::pair<int,int>,int> eid;
    for (int k=0; k<=m; k++)
      for (int j=0; j<=m; j++)
        for (int i=0; i<=m; i++)
          for (int d=0; d<3; d++) {
            int c[3] = {i, j, k};
            if (interior(d, c)) {
              int id = eid.size();
              eid[{d, nid(i, j, k)}] = id;
            }
          }
    n = eid.size();
    // C has one row per face: the circulation of its edges
    std::vector<std::map<int,double>> A(n);
    for (int k=0; k<=m; k++)
      for (int j=0; j<=m; j++)
        for (int i=0; i<=m; i++)
          for (int d=0; d<3; d++) {
            int a = (d + 1) % 3, b = (d + 2) % 3, c0[3] = {i, j, k};
            if (c0[a] >= m || c0[b] >= m) continue;
            std::vector<std::pair<int,double>> row;
            auto edge = [&](int dir, int shift, double s) {
              int c[3] = {i, j, k};
              if (shift >= 0) c[shift]++;
              if (interior(dir, c))
                row.push_back({eid[{dir, nid(c[0], c[1], c[2])}], s});
            };
            edge(a, -1, 1.); edge(b, a, 1.); edge(a, b, -1.); edge(b, -1, -1.);
            for (auto& x : row)
              for (auto& y : row) A[x.first][y.first] += x.second * y.second;
          }
    for (int i=0; i<n; i++) A[i][i] -= eps;
    ptr.assign(1, 0);
    for (int i=0; i<n; i++) {
      for (auto& e : A[i]) { ind.push_back(e.first); val.push_back(e.second); }
      ptr.push_back(ind.size());
    }
  }
};

// I - up S - lo W on an m^3 grid: S (W) are the entries of the 7-point
// stencil above (below) the diagonal in the nested dissection ordering
// perm (perm[i] is the position of grid point i). With big, the
// entries of S in the first row of the root front (the last plane of
// the ordering) are -big.
struct Triangular : CSR {
  std::vector<int> perm;
  Triangular(int m, double lo, double up, double big=0.) {
    n = m * m * m;
    perm.resize(n);
    int pos = 0;
    nd(m, 0, 0, 0, m, m, m, pos);
    ptr.assign(1, 0);
    for (int k=0, i=0; k<m; k++)
      for (int j=0; j<m; j++)
        for (int x=0; x<m; x++, i++) {
          auto add = [&](int xx, int jj, int kk) {
            if (xx < 0 || xx >= m || jj < 0 || jj >= m || kk < 0 || kk >= m)
              return;
            int c = xx + m * (jj + m * kk);
            ind.push_back(c);
            val.push_back(c == i ? 1. : perm[c] < perm[i] ? -lo :
                          (big && perm[i] == n - m * m) ? -big : -up);
          };
          add(x, j, k-1); add(x, j-1, k); add(x-1, j, k); add(x, j, k);
          add(x+1, j, k); add(x, j+1, k); add(x, j, k+1);
          ptr.push_back(ind.size());
        }
  }
  // the box [x0,x1) x [y0,y1) x [z0,z1): both halves, then the middle
  // plane of its longest side
  void nd(int m, int x0, int y0, int z0, int x1, int y1, int z1, int& pos) {
    int lo[3] = {x0, y0, z0}, hi[3] = {x1, y1, z1}, d = 0;
    for (int e=1; e<3; e++)
      if (hi[e] - lo[e] > hi[d] - lo[d]) d = e;
    if (hi[d] <= lo[d]) return;
    int mid = (lo[d] + hi[d]) / 2, l[3] = {x1, y1, z1}, r[3] = {x0, y0, z0};
    if (hi[d] - lo[d] > 2) {
      l[d] = mid;
      r[d] = mid + 1;
      nd(m, x0, y0, z0, l[0], l[1], l[2], pos);
      nd(m, r[0], r[1], r[2], x1, y1, z1, pos);
      lo[d] = mid;
      hi[d] = mid + 1;
    }
    for (int k=lo[2]; k<hi[2]; k++)
      for (int j=lo[1]; j<hi[1]; j++)
        for (int i=lo[0]; i<hi[0]; i++)
          perm[i + m * (j + m * k)] = pos++;
  }
};

template<typename T> T value(double re, double) { return re; }
template<> std::complex<double> value(double re, double im) { return {re, im}; }

// perm: the ordering, instead of METIS; alone: "L11" or "U11", the
// factor that a limit of 100 inverts alone
template<typename T> int run
(const CSR& cc, double eps, const char* name,
 CompressionType comp=CompressionType::NONE, const int* perm=nullptr,
 const char* alone=nullptr) {
  int rank, P;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &P);
  const int n = cc.n;
  std::vector<int> dist(P+1);
  for (int p=0; p<=P; p++) dist[p] = (long long)n * p / P;
  const int lo = dist[rank], nloc = dist[rank+1] - lo;
  // local rows of A, with -eps i on the diagonal for complex T
  std::vector<int> ptr(1, 0), ind;
  std::vector<T> val;
  for (int i=lo; i<lo+nloc; i++) {
    for (int e=cc.ptr[i]; e<cc.ptr[i+1]; e++) {
      ind.push_back(cc.ind[e]);
      val.push_back(value<T>(cc.val[e], cc.ind[e] == i ? -eps : 0.));
    }
    ptr.push_back(ind.size());
  }
  // b = A [x1, x2], column major with leading dimension nloc
  const int nrhs = 2;
  std::vector<T> xt(std::size_t(n) * nrhs), b(std::size_t(nloc) * nrhs);
  for (int c=0; c<nrhs; c++)
    for (int i=0; i<n; i++)
      xt[i+std::size_t(c)*n] = value<T>
        (std::sin(0.37 * i + c) + std::cos(1.3 * i * i), std::cos(0.71 * i * c));
  for (int c=0; c<nrhs; c++)
    for (int i=0; i<nloc; i++)
      for (int e=ptr[i]; e<ptr[i+1]; e++)
        b[i+std::size_t(c)*nloc] += val[e] * xt[ind[e]+std::size_t(c)*n];

  // relative residual ||b - A x||_F / ||b||_F of nc columns
  const int w = sizeof(T) / sizeof(double);
  std::vector<int> cnt(P), dsp(P);
  for (int p=0; p<P; p++) {
    cnt[p] = w * (dist[p+1] - dist[p]);
    dsp[p] = w * dist[p];
  }
  auto residual = [&](const std::vector<T>& x, int nc) {
    double rb[2] = {0., 0.};
    std::vector<T> xg(n);
    for (int c=0; c<nc; c++) {
      MPI_Allgatherv(x.data() + std::size_t(c)*nloc, w * nloc, MPI_DOUBLE,
                     xg.data(), cnt.data(), dsp.data(), MPI_DOUBLE,
                     MPI_COMM_WORLD);
      for (int i=0; i<nloc; i++) {
        T bi = b[i+std::size_t(c)*nloc], r = bi;
        for (int e=ptr[i]; e<ptr[i+1]; e++) r -= val[e] * xg[ind[e]];
        rb[0] += std::norm(r);
        rb[1] += std::norm(bi);
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, rb, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return std::sqrt(rb[0] / rb[1]);
  };
  auto identical = [&](const std::vector<T>& x, const std::vector<T>& y) {
    int same = x.size() == y.size() &&
      !std::memcmp(x.data(), y.data(), x.size() * sizeof(T));
    MPI_Allreduce(MPI_IN_PLACE, &same, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    return bool(same);
  };

  struct Result { std::vector<T> x1, x2; double r1, r2; };
  SparseSolverMPIDist<T,int> sp(MPI_COMM_WORLD, false);
  sp.options().set_matching(MatchingJob::NONE);
  sp.options().set_Krylov_solver(KrylovSolver::DIRECT);
  sp.options().set_reordering_method(ReorderingStrategy::METIS);
  sp.options().set_compression(comp);
  sp.set_distributed_csr_matrix
    (nloc, ptr.data(), ind.data(), val.data(), dist.data(), false);
  if (perm && sp.reorder(perm) != ReturnCode::SUCCESS) return 1;
  int nfail = 0, nfact = 0;
  // limit < 0: selective inversion disabled
  auto factor_solve = [&](double limit) {
    if (nfact++)
      sp.update_matrix_values
        (nloc, ptr.data(), ind.data(), val.data(), dist.data(), false);
    if (limit < 0) sp.options().disable_selective_inversion();
    else {
      sp.options().enable_selective_inversion();
      sp.options().set_selective_inversion_max_cond(limit);
    }
    Result r{std::vector<T>(nloc), std::vector<T>(std::size_t(nloc) * nrhs),
             0., 0.};
    if (sp.factor() != ReturnCode::SUCCESS ||
        sp.solve(b.data(), r.x1.data()) != ReturnCode::SUCCESS ||
        sp.solve(nrhs, b.data(), nloc, r.x2.data(), nloc) !=
        ReturnCode::SUCCESS)
      nfail++;
    r.r1 = residual(r.x1, 1);
    r.r2 = residual(r.x2, nrhs);
    return r;
  };
  auto check = [&](bool ok, const char* what) {
    if (!ok) {
      nfail++;
      if (!rank) cout << "FAILED (" << name << "): " << what << endl;
    }
  };
  auto same_as = [&](const Result& a, const Result& b) {
    return identical(a.x1, b.x1) && identical(a.x2, b.x2);
  };
  const double inf = 1e300;
  if (comp != CompressionType::NONE) {
    auto off = factor_solve(-1), all = factor_solve(inf),
      def = factor_solve(1e3);
    if (!rank)
      cout << "# " << name << ", " << get_name(comp) << " storage, " << P
           << " processes, relative residual (1 and " << nrhs
           << " right-hand sides): no inversion " << off.r1 << " "
           << off.r2 << ", limit 1e300 " << all.r1 << " " << all.r2 << endl;
    check(std::isfinite(off.r1) && std::isfinite(off.r2),
          "residual with compressed storage");
    check(same_as(all, off), "limit 1e300 differs from no inversion "
          "with compressed storage");
    check(same_as(def, off), "default limit differs from no inversion "
          "with compressed storage");
    return nfail;
  }
  if (alone) {
    auto off = factor_solve(-1), mix = factor_solve(100.),
      all = factor_solve(inf);
    if (!rank)
      cout << "# " << name << ", " << alone << " inverted alone, " << P
           << " processes, relative residual (1 and " << nrhs
           << " right-hand sides): no inversion " << off.r1 << " "
           << off.r2 << ", limit 100 " << mix.r1 << " " << mix.r2 << endl;
    check(mix.r1 <= 10. * off.r1 + 1e-15 && mix.r2 <= 10. * off.r2 + 1e-15,
          "one factor inverted less accurate");
    if (P > 1) {
      check(!identical(mix.x1, off.x1) && !identical(mix.x2, off.x2),
            "limit 100 did not invert a factor");
      check(!identical(mix.x1, all.x1) && !identical(mix.x2, all.x2),
            "limit 100 inverted every factor");
    }
    return nfail;
  }
  auto off = factor_solve(-1), def = factor_solve(1e3),
    all = factor_solve(inf), lim0 = factor_solve(0.),
    all2 = factor_solve(inf), dis = factor_solve(-1),
    lim1 = factor_solve(1.);
  if (!rank)
    cout << "# " << name << ", " << P << " processes, relative residual"
         << " (1 and " << nrhs << " right-hand sides): no inversion "
         << off.r1 << " " << off.r2 << ", default limit " << def.r1 << " "
         << def.r2 << ", limit 1e300 " << all.r1 << " " << all.r2 << endl;
  check(def.r1 <= 10. * off.r1 + 1e-15 && def.r2 <= 10. * off.r2 + 1e-15,
        "selective inversion less accurate");
  check(std::isfinite(all.r1) && std::isfinite(all.r2),
        "residual with every front inverted");
  if (P > 1)
    check(!identical(all.x1, off.x1) && !identical(all.x2, off.x2),
          "limit 1e300 did not invert a front");
  check(same_as(lim0, off), "limit 0 differs from no inversion");
  check(same_as(lim1, off), "limit 1 differs from no inversion");
  check(same_as(all2, all), "refactorization with 1e300 differs");
  check(same_as(dis, off), "refactorization with the option disabled "
        "differs from no inversion");
  bool some_inv = !identical(def.x1, off.x1),
    some_kept = !identical(def.x1, all.x1);
  if (!rank)
    cout << "# " << name << ", default limit: "
         << (some_inv ? "some" : "no") << " front inverted, "
         << (some_kept ? "some" : "no") << " front kept (depends on the "
         << "separator tree, not checked)" << endl;
  return nfail;
}

int main(int argc, char* argv[]) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const double eps = 1e-9;
  CurlCurl cc(12, eps);
  int nfail = run<double>(cc, eps, "double") +
    run<std::complex<double>>(cc, eps, "complex<double>");
  // U11 ill conditioned, L11 (the transposed matrix), U11 with a
  // small pivot
  Triangular tu(12, 0.01, 0.7), tl(12, 0.7, 0.01),
    tp(12, 1e-4, 0.7, 1000.);
  const auto none = CompressionType::NONE;
  nfail += run<double>(tu, -0.5, "double", none, tu.perm.data(), "L11") +
    run<std::complex<double>>
    (tu, -0.5, "complex<double>", none, tu.perm.data(), "L11") +
    run<double>(tl, -0.5, "double", none, tl.perm.data(), "U11") +
    run<std::complex<double>>
    (tl, -0.5, "complex<double>", none, tl.perm.data(), "U11") +
    run<double>(tp, -0.5, "double", none, tp.perm.data(), "L11") +
    run<std::complex<double>>
    (tp, -0.5, "complex<double>", none, tp.perm.data(), "L11");
#if defined(STRUMPACK_USE_ZFP) || defined(STRUMPACK_USE_SZ3)
  const double epsw = -1.;
  CurlCurl cw(12, epsw);
  for (auto comp : {CompressionType::LOSSY, CompressionType::LOSSLESS,
                    CompressionType::ZFP_BLR_HODLR})
    nfail += run<double>(cw, epsw, "double", comp) +
      run<std::complex<double>>(cw, epsw, "complex<double>", comp);
#endif
  MPI_Allreduce(MPI_IN_PLACE, &nfail, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (!rank && !nfail) cout << "# passed" << endl;
  MPI_Finalize();
  return nfail ? 1 : 0;
}
