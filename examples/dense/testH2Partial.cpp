/*
 * STRUMPACK -- STRUctured Matrices PACKage.
 * See the license in the other files of this directory.
 */
/**
 * \file testH2Partial.cpp
 * \brief One H2 over F11 followed by F22, factored partially, checked
 * against a dense reference.
 *
 * The partial factorization (ButterflyPACK's H2_partial) eliminates only the
 * leading n11 points and then serves the Schur complement of the rest,
 * CB = A22 - A21 A11^-1 A12, which is what a multifrontal front hands its
 * parent.  This driver builds the same matrix densely and compares, so that
 * the wrapper's marshalling -- index bases, row counts, the order the Schur
 * complement is indexed in -- is checked rather than assumed.
 *
 * Arguments: the grid size per dimension (N = g^3) and, optionally, the F11
 * size.  An F11 size of 0 factors everything and stops after the
 * factorization, which is the control for telling a harness problem from a
 * partial-path one.
 *
 * Known limit: with a leaf small enough to deepen the tree (--h2_leaf_size 64
 * at g=16) the partial factorization throws "H2 entries: a block not fetched
 * yet (collective callback)".  The F22 step of
 * h2_parallel/unstructured/partial.hpp requests kernel entries for the pairs
 * no elimination touched without the item discipline of
 * core/collective_entries.hpp (entry_item_begin / entry_checkpoint, which the
 * F11 path in factorization_impl.hpp does use), so a miss throws instead of
 * being recorded and retried in a later round.  It appears only when the
 * entries come from a user callback -- ButterflyPACK's own driver reads its
 * kernel directly and never meets it -- and a full factorization on the same
 * tree with the same callback is fine.
 */
#include <iostream>
#include <vector>
#include <cmath>
#include <random>

#include "BPACK/BPACKMatrix.hpp"
#include "dense/DenseMatrix.hpp"
#include "misc/MPIWrapper.hpp"

using namespace std;
using namespace strumpack;

int main(int argc, char* argv[]) {
  MPI_Init(&argc, &argv);
  int fail = 0;
  {
    MPIComm c;
    int g = 8;
    if (argc > 1) g = stoi(argv[1]);
    const int N = g * g * g;
    // argv[2] = the F11 size; 0 factors everything, which is the control
    // for telling a harness problem from a partial-path one
    int n11 = N / 2;              // F11: the leading half, in input order
    if (argc > 2) n11 = stoi(argv[2]);
    const int n22 = N - n11;
    const bool partial = n11 > 0;

    bpack::BPACKOptions<double> opts(7);   // the H2 flavour (format 7)
    opts.set_from_command_line(argc, argv);
    opts.set_format(7);
    if (partial) opts.set_H2_partial(n11);

    // a cube of points; F11 is simply the first n11 of them
    vector<double> xyz(3 * N);
    for (int i=0, p=0; i<g; i++)
      for (int j=0; j<g; j++)
        for (int k=0; k<g; k++, p++) {
          xyz[3*p+0] = i; xyz[3*p+1] = j; xyz[3*p+2] = k;
        }
    // compressible and nonsymmetric (the partial path is nonsymmetric only),
    // with a diagonal that keeps A11 well conditioned
    auto kernel = [&](int i, int j) {
      double d2 = 0.;
      for (int d=0; d<3; d++) {
        const double t = xyz[3*i+d] - xyz[3*j+d];
        d2 += t * t;
      }
      double v = 1. / (1. + sqrt(d2));
      v *= 1. + 0.05 * (xyz[3*i+2] - xyz[3*j+2]);
      // enough to keep A11 solvable, not enough to dominate the norms and
      // make every comparison below pass on the diagonal alone
      if (i == j) v += 4.;
      return v;
    };

    if (c.is_root())
      cout << "# N = " << N << ", F11 = " << n11 << ", F22 = " << n22
           << ", tolerance " << opts.rel_tol() << endl;

    // ---- the dense reference: CB = A22 - A21 A11^-1 A12 ----------------
    DenseMatrix<double> A(N, N);
    for (int j=0; j<N; j++)
      for (int i=0; i<N; i++) A(i, j) = kernel(i, j);
    DenseMatrix<double> A11(n11, n11), A12(n11, n22), A21(n22, n11), CB(n22, n22);
    for (int j=0; j<n11; j++) for (int i=0; i<n11; i++) A11(i, j) = A(i, j);
    for (int j=0; j<n22; j++) for (int i=0; i<n11; i++) A12(i, j) = A(i, n11+j);
    for (int j=0; j<n11; j++) for (int i=0; i<n22; i++) A21(i, j) = A(n11+i, j);
    for (int j=0; j<n22; j++) for (int i=0; i<n22; i++) CB(i, j) = A(n11+i, n11+j);
    {
      auto A11f = A11;
      auto piv = A11f.LU();
      DenseMatrix<double> Y = A12;            // Y = A11^-1 A12
      A11f.solve_LU_in_place(Y, piv);
      gemm(Trans::N, Trans::N, -1., A21, Y, 1., CB);
    }

    // ---- the H2, factored partially ------------------------------------
    bpack::BPACKMatrix<double> H(c, N, xyz.data(), 3, opts);
    const auto& iperm = H.iperm();           // not needed: entries use original ids
    (void)iperm;
    auto Aelem = [&](vector<vector<size_t>>& I, vector<vector<size_t>>& J,
                     vector<DenseMatrixWrapper<double>>& B,
                     bpack::ExtractionMeta&) {
      for (size_t b=0; b<I.size(); b++)
        for (size_t j=0; j<J[b].size(); j++)
          for (size_t i=0; i<I[b].size(); i++)
            B[b](i, j) = kernel(int(I[b][i]), int(J[b][j]));
    };
    H.compress(Aelem);
    H.factor();
    if (c.is_root())
      cout << "# factorization done, Schur order "
           << H.partial_schur_rows() << " (expected "
           << (partial ? n22 : 0) << ")" << endl;
    if (H.partial_schur_rows() != (partial ? n22 : 0)) { fail++; }
    // the control run (F11 = 0) only has to get this far; it must not
    // MPI_Finalize here, with the MPIComm and the matrix still in scope to
    // destruct afterwards
    if (!partial && c.is_root())
      cout << "# full factorization ok (control)" << endl;
    if (partial) {

    auto relerr = [](const DenseMatrix<double>& X,
                     const DenseMatrix<double>& R) {
      DenseMatrix<double> D(X);
      D.scaled_add(-1., R);
      return D.normF() / R.normF();
    };

    // ---- the Schur complement, by entries ------------------------------
    {
      vector<size_t> I(n22), J(n22);
      for (int i=0; i<n22; i++) { I[i] = i; J[i] = i; }
      DenseMatrix<double> S(n22, n22);
      H.partial_schur_extract(I, J, S);
      const double e = relerr(S, CB);
      if (c.is_root())
        cout << "# ||CB_extract - CB_dense||_F / ||CB_dense||_F = " << e << endl;
      if (!(e < 1e-4)) fail++;
    }

    // ---- the Schur complement, by product ------------------------------
    {
      DenseMatrix<double> X2(n22, 3), Y2(n22, 3), Yref(n22, 3);
      X2.random();
      H.partial_schur_mult(X2, Y2);
      gemm(Trans::N, Trans::N, 1., CB, X2, 0., Yref);
      const double e = relerr(Y2, Yref);
      if (c.is_root())
        cout << "# ||CB*x - CB_dense*x||_F / ||CB_dense*x||_F = " << e << endl;
      if (!(e < 1e-4)) fail++;
    }

    // ---- the partial solves, each half on its own ----------------------
    // verification.hpp states the contract: the forward solve of b = A x_true
    // gives b2 - F21 F11^-1 b1 = CB x2_true, and the backward solve fed
    // x2_true gives x1_true back.  Checked separately, so a failure says
    // which half it is.
    {
      DenseMatrix<double> xtrue(N, 1), b(N, 1);
      xtrue.random();
      gemm(Trans::N, Trans::N, 1., A, xtrue, 0., b);     // b = A x_true

      DenseMatrix<double> x2true(n22, 1);
      for (int i=0; i<n22; i++) x2true(i, 0) = xtrue(n11+i, 0);

      DenseMatrix<double> out2(n22, 1), cbx2(n22, 1);
      H.partial_forward(b, out2);
      gemm(Trans::N, Trans::N, 1., CB, x2true, 0., cbx2);
      const double ef = relerr(out2, cbx2);
      if (c.is_root())
        cout << "# forward:  ||out2 - CB*x2_true|| / ||CB*x2_true|| = " << ef << endl;
      if (!(ef < 1e-4)) fail++;

      DenseMatrix<double> x(N, 1);
      x.zero();
      H.partial_backward(x, x2true);                     // should give x1_true
      DenseMatrix<double> x1(n11, 1), x1true(n11, 1);
      for (int i=0; i<n11; i++) { x1(i, 0) = x(i, 0); x1true(i, 0) = xtrue(i, 0); }
      const double eb = relerr(x1, x1true);
      if (c.is_root())
        cout << "# backward: ||x1 - x1_true|| / ||x1_true|| = " << eb << endl;
      if (!(eb < 1e-4)) fail++;
    }

    H.partial_schur_release();
    }
    if (c.is_root())
      cout << (fail ? "# FAILED" : "# all checks passed") << endl;
  }
  MPI_Finalize();
  return fail;
}
