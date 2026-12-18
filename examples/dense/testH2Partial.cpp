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
 * The element callback is the distributed one (delem_blocks_t), which routes
 * through ButterflyPACK's distributed bridge as FrontHODLRMPI does.  The
 * sequential one (elem_blocks_t, BPACK_block_evaluation_seq) cannot serve a
 * multi-rank entry round: a round gives each intersection to the rank that
 * asked for it, while the seq bridge lays every intersection out as
 * consecutive local data, so it overruns on 2 ranks and up -- for a full
 * factorization just as much as a partial one.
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
    // each intersection arrives on the rank that asked for it, as a wrapper
    // on a 1x1 grid, and on a null grid elsewhere
    auto Aelem = [&](vector<vector<size_t>>& I, vector<vector<size_t>>& J,
                     vector<DistributedMatrixWrapper<double>>& B,
                     bpack::ExtractionMeta&) {
      for (size_t b=0; b<I.size(); b++) {
        if (!B[b].active()) continue;
        for (int j=0; j<B[b].lcols(); j++)
          for (int i=0; i<B[b].lrows(); i++)
            B[b](i, j) = kernel(int(I[b][B[b].rowl2g(i)]),
                                int(J[b][B[b].coll2g(j)]));
      }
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
    //
    // The vectors over all the points are the rank's own slice of the 1D
    // block-row distribution, rows [begin_row(), end_row()) in input order --
    // h2_to_tree indexes them locally.  out2 and x2 are global and
    // replicated, like the Schur complement.
    {
      DenseMatrix<double> xtrue(N, 1), b(N, 1);
      xtrue.random();
      c.broadcast(xtrue.data(), N);                     // the same on all ranks
      gemm(Trans::N, Trans::N, 1., A, xtrue, 0., b);    // b = A x_true

      DenseMatrix<double> x2true(n22, 1);
      for (int i=0; i<n22; i++) x2true(i, 0) = xtrue(n11+i, 0);

      const int lr = int(H.lrows()), r0 = int(H.begin_row());
      DenseMatrix<double> bloc(lr, 1);
      for (int i=0; i<lr; i++) bloc(i, 0) = b(r0 + i, 0);

      DenseMatrix<double> out2(n22, 1), cbx2(n22, 1);
      H.partial_forward(bloc, out2);
      gemm(Trans::N, Trans::N, 1., CB, x2true, 0., cbx2);
      const double ef = relerr(out2, cbx2);
      if (c.is_root())
        cout << "# forward:  ||out2 - CB*x2_true|| / ||CB*x2_true|| = " << ef << endl;
      if (!(ef < 1e-4)) fail++;

      DenseMatrix<double> xloc(lr, 1);
      xloc.zero();
      H.partial_backward(xloc, x2true);                 // the F11 part
      double num = 0., den = 0.;
      for (int i=0; i<lr; i++) {
        const int gi = r0 + i;
        if (gi >= n11) continue;                        // F11 rows only
        const double d = xloc(i, 0) - xtrue(gi, 0);
        num += d * d;
        den += xtrue(gi, 0) * xtrue(gi, 0);
      }
      num = c.all_reduce(num, MPI_SUM);
      den = c.all_reduce(den, MPI_SUM);
      const double eb = den > 0. ? sqrt(num / den) : 0.;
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
