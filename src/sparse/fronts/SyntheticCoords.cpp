/*
 * STRUMPACK -- STRUctured Matrices PACKage.
 * See the license in the other files of this directory.
 */
#include "SyntheticCoords.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "dense/BLASLAPACKWrapper.hpp"

#if defined(STRUMPACK_USE_MPI)
#include "misc/MPIWrapper.hpp"
#endif
#if defined(_OPENMP)
#include "omp.h"
#else
inline int omp_in_parallel() { return 0; }
inline int omp_get_max_threads() { return 1; }
#endif

namespace strumpack {

  namespace {

    inline double wall() {
      using clk = std::chrono::steady_clock;
      return std::chrono::duration<double>
        (clk::now().time_since_epoch()).count();
    }

    /*
     * splitmix64, so that the starting block of the eigensolver is the same
     * numbers everywhere: an embedding differing in the last bit gives
     * different Morton trees on different ranks, and the standard library's
     * engines are only required to agree within one implementation.
     */
    struct Rng {
      std::uint64_t s;
      explicit Rng(std::uint64_t seed) : s(seed) {}
      std::uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        auto z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
      }
      double uniform() {   // (-1, 1)
        return 2. * double(next() >> 11) * 0x1.0p-53 - 1.;
      }
    };

    /*
     * One connected component of a front's filled graph, as the operator
     *
     *   N' = D^(-1/2) A_G D^(-1/2) - 2 w w^T,  w = D^(1/2) 1 / ||D^(1/2) 1||
     *
     * The normalized Laplacian is L = I - D^(-1/2) A_G D^(-1/2), so its
     * eigenvalues are 1 minus those of the first term, and the lowest
     * nonzero ones -- the ones that parameterize the component -- sit at N'
     * at its largest, which is the end a Krylov method converges at.
     * Subtracting 2 w w^T reflects the trivial eigenvalue 1 of the
     * normalized adjacency to -1, out of the way, instead of projecting the
     * constant out of every vector by hand.
     *
     * A_G is the mesh's graph, not the elimination fill: see FrontGraph.
     */
    struct NormAdj {
      int n = 0;
      std::vector<int> ptr, ind;
      std::vector<double> deg, isd, w;

      void finish() {
        deg.assign(n, 0.);
        for (int i=0; i<n; i++) deg[i] = double(ptr[i+1] - ptr[i]);
        isd.resize(n);
        w.resize(n);
        double nrm = 0.;
        for (int i=0; i<n; i++) {
          isd[i] = deg[i] > 0. ? 1. / std::sqrt(deg[i]) : 0.;
          w[i] = std::sqrt(deg[i]);
          nrm += deg[i];
        }
        nrm = std::sqrt(nrm);
        if (nrm > 0.)
          for (int i=0; i<n; i++) w[i] /= nrm;
      }
    };


    /* Columns in one Lanczos block.  Capped only so that the operator can
     * keep its accumulators on the stack; the block is k+2 wide and k is
     * the embedding dimension plus one. */
    const int MAXB = 32;
    int block_size(int n, int k) {
      return std::min(std::min(n/2, k + 2), MAXB);
    }


    /*
     * How one component's eigensolve is spread over the ranks of a front.
     *
     * The Lanczos basis is distributed by rows: each rank keeps nloc of the
     * n rows of every column.  That makes the two products the
     * reorthogonalization is built from -- the ones that dominate -- a
     * local product of the same shape plus a reduction of the small matrix
     * between them, and leaves W -= V C local outright.  The one thing a
     * row of the operator needs and cannot hold is the whole input vector,
     * since row i of A_G reaches anywhere, so the b columns of one block
     * are gathered whole once per block step.  They are kept row major
     * while they travel, which makes each rank's contribution a single
     * contiguous run and the gather a plain Allgatherv with nothing to
     * pack.
     *
     * Ranks past n/256 rows get an empty range instead of being left out of
     * it: they still call every collective, so there is one control flow
     * and no second communicator to build, and a component too small to
     * spread does not pay for ranks that would hold a hundred rows each.
     *
     * Every number a decision is taken on -- a norm, a Ritz residual, the
     * projected matrix -- comes out of a reduction, so all ranks hold the
     * same bytes and take the same branch.  That is what keeps the inner
     * counts and the restarts in step, and the failure it rules out is a
     * deadlock on mismatched collectives rather than a disagreement in the
     * last digit.
     *
     * What it gives up is a result independent of the rank count: a sum
     * split P ways and added back is not the sum, so an embedding computed
     * on 64 ranks differs in the last bits from the same one on 4.  Within
     * a run every rank of a front has identical coordinates, which is the
     * property the Morton tree needs; across runs at different rank counts
     * they agree to the eigensolver's tolerance and no further.
     */
#if defined(STRUMPACK_USE_MPI)
    struct Dist {
      const MPIComm* comm = nullptr;
      int P = 1, p = 0, n = 0, b = 1, r0 = 0, r1 = 0, nloc = 0;
      std::vector<int> cnt, dsp;   // doubles of a b-column block, and where

      Dist(const MPIComm* c, int n_, int b_) : n(n_), b(b_) {
        r1 = n; nloc = n;
        const int Pu = c ? std::max(1, std::min(c->size(), n / 256)) : 1;
        if (Pu < 2) return;
        comm = c; P = Pu; p = c->rank();
        cnt.assign(c->size(), 0);
        dsp.assign(c->size(), 0);
        for (int q=0; q<c->size(); q++) {
          const int a = q < Pu ? int(std::size_t(n)*q/Pu) : n;
          const int z = q < Pu ? int(std::size_t(n)*(q+1)/Pu) : n;
          cnt[q] = b * (z - a);
          dsp[q] = cnt[q] ? b * a : 0;
          if (q == p) { r0 = a; r1 = z; }
        }
        nloc = r1 - r0;
      }
      bool on() const { return comm != nullptr; }
      /* the same bytes on every rank afterwards, which is the whole point */
      void sum(double* x, int m) const {
        if (comm && m) comm->all_reduce(x, m, MPI_SUM);
      }
      /* nc columns of a row-major block, this rank's run already in place */
      void gather(double* full, int nc) const {
        if (!comm) return;
        if (nc == b) comm->all_gather_v(full, cnt.data(), dsp.data());
        else {
          std::vector<int> cc(cnt.size()), dd(dsp.size());
          for (std::size_t q=0; q<cnt.size(); q++) {
            cc[q] = cnt[q] / b * nc;
            dd[q] = dsp[q] / b * nc;
          }
          comm->all_gather_v(full, cc.data(), dd.data());
        }
      }
      // dsp is empty when the split is off, and p is then 0 anyway
      int off(int nc) const { return (comm && nloc) ? dsp[p] / b * nc : 0; }
    };
#else
    struct Dist {
      int P = 1, p = 0, n = 0, b = 1, r0 = 0, r1 = 0, nloc = 0;
      Dist(const void*, int n_, int b_) : n(n_), b(b_), r1(n_), nloc(n_) {}
      bool on() const { return false; }
      void sum(double*, int) const {}
      void gather(double*, int) const {}
      int off(int) const { return 0; }
    };
#endif

    /*
     * Y (nloc x b, column major) = N' X, with X the same rows of the same b
     * columns.  X is scaled by D^{-1/2} on the way into scr (n x b, row
     * major) and gathered there, because row i of A_G reaches anywhere;
     * dot comes back holding w^T X, the b numbers the rank-b deflation
     * needs, and the caller keeps the buffers.
     *
     * One pass over the graph for all b columns rather than b passes: a
     * neighbour's b values are one cache line, which is why the gathered
     * block is stored this way round and not the other.
     */
    void apply_block(const NormAdj& A, const Dist& dd, int b,
                     const double* X, double* scr, double* Y,
                     std::vector<double>& dot) {
      const int nl = dd.nloc, r0 = dd.r0;
      dot.assign(b, 0.);
      for (int q=0; q<b; q++) {        // serial in i: a threaded reduction
        double s = 0.;                 // would move the last bit with the
        const double* x = X + std::size_t(q)*nl;          // thread count
        for (int i=0; i<nl; i++) s += A.w[r0+i] * x[i];
        dot[q] = s;
      }
      dd.sum(dot.data(), b);
      double* mine = scr + dd.off(b);
      for (int i=0; i<nl; i++) {
        const double s = A.isd[r0+i];
        for (int q=0; q<b; q++)
          mine[std::size_t(i)*b + q] = s * X[std::size_t(q)*nl + i];
      }
      dd.gather(scr, b);
#pragma omp parallel for schedule(static) if(!omp_in_parallel() && nl > 2048)
      for (int i=0; i<nl; i++) {
        const int gi = r0 + i;
        double acc[MAXB];
        for (int q=0; q<b; q++) acc[q] = 0.;
        for (int k=A.ptr[gi]; k<A.ptr[gi+1]; k++) {
          const double* z = scr + std::size_t(A.ind[k])*b;
          for (int q=0; q<b; q++) acc[q] += z[q];
        }
        const double si = A.isd[gi], wi = A.w[gi];
        for (int q=0; q<b; q++)
          Y[std::size_t(q)*nl + i] = si * acc[q] - 2. * dot[q] * wi;
      }
    }


    /*
     * The two products the reorthogonalization is made of, threaded by
     * hand.  They dominate: a sweep costs O(n m b) in them against O(nnz b)
     * in the operator, and lengthening the basis to cut the matrix-vector
     * products makes the run slower, not faster (a 200 x 200 separator:
     * 24 blocks 4118 products in 14.3 s, 160 blocks 1916 products in
     * 55.8 s).  OpenBLAS is sequential here by policy, so without this
     * they run on one core of the sixteen a rank has.
     *
     * Each is one BLAS call, cut into slices that share no output element:
     * the first over the columns of V, the second over the rows of W.  So
     * every element is still the same BLAS kernel over the same k, which
     * keeps the result bitwise identical whatever the thread count -- worth
     * having, because a coordinate differing in the last bit is a
     * different Morton tree.  Writing the loops out by hand instead cost
     * 42 s against BLAS's 14 s on one core, and threading only won that
     * back.
     */
    /*
     * Threads worth starting for a product of this size.  An OpenMP
     * barrier and OpenBLAS's own per-thread buffers cost tens of
     * microseconds each, and once the eigensolve is spread over the ranks
     * of a front the local products are small: a 15000-point front over 32
     * ranks leaves 469 rows a rank, and threading that sixteen ways turned
     * a block step that should cost 0.9 ms into 3.6 ms -- the distributed
     * embedding of 100^3 came out slower than the serial one it replaced.
     * The cap is the slicing constraint of the caller; this is the second
     * bound, on work.  400k multiply-adds a thread is about 160 us of it,
     * several times the overhead it has to cover.
     */
    int threads_for(std::size_t work, int cap) {
      if (omp_in_parallel()) return 1;
      return std::max(1, std::min(std::min(cap, omp_get_max_threads()),
                                  int(work / 400000)));
    }

    void gemm_tn(int n, int m, int b, const double* V, const double* W,
                 double* C) {      // C(m x b) = V^T(n x m) W(n x b)
      const int nt = threads_for(std::size_t(n)*m*b, m / 4);
      if (nt < 2) {
        blas::gemm('T', 'N', m, b, n, 1., V, n, W, n, 0., C, m);
        return;
      }
#pragma omp parallel for schedule(static) num_threads(nt)
      for (int t=0; t<nt; t++) {
        const int p0 = int(std::size_t(m)*t/nt), p1 = int(std::size_t(m)*(t+1)/nt);
        if (p1 > p0)
          blas::gemm('T', 'N', p1-p0, b, n, 1., V + std::size_t(p0)*n, n,
                     W, n, 0., C + p0, m);
      }
    }

    void gemm_nn_sub(int n, int m, int b, const double* V, const double* C,
                     double* W) {  // W(n x b) -= V(n x m) C(m x b)
      const int nt = threads_for(std::size_t(n)*m*b, n / 512);
      if (nt < 2) {
        blas::gemm('N', 'N', n, b, m, -1., V, n, C, m, 1., W, n);
        return;
      }
#pragma omp parallel for schedule(static) num_threads(nt)
      for (int t=0; t<nt; t++) {
        const int i0 = int(std::size_t(n)*t/nt), i1 = int(std::size_t(n)*(t+1)/nt);
        if (i1 > i0)
          blas::gemm('N', 'N', i1-i0, b, m, -1., V + i0, n, C, m,
                     1., W + i0, n);
      }
    }

    /*
     * The b columns of W (n x b, column major) orthonormalized against the
     * first m columns of V and against each other: two passes against V,
     * then Gram-Schmidt with one reorthogonalization inside the block.  A
     * column that collapses is refilled from the generator rather than
     * dropped, so a block Lanczos never goes rank deficient in the middle
     * of a sweep; a column that will not stand up after three refills means
     * the Krylov space is exhausted, and the count returned says so.
     */
    int orth(double* W, int b, const double* V, int m,
             std::vector<double>& c, Rng& rng, const Dist& dd) {
      const int n = dd.n, nl = dd.nloc, r0 = dd.r0;
      // a sum of squares and not nrm2, because it has to be reduced; the
      // values here are order one and the test on it is relative
      auto gnrm = [&dd,nl](const double* x) {
        double s = 0.;
        for (int i=0; i<nl; i++) s += x[i]*x[i];
        dd.sum(&s, 1);
        return std::sqrt(s);
      };
      std::vector<double> nrm0(b);
      for (int j=0; j<b; j++) nrm0[j] = gnrm(W + std::size_t(j)*nl);
      // the whole block against the basis at once, twice
      for (int pass=0; pass<2 && m; pass++) {
        if (nl) gemm_tn(nl, m, b, V, W, c.data());
        else std::fill(c.begin(), c.begin()+std::size_t(m)*b, 0.);
        dd.sum(c.data(), m*b);
        if (nl) gemm_nn_sub(nl, m, b, V, c.data(), W);
      }
      for (int j=0; j<b; j++) {
        double* wj = W + std::size_t(j)*nl;
        for (int attempt=0; ; attempt++) {
          // classical Gram-Schmidt inside the block rather than modified:
          // j inner products in one reduction instead of j of them, and
          // two passes make the two the same to machine precision
          for (int pass=0; pass<2 && j; pass++) {
            if (nl) blas::gemv('T', nl, j, 1., W, nl, wj, 1, 0., c.data(), 1);
            else std::fill(c.begin(), c.begin()+j, 0.);
            dd.sum(c.data(), j);
            if (nl) blas::gemv('N', nl, j, -1., W, nl, c.data(), 1, 1., wj, 1);
          }
          const double nrm = gnrm(wj);
          if (nrm > 1e-10 * std::max(nrm0[j], 1.)) {
            if (nl) blas::scal(nl, 1./nrm, wj, 1);
            break;
          }
          if (attempt >= 2) return j;   // the Krylov space is exhausted
          // a refill drawn over the whole vector and kept only where it
          // belongs, so that the generator runs the same sequence on every
          // rank, and projected against the basis on its own
          for (int i=0; i<n; i++) {
            const double u = rng.uniform();
            if (i >= r0 && i < r0 + nl) wj[i-r0] = u;
          }
          nrm0[j] = gnrm(wj);
          for (int pass=0; pass<2 && m; pass++) {
            if (nl) blas::gemv('T', nl, m, 1., V, nl, wj, 1, 0., c.data(), 1);
            else std::fill(c.begin(), c.begin()+m, 0.);
            dd.sum(c.data(), m);
            if (nl) blas::gemv('N', nl, m, -1., V, nl, c.data(), 1, 1., wj, 1);
          }
        }
      }
      return b;
    }

    /* A smooth functional of a column, for pinning its sign and for
     * ordering columns a rotation has made equally wide: the first moment
     * of the column against its own index, centred so that a constant
     * drops out.  The obvious choice, the largest-magnitude entry, is not
     * usable for either: on a grid hundreds of entries sit within roundoff
     * of the maximum, so which one wins moves under a 1e-6 perturbation of
     * the eigenvector, and with it the Morton tree. */
    double index_moment(int n, const double* u) {
      const double c = 0.5 * double(n - 1);
      double s = 0.;
      for (int i=0; i<n; i++) s += (double(i) - c) * u[i];
      return s;
    }

    /* A sign flip is a reflection and changes no distance, but it changes
     * Morton codes, so leaving the gauge free makes runs irreproducible.
     * Pinned on the index moment where that is decisive, and on the
     * largest-magnitude entry (ties by smallest index) where it is not. */
    void pin_gauge(int n, double* u) {
      double scale = 0.;
      int best = 0;
      double bv = -1.;
      for (int i=0; i<n; i++) {
        const double a = std::abs(u[i]);
        scale += a;
        if (a > bv) { bv = a; best = i; }
      }
      const double m = index_moment(n, u);
      const bool flip = std::abs(m) > 1e-8 * scale * double(n)
        ? m < 0. : u[best] < 0.;
      if (flip)
        for (int i=0; i<n; i++) u[i] = -u[i];
    }

    /*
     * The k lowest nonzero eigenpairs of one component's normalized
     * Laplacian from a dense eigensolver: lam[j] is lambda_{j+2} and U's
     * column j the matching eigenvector.  n^2 doubles, so only for the
     * small components.
     */
    bool dense_eigs(const NormAdj& A, int k, std::vector<double>& lam,
                    std::vector<double>& U) {
      const int n = A.n;
      if (k >= n || k < 1) return false;
      std::vector<double> M(std::size_t(n)*n, 0.);
      for (int i=0; i<n; i++)
        for (int p=A.ptr[i]; p<A.ptr[i+1]; p++)
          M[std::size_t(i) + std::size_t(A.ind[p])*n] += 1.;
      for (int j=0; j<n; j++)
        for (int i=0; i<n; i++) {
          auto& m = M[std::size_t(i) + std::size_t(j)*n];
          m = A.isd[i] * m * A.isd[j] - 2. * A.w[i] * A.w[j];
        }
      std::vector<double> ev(n), Z(std::size_t(n)*k);
      int m = 0;
      auto info = blas::syevx('V', 'I', 'U', n, M.data(), n, 0., 0.,
                              n-k+1, n, 0., m, ev.data(), Z.data(), n);
      if (info || m < k) return false;
      lam.resize(k);
      U.resize(std::size_t(n)*k);
      for (int j=0; j<k; j++) {           // ev ascending, so backwards
        lam[j] = 1. - ev[k-1-j];
        auto u = U.data() + std::size_t(j)*n;
        std::copy(Z.data() + std::size_t(k-1-j)*n,
                  Z.data() + std::size_t(k-j)*n, u);
        pin_gauge(n, u);
      }
      return true;
    }

    /*
     * The same k eigenpairs by block Lanczos on N' at its largest
     * eigenvalues, with full reorthogonalization and a restart from the
     * Ritz block.  Not shift-invert, which wants the factorization being
     * built.  The block size is k+2: a square separator has lambda_2 =
     * lambda_3 exactly, and a single-vector method finds one copy of a
     * multiple eigenvalue.
     */
    bool lanczos_eigs(const NormAdj& A, int k, const SynthCoordOptions& o,
                      std::vector<double>& lam, std::vector<double>& U,
                      int& matvecs, double& resid, bool& conv,
                      const Dist& dd) {
      const int n = A.n, nl = dd.nloc, r0 = dd.r0;
      const int b = block_size(n, k);
      if (b < 1 || k >= n || k < 1 || k > b) return false;
      // the basis capped so that one front's eigensolve stays well under a
      // GB; four blocks is the least that makes a restart worth anything
      int mb = std::min(std::max(4, o.basis_blocks),
                        std::max(4, int(768e6 / (8. * double(n) * b))));
      mb = std::min(mb, std::max(2, n / b));
      const int maxcols = mb * b;
      // at least one, so that data() is a pointer even on a rank the split
      // left without rows; every call that would touch it is guarded
      const std::size_t L = std::size_t(std::max(nl, 1)), NB = std::size_t(nl)*b;
      std::vector<double> V(L*maxcols), W(L*b),
        T(std::size_t(maxcols)*maxcols), c(std::size_t(maxcols)*b),
        X(L*b), ev(maxcols), r(L*b),
        scr(std::size_t(n)*b), dot(b);
      Rng rng(0x5EED1234ull);
      for (int q=0; q<b; q++)        // drawn whole, kept in part
        for (int i=0; i<n; i++) {
          const double u = rng.uniform();
          if (i >= r0 && i < r0 + nl) W[std::size_t(q)*nl + i - r0] = u;
        }
      if (orth(W.data(), b, nullptr, 0, c, rng, dd) < b) return false;
      conv = false;
      resid = std::numeric_limits<double>::max();
      lam.assign(k, 0.);
      U.assign(std::size_t(n)*k, 0.);
      int jb = b;
      std::vector<double> rr(k);
      while (!conv && matvecs < o.maxit) {
        std::copy(W.begin(), W.begin()+NB, V.begin());
        std::fill(T.begin(), T.end(), 0.);
        jb = b;
        for (int j=0; j+1<mb; j++) {
          const double* Vj = V.data() + std::size_t(j)*b*nl;
          apply_block(A, dd, b, Vj, scr.data(), W.data(), dot);
          matvecs += b;
          // T(:, this block) = V^T N' V_j, the Rayleigh quotient itself:
          // block tridiagonal up to the reorthogonalization corrections,
          // which is why it is read off before they are applied
          if (nl)
            blas::gemm('T', 'N', jb, b, nl, 1., V.data(), nl, W.data(), nl,
                       0., c.data(), jb);
          else std::fill(c.begin(), c.begin()+std::size_t(jb)*b, 0.);
          dd.sum(c.data(), jb*b);
          for (int q=0; q<b; q++)
            for (int p=0; p<jb; p++)
              T[std::size_t(p) + std::size_t(j*b + q)*maxcols] =
                c[std::size_t(p) + std::size_t(q)*jb];
          if (orth(W.data(), b, V.data(), jb, c, rng, dd) < b) break;
          std::copy(W.begin(), W.begin()+NB,
                    V.begin()+std::size_t(jb)*nl);
          jb += b;
          if (jb + b > maxcols) break;
        }
        // T came out of a reduction, so this runs on identical bytes on
        // every rank and they all restart on the same step
        if (blas::syev('V', 'U', jb, T.data(), maxcols, ev.data()))
          return false;
        // ascending, so the wanted ones are the last b columns
        if (nl)
          blas::gemm('N', 'N', nl, b, jb, 1., V.data(), nl,
                     T.data() + std::size_t(jb-b)*maxcols, maxcols,
                     0., X.data(), nl);
        // the residuals from one block apply rather than k of them, and
        // directly: with a restart the bound off T's trailing block is not
        // tight
        apply_block(A, dd, b, X.data(), scr.data(), r.data(), dot);
        matvecs += b;
        for (int j=0; j<k; j++) {
          const double th = ev[jb-1-j];
          const double* x = X.data() + std::size_t(b-1-j)*nl;
          const double* y = r.data() + std::size_t(b-1-j)*nl;
          double s = 0.;
          for (int i=0; i<nl; i++) {
            const double e = y[i] - th * x[i];
            s += e * e;
          }
          rr[j] = s;
          lam[j] = 1. - th;
        }
        dd.sum(rr.data(), k);
        resid = 0.;
        for (int j=0; j<k; j++) resid = std::max(resid, std::sqrt(rr[j]));
        conv = resid < o.tol;
        if (!conv) {
          std::copy(X.begin(), X.begin()+NB, W.begin());
          if (orth(W.data(), b, nullptr, 0, c, rng, dd) < b) break;
        }
      }
      // the k eigenvectors whole on every rank: what follows them -- the
      // diffusion scaling, the rotation, the gauge, the packing -- is
      // O(n d^2) and better repeated than communicated
      double* mine = scr.data() + dd.off(k);
      for (int i=0; i<nl; i++)
        for (int j=0; j<k; j++)
          mine[std::size_t(i)*k + j] = X[std::size_t(b-1-j)*nl + i];
      dd.gather(scr.data(), k);
      for (int j=0; j<k; j++) {
        double* u = U.data() + std::size_t(j)*n;
        for (int i=0; i<n; i++) u[i] = scr[std::size_t(i)*k + j];
        pin_gauge(n, u);
      }
      return true;
    }

    /*
     * Inside a group of equal eigenvalues any orthonormal basis is as good
     * as any other, so the eigensolver's choice is arbitrary -- and on a
     * structured separator the degenerate groups are exactly the ones that
     * carry the geometry: a square plane has lambda_2 = lambda_3 and a cube
     * lambda_2 = lambda_3 = lambda_4 (measured: 40x40 both 1.601e-03, 16^3
     * all three 6.977e-03).  Distances do not care, but the Morton tree
     * does -- it splits on the coordinate axes, so a cloud handed over at
     * 45 degrees gets boxes lying diagonally across the mesh, cutting more
     * couplings than the axis-aligned ones G1 would have given.
     *
     * The basis is picked the way independent components are: a rotation of
     * two independent sources is closer to a Gaussian than either, so the
     * factors are the directions furthest from Gaussian.  Here that means
     * the *least* spiky axes, not the most.  A graph Laplacian on a bounded
     * domain is a Neumann operator and its eigenfunctions pile up at the
     * extremes, so each coordinate's marginal is arcsine -- platykurtic,
     * the opposite of the sparse loadings varimax was built for.  With
     * sum over axes of var(p^2) as the measure (sampled arcsine, unit
     * variance): the aligned basis gives 0.250, the one at 45 degrees
     * 0.625, a Gaussian of the same variance 1.000.  So maximizing it, as
     * varimax does, lands exactly on the 45-degree basis -- the worst one
     * for an axis-aligned tree -- and minimizing it recovers the mesh axes.
     *
     * It is a rotation inside one eigenvalue, so it changes no distance and
     * no eigenvalue; it only decides what the tree splits on.  Jacobi
     * sweeps in a fixed order with a fixed cap, so the answer is the same
     * every run.
     */
    void align_axes(int n, double* P, int p, int ld) {
      if (p < 2 || n < 2) return;
      // the criterion for one pair, which is all a pairwise rotation
      // changes: the spread of the squared coordinates along each axis
      auto crit = [n](const double* x, const double* y) {
        double s4 = 0., s2 = 0., t4 = 0., t2 = 0.;
        for (int i=0; i<n; i++) {
          const double a = x[i]*x[i], b = y[i]*y[i];
          s4 += a*a; s2 += a; t4 += b*b; t2 += b;
        }
        return s4/n - (s2/n)*(s2/n) + t4/n - (t2/n)*(t2/n);
      };
      std::vector<double> bx(n), by(n);
      for (int sweep=0; sweep<40; sweep++) {
        double moved = 0.;
        for (int a=0; a<p; a++)
          for (int b=a+1; b<p; b++) {
            double* x = P + std::size_t(a)*ld;
            double* y = P + std::size_t(b)*ld;
            double sa = 0., sb = 0., sc = 0., sd = 0.;
            for (int i=0; i<n; i++) {
              const double u = x[i]*x[i] - y[i]*y[i], v = 2.*x[i]*y[i];
              sa += u;
              sb += v;
              sc += u*u - v*v;
              sd += 2.*u*v;
            }
            const double num = sd - 2.*sa*sb/n;
            const double den = sc - (sa*sa - sb*sb)/n;
            if (std::abs(num) + std::abs(den) < 1e-300) continue;
            // the criterion is const + R cos(4 theta - delta), so its
            // stationary points are a quarter turn apart; both are tried
            // and the smaller one kept, rather than trusting the angle
            // formula to name the one that is wanted
            const double th0 = 0.25 * std::atan2(num, den);
            double best = crit(x, y), bth = 0.;
            for (int q=0; q<2; q++) {
              const double th = th0 + q * 0.25 * M_PI;
              const double ct = std::cos(th), stt = std::sin(th);
              for (int i=0; i<n; i++) {
                bx[i] =  ct*x[i] + stt*y[i];
                by[i] = -stt*x[i] + ct*y[i];
              }
              const double c = crit(bx.data(), by.data());
              if (c < best * (1. - 1e-12)) { best = c; bth = th; }
            }
            if (bth == 0.) continue;
            const double ct = std::cos(bth), stt = std::sin(bth);
            for (int i=0; i<n; i++) {
              const double xi = x[i], yi = y[i];
              x[i] =  ct*xi + stt*yi;
              y[i] = -stt*xi + ct*yi;
            }
            moved += std::abs(bth);
          }
        if (moved < 1e-10) break;
      }
    }

    /* After a rotation the group's columns are no longer in any particular
     * order, so put them back in one: widest first, and where two are
     * equally wide -- which a square separator makes exact, since its two
     * axes are interchangeable -- by the larger index moment, which on a
     * grid separates the fast index from the slow one by a factor of its
     * side length and so survives roundoff. */
    void canonical_order(int n, double* P, int p, int ld) {
      if (p < 2) return;
      std::vector<double> var(p), mom(p);
      std::vector<int> ord(p);
      for (int j=0; j<p; j++) {
        const double* x = P + std::size_t(j)*ld;
        double s = 0., s2 = 0.;
        for (int i=0; i<n; i++) { s += x[i]; s2 += x[i]*x[i]; }
        var[j] = s2/n - (s/n)*(s/n);
        mom[j] = std::abs(index_moment(n, x));
      }
      double vmax = 0.;
      for (int j=0; j<p; j++) vmax = std::max(vmax, var[j]);
      std::iota(ord.begin(), ord.end(), 0);
      std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (std::abs(var[a] - var[b]) > 1e-8 * vmax) return var[a] > var[b];
        return mom[a] > mom[b];
      });
      std::vector<double> tmp(std::size_t(n)*p);
      for (int j=0; j<p; j++)
        std::copy(P + std::size_t(ord[j])*ld,
                  P + std::size_t(ord[j])*ld + n,
                  tmp.data() + std::size_t(j)*n);
      for (int j=0; j<p; j++)
        std::copy(tmp.data() + std::size_t(j)*n,
                  tmp.data() + std::size_t(j+1)*n, P + std::size_t(j)*ld);
    }

    /*
     * Per axis, each coordinate replaced by its rank with tied values
     * sharing their average rank, the axis then scaled by its number of
     * distinct values so that the aspect ratio survives -- plain ranking
     * normalizes every axis to the same length and would turn a 160 x 80
     * separator into a square.
     *
     * Ties must average.  On a product graph an eigenvector is a function
     * of one factor only and takes m1 distinct values of multiplicity m2;
     * distinct ranks would spread points that differ only in the other
     * factor along this axis, and would make the result depend on the
     * sort's tie breaking.  With average ranks the transform inverts the
     * cosine warp a graph Laplacian puts on a structured axis exactly.
     */
    void rank_transform(int n, int d, const double* p, double* q) {
      std::vector<int> ord(n);
      for (int k=0; k<d; k++) {
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
          return p[std::size_t(d)*a + k] < p[std::size_t(d)*b + k]; });
        int distinct = 0;
        for (int i=0; i<n; ) {
          int j = i;
          while (j < n && p[std::size_t(d)*ord[j] + k] ==
                 p[std::size_t(d)*ord[i] + k]) j++;
          const double rk = 0.5 * double(i + j - 1);
          for (int t=i; t<j; t++) q[std::size_t(d)*ord[t] + k] = rk;
          distinct++;
          i = j;
        }
        const double s = n > 1 ? double(distinct) / double(n-1) : 0.;
        for (int i=0; i<n; i++) q[std::size_t(d)*i + k] *= s;
      }
    }

    /* The longest axis scaled to 1, which changes no admissibility
     * decision -- the Morton tree and the near/far test are both scale
     * invariant -- and puts the raw embedding and the ranked one on one
     * scale, so that blending them means something. */
    void unit_scale(int n, int d, double* p) {
      double ext = 0.;
      for (int k=0; k<d; k++) {
        double lo = std::numeric_limits<double>::max(), hi = -lo;
        for (int i=0; i<n; i++) {
          lo = std::min(lo, p[std::size_t(d)*i + k]);
          hi = std::max(hi, p[std::size_t(d)*i + k]);
        }
        ext = std::max(ext, hi - lo);
      }
      if (ext > 0.)
        for (std::size_t i=0; i<std::size_t(d)*n; i++) p[i] /= ext;
    }

  } // end anonymous namespace


  /*
   * The graph Front::front_edges builds has the separator's own couplings
   * and the paths of length two through the interior this front has already
   * eliminated, but not the children's contribution blocks: including those
   * whole would make the root front's graph complete, which is why they are
   * carried separately as cliques.  On a structured grid the length-two
   * paths are enough and the graph comes out connected -- 255 of 255 fronts
   * at Poisson 200^3, and at worst 4 components at 100^3 under METIS.  On an
   * unstructured mesh they are not: a ParMETIS separator need not be
   * connected in A at all, and 74 to 88 percent of the fronts of MFEM's
   * escher tet meshes came apart, up to 424 components with tens of
   * thousands of points outside the biggest one.
   *
   * Disconnection is not merely coarse here, it is fatal, and by a route
   * worth spelling out.  Step 3 of the embedding packs c components into a
   * grid of ceil(c^(1/d)) unit boxes a side, spaced 2 apart.  With 424
   * components in 3 dimensions that is an 8-box grid spanning 14 units,
   * inside which the biggest component -- 98 percent of the points -- gets
   * one unit box, a 2744th of the volume, and 423 near-empty boxes get the
   * rest.  ButterflyPACK then cannot subdivide that spike: the tree comes
   * out shallow, a leaf keeps thousands of points, and the device QRCP asks
   * for more shared memory than an A100 has (20 bytes a column against a
   * 164 KB cap, so about 8300 columns) and throws "box too large for shared
   * memory".  Every G3 arm on every MFEM mesh aborted there.
   *
   * So use the cliques -- which are exactly the contribution blocks -- but
   * only to repair connectivity: one edge for each pair of components a
   * clique merges, at most c-1 in all.  Every edge added is a real coupling,
   * since a clique's members are mutually coupled in the front matrix, and
   * none is invented.  The cost is the edge count, and it is nothing: +0.41
   * percent on the worst MFEM arm, +1.15 percent on the worst single front,
   * against the ~2700 matvecs that each already walk every edge.
   *
   * Returns the number of edges added, which is the number of components
   * joined.  Collective-safe: it reads only g, and the caller is
   * responsible for g.cliques being the same on every rank of the front.
   */
  // Both directions of each new edge into the CSR, rows kept sorted.
  int splice_edges(FrontGraph& g, const std::vector<std::pair<int,int>>& add) {
    if (add.empty()) return 0;
    const int n = g.n;
    std::vector<int> ptr(n+1, 0);
    for (int i=0; i<n; i++) ptr[i+1] = g.ptr[i+1] - g.ptr[i];
    for (const auto& p : add) { ptr[p.first+1]++; ptr[p.second+1]++; }
    for (int i=0; i<n; i++) ptr[i+1] += ptr[i];
    std::vector<int> ind(ptr[n]), at(ptr.begin(), ptr.end()-1);
    for (int i=0; i<n; i++)
      for (int k=g.ptr[i]; k<g.ptr[i+1]; k++) ind[at[i]++] = g.ind[k];
    std::vector<char> touched(n, 0);
    for (const auto& p : add) {
      ind[at[p.first]++] = p.second;
      ind[at[p.second]++] = p.first;
      touched[p.first] = touched[p.second] = 1;
      // g.cross counts the undirected separator-to-update edges once
      if ((p.first < g.dsep) != (p.second < g.dsep)) g.cross++;
    }
    // every other row is already sorted, and only a handful got anything
    for (int i=0; i<n; i++)
      if (touched[i]) std::sort(ind.begin()+ptr[i], ind.begin()+ptr[i+1]);
    g.ptr.swap(ptr);
    g.ind.swap(ind);
    return int(add.size());
  }

  int connect_components(FrontGraph& g, JoinInfo* info, bool detail) {
    const int n = g.n;
    if (n <= 1 || g.cliques.empty()) return 0;
    std::vector<int> par(n);
    std::iota(par.begin(), par.end(), 0);
    auto root = [&par](int i) {
      while (par[i] != i) { par[i] = par[par[i]]; i = par[i]; }
      return i;
    };
    auto join = [&](int a, int b) {        // true when it merged two of them
      a = root(a); b = root(b);
      if (a == b) return false;
      par[std::max(a,b)] = std::min(a,b);
      return true;
    };
    for (int i=0; i<n; i++)
      for (int k=g.ptr[i]; k<g.ptr[i+1]; k++) join(i, g.ind[k]);
    // What the join has to work with, before it adds anything.  Costs one
    // pass over the nodes, and the per-pair part one more over the cliques
    // -- the same order as the join loop below -- and only when a caller
    // asked and the components are few enough to index a small matrix.
    if (info) {
      std::vector<int> lab(n, -1);
      int c = 0;
      for (int i=0; i<n; i++) {
        const int r = root(i);
        if (lab[r] < 0) lab[r] = c++;
        lab[i] = lab[r];
      }
      info->comps = c;
      std::vector<int> cnt(c, 0);
      for (int i=0; i<n; i++) cnt[lab[i]]++;
      info->biggest = cnt.empty() ? 0 : *std::max_element(cnt.begin(), cnt.end());
      for (int v : cnt)
        info->hist[v <= 1 ? 0 : (v <= 4 ? 1 : (v <= 64 ? 2 : 3))]++;
      info->label.swap(lab);
      info->detailed = (detail && c > 1 && c <= kJoinDetailComps);
      if (info->detailed) {
        info->comp_size.assign(cnt.begin(), cnt.end());
        std::sort(info->comp_size.begin(), info->comp_size.end(),
                  std::greater<int>());
        std::vector<int> m(std::size_t(c)*c, 0), in_cq(c, 0);
        for (const auto& cq : g.cliques) {
          std::fill(in_cq.begin(), in_cq.end(), 0);
          for (int v : cq) if (v >= 0 && v < n) in_cq[info->label[v]]++;
          int present = 0;
          for (int j=0; j<c; j++) if (in_cq[j]) present++;
          if (present < 2) continue;
          info->spanning_cliques++;
          info->max_clique = std::max(info->max_clique, int(cq.size()));
          for (int x=0; x<c; x++)
            if (in_cq[x])
              for (int y=x+1; y<c; y++)
                if (in_cq[y])
                  m[std::size_t(x)*c + y] += std::min(in_cq[x], in_cq[y]);
        }
        for (int x=0; x<c; x++)
          for (int y=x+1; y<c; y++)
            if (m[std::size_t(x)*c + y])
              info->avail.push_back({x, y, m[std::size_t(x)*c + y]});
      }
    }
    // One edge per merge, from the clique's first member to the first
    // member it finds in each component it has not reached yet.  Both the
    // cliques and the members inside them are in index order, so which
    // edges these are does not depend on anything but the graph -- every
    // rank of the front gets the same ones, which it must, because
    // coordinates differing in the last bit give different Morton trees.
    std::vector<std::pair<int,int>> add;
    for (const auto& cq : g.cliques) {
      if (cq.size() < 2) continue;
      const int a = cq[0];
      if (a < 0 || a >= n) continue;
      for (std::size_t j=1; j<cq.size(); j++) {
        const int b = cq[j];
        if (b >= 0 && b < n && join(a, b)) add.emplace_back(a, b);
      }
    }
    return splice_edges(g, add);
  }


  int synthetic_coordinates(const FrontGraph& g, const SynthCoordOptions& o,
                            std::vector<double>& points, SynthCoordStats& st
#if defined(STRUMPACK_USE_MPI)
                            , const MPIComm* comm
#endif
                            ) {
#if defined(STRUMPACK_USE_MPI)
    const MPIComm* cm = comm;
#else
    const void* cm = nullptr;
#endif
    const int n = g.n, d = o.dim;
    const double t0 = wall();
    st = SynthCoordStats();
    st.n = n;
    st.lambda.assign(d+1, 0.);
    points.assign(std::size_t(d) * std::size_t(std::max(n, 0)), 0.);
    if (n <= 0 || d <= 0) return 0;

    // 1. The components, before anything else.  With c of them the
    // Laplacian has eigenvalue 0 with multiplicity exactly c, the low
    // eigenvectors span their indicator functions rather than any smooth
    // mode, every component collapses onto one point and the 1/sqrt(lambda)
    // scaling divides by zero.  Disconnection is routine here, because the
    // update set is defined by coupling to the separator and not to itself.
    std::vector<int> par(n);
    std::iota(par.begin(), par.end(), 0);
    auto root = [&par](int i) {
      while (par[i] != i) { par[i] = par[par[i]]; i = par[i]; }
      return i;
    };
    auto join = [&](int a, int b) {
      a = root(a); b = root(b);
      if (a != b) par[std::max(a,b)] = std::min(a,b);
    };
    for (int i=0; i<n; i++)
      for (int k=g.ptr[i]; k<g.ptr[i+1]; k++) join(i, g.ind[k]);
    // labelled by first appearance in index order, so the labels do not
    // depend on the order the unions happened in
    std::vector<int> lab(n, -1), comp(n);
    int nc = 0;
    for (int i=0; i<n; i++) {
      const int rr = root(i);
      if (lab[rr] < 0) lab[rr] = nc++;
      comp[i] = lab[rr];
    }
    st.comps = nc;
    std::vector<std::vector<int>> member(nc);
    for (int i=0; i<n; i++) member[comp[i]].push_back(i);
    // Step 3 will put the components in boxes of their own, which says
    // they are mutually admissible.  A child's contribution block reaching
    // across two of them says otherwise, so count that and say so: it is
    // the one way this embedding can be optimistic rather than merely
    // coarse, and optimism here is silent accuracy loss.
    {
      std::vector<char> seen(nc, 0);
      for (auto& cq : g.cliques) {
        int spans = 0;
        for (auto v : cq)
          if (!seen[comp[v]]) { seen[comp[v]] = 1; spans++; }
        for (auto v : cq) seen[comp[v]] = 0;
        st.cb_spans = std::max(st.cb_spans, spans);
      }
    }

    // 2. Each component embedded on its own graph.
    std::vector<int> pos(n, -1);
    std::vector<std::vector<double>> cloud(nc);
    const int kw = d + 1;    // lambda_2 .. lambda_{d+2}: d of them, plus the
                             // one the degeneracy guard needs
    int big = 0;
    for (int ci=0; ci<nc; ci++)
      big = std::max(big, int(member[ci].size()));
    st.big_comp = big;
    for (int ci=0; ci<nc; ci++) {
      const auto& mem = member[ci];
      const int m = int(mem.size());
      cloud[ci].assign(std::size_t(d)*m, 0.);
      // a component with no room for d coordinates is one point: its
      // degrees of freedom are all mutually coupled anyway
      if (m <= d + 1) continue;
      for (int i=0; i<m; i++) pos[mem[i]] = i;
      NormAdj A;
      A.n = m;
      A.ptr.assign(m+1, 0);
      A.ind.clear();
      for (int i=0; i<m; i++) {
        const int gi = mem[i];
        for (int k=g.ptr[gi]; k<g.ptr[gi+1]; k++)
          A.ind.push_back(pos[g.ind[k]]);
        A.ptr[i+1] = int(A.ind.size());
      }
      A.finish();
      std::vector<double> lam, U;
      bool ok = false, conv = true;
      double res = 0.;
      const int k = std::min(kw, m-1);
      // the small components redundantly on every rank: identical input,
      // identical output, and no collective to keep in step with the big
      // one's.  A reduction costs tens of microseconds whatever it carries,
      // which is more than a whole block step of a small component.
      if (m <= o.dense_n) ok = dense_eigs(A, k, lam, U);
      if (!ok) {
        /*
         * Spread a component's eigensolve over the ranks of a front only when it
         * is bigger than this.  Low on purpose: distributing is a wall-clock win
         * at every size measured, because the components that cost the most to
         * embed sit in the near-root fronts, which are exactly the fronts on the
         * critical path.  Measured on 64 ranks, 2026-11-05, as the factorization's
         * own wall time (`factor time`, not the per-op table's `total` column,
         * which is a sum over ranks and goes *up* when a serial computation
         * becomes a collective -- idle ranks start waiting in it):
         *
         *   200^3  69.85 -> 48.80 s   (-30%)   the 39 biggest components
         *   100^3  19.09 -> 14.81 s   (-22%)   GEOMETRIC, all 31 components
         *   100^3  17.32 -> 14.30 s   (-17%)   METIS
         *
         * A gate at 20000, which stops every component at 100^3/64 from
         * distributing (the largest there is 15000), gives that back: 20.31 s
         * against 14.99 s for the same arm in the same position of two otherwise
         * identical jobs.  Hence 4*dense_n, which distributes nearly everything
         * the dense path does not already take.
         */
        Dist dd(m > 4*o.dense_n ? cm : nullptr, m, block_size(m, k));
        if (m == big) st.ranks = dd.P;
        ok = lanczos_eigs(A, k, o, lam, U, st.matvecs, res, conv, dd);
        st.resid = std::max(st.resid, res);
        st.converged = st.converged && conv;
      }
      for (int i=0; i<m; i++) pos[mem[i]] = -1;
      if (!ok) continue;              // left as one point
      if (m == big)
        for (int j=0; j<std::min(k, d+1); j++) st.lambda[j] = lam[j];
      // the diffusion scaling: 1/sqrt(d_i) turns a normalized-Laplacian
      // eigenvector back into the random-walk one, whose level sets are the
      // smooth parameterization, and 1/sqrt(lambda_k) makes the squared
      // distance the first d terms of commute time -- small where many
      // short paths couple two sets, which is where their block has high
      // rank, and large where the graph pinches, which is where it
      // compresses.  It also restores the aspect ratio: on a 40 x 20 plane
      // the long axis has a four times smaller eigenvalue, so 1/sqrt gives
      // it twice the extent (measured 1.2684 against 0.6384).
      const int dd = std::min(d, k);
      std::vector<double> P(std::size_t(m)*dd);
      for (int j=0; j<dd; j++) {
        const double s = 1. / std::sqrt(std::max(lam[j], 1e-14));
        const double* u = U.data() + std::size_t(j)*m;
        double* p = P.data() + std::size_t(j)*m;
        for (int i=0; i<m; i++) p[i] = u[i] * A.isd[i] * s;
      }
      // each run of (nearly) equal eigenvalues rotated into the basis a
      // Morton tree can use.  Only inside a run: columns with different
      // eigenvalues have different extents, which is information, and
      // mixing them would throw the aspect ratio away.
      for (int j0=0; j0<dd; ) {
        int j1 = j0 + 1;
        while (j1 < dd &&
               lam[j1] - lam[j1-1] <= 1e-2 * std::max(lam[j1-1], 1e-30)) j1++;
        if (j1 - j0 > 1) {
          align_axes(m, P.data() + std::size_t(j0)*m, j1-j0, m);
          canonical_order(m, P.data() + std::size_t(j0)*m, j1-j0, m);
        }
        j0 = j1;
      }
      for (int j=0; j<dd; j++) {
        double* p = P.data() + std::size_t(j)*m;
        pin_gauge(m, p);
        for (int i=0; i<m; i++) cloud[ci][std::size_t(d)*i + j] = p[i];
      }
      // A degenerate cluster that straddles the cut leaves an arbitrary
      // slice of a degenerate eigenspace in the embedding, and no rotation
      // repairs that: the part that was dropped is gone.  Degeneracy
      // entirely inside the retained block is harmless -- a square
      // separator has lambda_2 = lambda_3 exactly, which is why the test is
      // on lambda_{d+2} against lambda_{d+1} and not on lambda_{d+1}
      // against lambda_d.
      //
      // 5 percent, not something tighter: on a 40 x 20 plane the (0,1) and
      // (2,0) modes are degenerate in the continuum and the boundary
      // degrees split them by only 1.3 percent (6.475e-03 against
      // 6.557e-03), so a 1 per mille test would stay silent on exactly the
      // case it exists for -- d = 2 cutting that pair in half.
      if (k > d && lam[d] - lam[d-1] <= 5e-2 * std::max(lam[d-1], 1e-30))
        st.degenerate = true;
    }

    // 3. One component is the common case and keeps its coordinates as they
    // are.  Several are packed into separate boxes, which asserts that they
    // are mutually admissible -- with the filled graph that is a true
    // statement about the front's matrix, since no path through the
    // separator or through any child's contribution block means the only
    // coupling runs through degrees of freedom already eliminated.
    //
    // A component of at most d+1 points has no embedding of its own -- step
    // 2 leaves its cloud at the origin -- so a box of its own buys nothing
    // and costs the whole cloud.  The box grid is ceil(c^(1/d)) boxes a
    // side spaced 2 apart, so its extent is 2*side-1 whatever the boxes
    // hold: one stray point beside a 14022-point component makes the
    // bounding box 3 x 1 x 1 and leaves the real cloud a third of it, and
    // 423 strays make it 15 x 15 x 13 and leave the cloud a 2925th.  The
    // tree subdivides the bounding box, so that dilution is paid in levels
    // -- one for the first case, four for the second, and four is more than
    // the depth heuristic will spend, which is how a leaf ends up with
    // thousands of points.  Measured on MFEM escher ex1p o1: the fronts
    // carrying one stray cost 3.69 s against 2.33 s for the same sizes
    // without one, at 156 rank against 143.
    //
    // So they are absorbed instead: placed along the diagonal of the
    // largest component's own box, at distinct positions, which costs the
    // geometry nothing and asks the tree for nothing.  Each one is a
    // degree-zero row -- every off-diagonal entry exactly zero -- so a leaf
    // that treats it as near field holds one all-zero row, which is the
    // pessimistic direction and the safe one.  A box of its own makes the
    // opposite claim, that it is admissible from everything, which is true
    // here but is the direction that loses accuracy silently when it is
    // not.
    std::vector<int> major, minor;
    for (int ci=0; ci<nc; ci++)
      (int(member[ci].size()) > d + 1 ? major : minor).push_back(ci);
    // nothing to absorb them into: lay every component out as before
    if (major.empty()) major.swap(minor);
    const int nmaj = int(major.size());
    for (int ci : minor) st.absorbed += int(member[ci].size());

    if (nc == 1) points = std::move(cloud[0]);   // much the commonest case
    else if (nmaj == 1) {
      // the one real component keeps its coordinates exactly as the
      // single-component case would have left them -- unscaled, where the
      // box layout below would have stretched each axis to fill its box
      const auto& mem = member[major[0]];
      const auto& p = cloud[major[0]];
      for (std::size_t i=0; i<mem.size(); i++)
        for (int k=0; k<d; k++)
          points[std::size_t(d)*mem[i] + k] = p[std::size_t(d)*i + k];
    } else {
      std::vector<int> ord(major);
      std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (member[a].size() != member[b].size())
          return member[a].size() > member[b].size();
        return member[a][0] < member[b][0];
      });
      const int side = std::max(1, int(std::ceil(std::pow(double(nmaj), 1./d))));
      for (int oi=0; oi<nmaj; oi++) {
        const int ci = ord[oi];
        const auto& mem = member[ci];
        const int m = int(mem.size());
        auto& p = cloud[ci];
        for (int k=0; k<d; k++) {        // each cloud into its own unit box
          double lo = std::numeric_limits<double>::max(), hi = -lo;
          for (int i=0; i<m; i++) {
            lo = std::min(lo, p[std::size_t(d)*i + k]);
            hi = std::max(hi, p[std::size_t(d)*i + k]);
          }
          const double sc = hi > lo ? 1. / (hi - lo) : 0.;
          int cell = oi;
          for (int q=0; q<k; q++) cell /= side;
          cell %= side;
          // spacing 2: the gap between two boxes is at least as wide as a
          // box, so the Morton tree sees them as far apart
          const double off = 2. * double(cell);
          for (int i=0; i<m; i++) {
            auto& v = p[std::size_t(d)*i + k];
            v = off + (hi > lo ? (v - lo) * sc : 0.5);
          }
        }
        for (int i=0; i<m; i++)
          for (int k=0; k<d; k++)
            points[std::size_t(d)*mem[i] + k] = p[std::size_t(d)*i + k];
      }
    }
    // The strays, on the diagonal of the largest component's box, which is
    // whatever the branch above wrote: [0,1]^d when the boxes were laid out,
    // the raw extent when the one component kept its coordinates.  t is
    // strictly inside, so no stray lands on a face of the box.
    if (st.absorbed > 0) {
      const int bigc = (nmaj == 1) ? major[0]
        : *std::max_element(major.begin(), major.end(), [&](int a, int b) {
            return member[a].size() < member[b].size(); });
      std::vector<double> lo(d, std::numeric_limits<double>::max()), hi(d, 0.);
      for (int k=0; k<d; k++) hi[k] = -lo[k];
      for (auto i : member[bigc])
        for (int k=0; k<d; k++) {
          const double v = points[std::size_t(d)*i + k];
          lo[k] = std::min(lo[k], v);
          hi[k] = std::max(hi[k], v);
        }
      int j = 0;
      for (int ci : minor)
        for (auto i : member[ci]) {
          const double tt = (double(j++) + 0.5) / double(st.absorbed);
          for (int k=0; k<d; k++)
            points[std::size_t(d)*i + k] = lo[k] + (hi[k] - lo[k]) * tt;
        }
    }

    // 4. The optional per-axis rank transform, blended in.  It undoes the
    // cosine warp a graph Laplacian puts on a structured axis exactly, but
    // on an irregular mesh it is histogram equalization and throws away
    // density, which is real information: it stretches a refined patch
    // until it occupies a share of the axis proportional to its vertex
    // count rather than its extent, so two strongly coupled clusters inside
    // that patch look admissible.  That error is silent accuracy loss while
    // the opposite error only costs rank growth, so this is damped rather
    // than switched, and off by default.
    if (o.alpha > 0.) {
      unit_scale(n, d, points.data());
      std::vector<double> q(std::size_t(d)*n);
      rank_transform(n, d, points.data(), q.data());
      unit_scale(n, d, q.data());
      const double a = std::min(1., o.alpha);
      for (std::size_t i=0; i<std::size_t(d)*n; i++)
        points[i] = (1. - a) * points[i] + a * q[i];
    }
    st.time = wall() - t0;
    return d;
  }


  int widen_join(FrontGraph& g, const std::vector<int>& label, int k_each) {
    const int n = g.n;
    if (n <= 1 || k_each <= 0 || int(label.size()) != n || g.cliques.empty())
      return 0;
    int c = 0;
    for (int v : label) c = std::max(c, v + 1);
    // the per-pair bookkeeping is c^2, so the same cap the diagnostic uses:
    // a front in hundreds of pieces is past what widening a bridge fixes
    if (c < 2 || c > kJoinDetailComps) return 0;
    std::vector<int> taken(std::size_t(c)*c, 0);
    std::vector<std::vector<int>> bucket(c);
    std::vector<std::pair<int,int>> add;
    for (const auto& cq : g.cliques) {
      for (auto& b : bucket) b.clear();
      for (int v : cq) if (v >= 0 && v < n) bucket[label[v]].push_back(v);
      for (int x=0; x<c; x++) {
        if (bucket[x].empty()) continue;
        for (int y=x+1; y<c; y++) {
          if (bucket[y].empty()) continue;
          const int sx = int(bucket[x].size()), sy = int(bucket[y].size());
          int& t = taken[std::size_t(x)*c + y];
          const int k = std::min(k_each - t, std::min(sx, sy));
          for (int i=0; i<k; i++) {
            const int a = bucket[x][i % sx], b = bucket[y][i % sy];
            add.emplace_back(std::min(a, b), std::max(a, b));
          }
          if (k > 0) t += k;
        }
      }
    }
    if (add.empty()) return 0;
    std::sort(add.begin(), add.end());
    add.erase(std::unique(add.begin(), add.end()), add.end());
    std::vector<std::pair<int,int>> fresh;      // only the ones not there yet
    fresh.reserve(add.size());
    for (const auto& pr : add)
      if (!std::binary_search(g.ind.begin() + g.ptr[pr.first],
                              g.ind.begin() + g.ptr[pr.first+1], pr.second))
        fresh.push_back(pr);
    return splice_edges(g, fresh);
  }

  double embedding_spearman(const FrontGraph& g, const double* points, int dim,
                            int sources, int pairs, EmbedProfile* prof) {
    const int n = g.n;
    if (n < 4 || sources < 1 || pairs < 4 || dim < 1) return 2.;
    std::vector<int> dist(n), q;
    std::vector<double> gd, ed;
    gd.reserve(pairs);
    ed.reserve(pairs);
    const int per = std::max(1, pairs / sources);
    for (int s=0; s<sources; s++) {
      const int src = int((std::int64_t(s) * n) / sources);
      std::fill(dist.begin(), dist.end(), -1);
      q.clear();
      q.push_back(src);
      dist[src] = 0;
      for (std::size_t h=0; h<q.size(); h++) {
        const int v = q[h], dv = dist[v];
        for (int k=g.ptr[v]; k<g.ptr[v+1]; k++)
          if (dist[g.ind[k]] < 0) {
            dist[g.ind[k]] = dv + 1;
            q.push_back(g.ind[k]);
          }
      }
      // targets at a stride, so the sample is the same on every run
      const int stride = std::max(1, n / per);
      for (int t=0; t<n && int(gd.size()) < pairs; t+=stride) {
        if (dist[t] <= 0) continue;
        double s2 = 0.;
        for (int k=0; k<dim; k++) {
          const double e = points[std::size_t(dim)*t + k] -
            points[std::size_t(dim)*src + k];
          s2 += e * e;
        }
        gd.push_back(double(dist[t]));
        ed.push_back(std::sqrt(s2));
      }
    }
    const int m = int(gd.size());
    if (m < 4) return 2.;
    // The scale half of the diagnostic: mean embedded distance per hop,
    // and the log-log slope through it.  Same pairs the correlation below
    // uses, so the two numbers are two readings of one sample.
    if (prof) {
      int hmax = 0;
      for (int i=0; i<m; i++) hmax = std::max(hmax, int(gd[i]));
      std::vector<int> cnt(hmax+1, 0);
      std::vector<double> s1(hmax+1, 0.), s2(hmax+1, 0.);
      for (int i=0; i<m; i++) {
        const int h = int(gd[i]);
        cnt[h]++;
        s1[h] += ed[i];
        s2[h] += ed[i] * ed[i];
      }
      for (int h=1; h<=hmax; h++) {
        if (cnt[h] < 4) continue;          // a bin of three says nothing
        const double mu = s1[h] / cnt[h];
        prof->hops.push_back(h);
        prof->count.push_back(cnt[h]);
        prof->mean.push_back(mu);
        prof->sd.push_back(std::sqrt(std::max(0., s2[h]/cnt[h] - mu*mu)));
      }
      // log(mean) on log(hops), weighted by bin population, over the whole
      // range and then over the far half
      auto fit = [&prof](int from, double* r2) {
        double sw=0., sx=0., sy=0., sxx=0., sxy=0., syy=0.;
        for (std::size_t b=0; b<prof->hops.size(); b++) {
          if (prof->hops[b] < from || prof->mean[b] <= 0.) continue;
          const double w = prof->count[b], x = std::log(double(prof->hops[b])),
            y = std::log(prof->mean[b]);
          sw += w; sx += w*x; sy += w*y;
          sxx += w*x*x; sxy += w*x*y; syy += w*y*y;
        }
        if (sw <= 0.) return 0.;
        const double vxx = sxx - sx*sx/sw, vxy = sxy - sx*sy/sw,
          vyy = syy - sy*sy/sw;
        if (vxx <= 0.) return 0.;
        if (r2) *r2 = (vyy > 0.) ? (vxy*vxy) / (vxx*vyy) : 0.;
        return vxy / vxx;
      };
      prof->slope = fit(1, &prof->r2);
      prof->far_slope = fit(std::max(1, hmax/2), nullptr);
    }
    // Spearman: Pearson over average ranks
    auto ranks = [](std::vector<double>& v) {
      std::vector<int> ord(v.size());
      std::iota(ord.begin(), ord.end(), 0);
      std::stable_sort(ord.begin(), ord.end(),
                       [&](int a, int b) { return v[a] < v[b]; });
      std::vector<double> r(v.size());
      for (std::size_t i=0; i<ord.size(); ) {
        std::size_t j = i;
        while (j < ord.size() && v[ord[j]] == v[ord[i]]) j++;
        const double rk = 0.5 * double(i + j - 1);
        for (std::size_t t=i; t<j; t++) r[ord[t]] = rk;
        i = j;
      }
      return r;
    };
    auto ra = ranks(gd), rb = ranks(ed);
    double ma = 0., mb = 0.;
    for (int i=0; i<m; i++) { ma += ra[i]; mb += rb[i]; }
    ma /= m;
    mb /= m;
    double sab = 0., saa = 0., sbb = 0.;
    for (int i=0; i<m; i++) {
      const double a = ra[i] - ma, b = rb[i] - mb;
      sab += a*b;
      saa += a*a;
      sbb += b*b;
    }
    return (saa > 0. && sbb > 0.) ? sab / std::sqrt(saa*sbb) : 2.;
  }

} // end namespace strumpack
