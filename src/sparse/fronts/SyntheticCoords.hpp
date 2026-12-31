/*
 * STRUMPACK -- STRUctured Matrices PACKage.
 * See the license in the other files of this directory.
 */
/*! \file SyntheticCoords.hpp
 * \brief Coordinates for an H2 front computed from the front's own graph.
 */
#ifndef STRUMPACK_SYNTHETIC_COORDS_HPP
#define STRUMPACK_SYNTHETIC_COORDS_HPP

#include <array>
#include <vector>
#include <string>
#include <cstdint>

#include "StrumpackConfig.hpp"

namespace strumpack {

#if defined(STRUMPACK_USE_MPI)
  class MPIComm;
#endif

  /**
   * An H2 front needs the coordinates of its degrees of freedom: it builds
   * its own Morton tree and calls two clusters far apart admissible.  A
   * GEOMETRIC reordering hands them over, and an application can pass its
   * own (SparseSolverBase::set_coordinates), but METIS and a general sparse
   * matrix carry no geometry at all.
   *
   * These are coordinates computed from the front's graph instead: the
   * lowest nonzero eigenvectors of its normalized Laplacian, scaled to
   * diffusion coordinates, so that the Euclidean distance between two
   * points approximates their commute time on the graph -- small where many
   * short paths couple them, which is where their block has high rank, and
   * large where the graph pinches, which is where it compresses.  Nothing in
   * ButterflyPACK changes: it sees d numbers a point as before.
   *
   * It does not make admissibility graph based; the test stays geometric, in
   * the embedded space.  For graphs of genuinely high intrinsic dimension no
   * 2- or 3-dimensional embedding makes that test correct, and the result is
   * rank growth or accuracy loss rather than a clean failure.  This is a
   * bridge for mesh-like matrices.
   */

  struct SynthCoordOptions {
    int dim = 3;          ///< embedding dimension
    double alpha = 0.;    ///< per-axis rank transform, blended in (0 = raw)
    double tol = 1e-6;    ///< residual tolerance of the eigensolver
    /// Dense eigensolver at or below this many points in a component.
    /// Measured on square grids: the block Lanczos overtakes it at about
    /// 600 and is 12 times faster by 4000 points (0.60 s against 7.24 s),
    /// while agreeing on lambda_2 to nine digits.
    int dense_n = 600;
    int maxit = 4000;     ///< hard cap on matrix-vector products
    /// Blocks of Krylov basis the block Lanczos keeps before it restarts.
    /// This is what decides whether it converges at all on a big front: a
    /// restart throws the Krylov history away, and the wanted eigenvalues
    /// of a 2D-grid-like separator are spaced like 1/m^2, so the degree of
    /// the polynomial one sweep applies has to be of order m.
    int basis_blocks = 24;
    bool verbose = false;
  };

  struct SynthCoordStats {
    int n = 0;              ///< points
    int comps = 0;          ///< connected components of the filled graph
    int matvecs = 0;
    int big_comp = 0;       ///< points in the largest component
    double time = 0.;
    /// lambda_2 .. lambda_{dim+2} of the largest component, 0 where absent
    std::vector<double> lambda;
    bool degenerate = false;  ///< a degenerate cluster straddles the cut
    /// The most components one child's update set reaches across.  More
    /// than one means the packing put sets in separate boxes, calling them
    /// mutually admissible, that a contribution block does couple.
    int cb_spans = 1;
    bool converged = true;
    double resid = 0.;        ///< largest Ritz residual that was kept
    /// Spearman correlation of embedded against graph distance, over
    /// sampled pairs; 2 (an impossible value) when it was not measured
    double spearman = 2.;
    /// ranks the largest component's eigensolve was spread over
    int ranks = 1;
    /// points of components too small to embed (at most dim+1 of them,
    /// so the embedding leaves them at the origin) that were placed inside
    /// the largest component's box instead of being given boxes of their
    /// own.  Boxes of their own is what dilutes the cloud.
    int absorbed = 0;
  };

  /**
   * One front's graph, in the front's own numbering: the separator first
   * (0 .. dsep-1), then the update set.  The mesh's graph, restricted to
   * those indices and extended by the short paths through the indices this
   * front has already eliminated.
   *
   * Deliberately NOT the elimination fill.  A child's contribution block
   * does make its whole update set adjacent, and for the root front of a
   * nested dissection that update set is the entire separator -- every
   * separator node couples to both halves -- so the filled graph there is
   * complete: one eigenvalue 0 and all the rest equal, every point on top
   * of every other, no geometry left.  The fill is a true statement about
   * which entries are nonzero and a useless one about distance, because a
   * contribution block is a discrete Green's function, strong nearby and
   * weak far away, while a clique models it as uniformly strong.  Two
   * update indices far apart in the mesh really are admissible.
   *
   * The children's update sets are still carried, but only so that the
   * packing can be checked: if one of them reaches across two components
   * then those two were placed in separate boxes, and that claim is wrong.
   * They are never edges and never enter the Laplacian.
   */
  struct FrontGraph {
    int n = 0, dsep = 0;
    std::vector<int> ptr, ind;              ///< symmetric, no diagonal
    std::vector<std::vector<int>> cliques;  ///< the children's update sets
    /// undirected edges joining the separator block to the update block;
    /// zero means the two cannot be embedded together at all
    int cross = 0;
  };

  /**
   * The embedding of one front graph: dim numbers a point, point i at
   * points.data() + dim*i, which is the layout ButterflyPACK's H2
   * constructor takes.  Returns the dimension (opts.dim), or 0 when the
   * graph is empty.
   */
  /**
   * With a communicator, the eigensolve of a component big enough to be
   * worth it is spread over its ranks: the Lanczos basis is distributed by
   * rows, the reorthogonalization becomes a local product of the same shape
   * plus a reduction of the small matrix, and only the input of one block
   * is gathered whole.  This is collective -- every rank of the
   * communicator has to call it, with the same graph -- and every rank
   * comes out with the whole embedding.
   *
   * It is the fronts near the root that this is for.  Their eigensolves are
   * the big ones and they are the critical path, so the work taken off the
   * other ranks of a front is the only work whose removal shortens the
   * factorization.  Measured: 200^3 69.85 -> 48.80 s of `factor time`,
   * 100^3 19.09 -> 14.81 s.  Read that line and not the per-op table's
   * `total` column, which sums over the ranks and rises when a serial step
   * becomes a collective.
   */
  int synthetic_coordinates(const FrontGraph& g, const SynthCoordOptions& opts,
                            std::vector<double>& points, SynthCoordStats& st
#if defined(STRUMPACK_USE_MPI)
                            , const MPIComm* comm = nullptr
#endif
                            );

  /**
   * Join the components of a front graph through the contribution blocks it
   * carries as cliques: one edge for each pair of components a clique
   * merges, at most comps-1 of them, each one a coupling the front matrix
   * really has.  Call it between assemble_front_graph and
   * synthetic_coordinates.  Returns the number of edges added.
   *
   * A separator need not be connected in A -- on MFEM's escher tet meshes
   * most fronts came apart into hundreds of components -- and a graph in
   * pieces is not a coarse embedding but a broken one: the packing in step
   * 3 of synthetic_coordinates gives every component a box of the same size
   * whatever its population, so one dominant component plus hundreds of
   * strays leaves a spike no Morton tree can subdivide. The comment on the
   * definition has the measurements.
   *
   * Every rank of the front must call it with the same cliques, or they get
   * different graphs and so different Morton trees.
   */
  /**
   * What connect_components had to work with, for the fronts where the join
   * matters.  Filled only when a caller asks, and the per-pair numbers only
   * when the component count is small (kJoinDetailComps), so a front that
   * comes apart into hundreds of pieces cannot cost a quadratic pass.
   *
   * `avail` is the question a re-join needs answered: for each pair of
   * components some clique reaches across, how many DISTINCT node pairs a
   * matching could be drawn from, summed over the cliques that span it.  A
   * single edge between two pieces leaves the Laplacian with a near-zero
   * eigenvalue whose eigenvector is a piecewise-constant indicator of them,
   * and 1/sqrt(lambda) then makes that indicator the longest axis of the
   * cloud -- measured on an ex2 front, lambda2 = 9.5e-06 against 2.4e-03
   * for the first mode carrying geometry, the two retained coordinates
   * constant to one part in 1097 and 342 inside each piece, and the whole
   * separator in 5e-08 of the bounding box.  Widening the bridge raises
   * lambda2 roughly in proportion, but only up to what the cliques hold.
   */
  struct JoinInfo {
    int comps = 0;              ///< components before any clique edge
    int biggest = 0;            ///< points in the largest of them
    int spanning_cliques = 0;   ///< cliques reaching across more than one
    int max_clique = 0;         ///< the largest of those
    bool detailed = false;      ///< whether the two vectors below are filled
    /// the component each node was in BEFORE any clique edge was added.
    /// A second pass over an already-joined graph sees one component and
    /// has nothing to work from, so the join hands this back.
    std::vector<int> label;
    /// how many components hold 1, 2-4, 5-64, more than 64 points.
    /// Always filled: it is O(components) and says what a front that came
    /// apart into hundreds of pieces actually came apart into, which the
    /// per-pair detail below cannot (it is capped at kJoinDetailComps).
    std::array<int,4> hist = {0,0,0,0};
    std::vector<int> comp_size;             ///< by component, descending
    std::vector<std::array<int,3>> avail;   ///< {a, b, distinct pairs}
  };

  /// Above this many components the per-pair detail is skipped.
  constexpr int kJoinDetailComps = 8;

  int connect_components(FrontGraph& g, JoinInfo* info = nullptr,
                         bool detail = false);

  /**
   * Put more edges on the bridges the join already made, for a front whose
   * first eigenvalues turned out to be bridge modes rather than geometry.
   *
   * `label` is connect_components' pre-join labelling.  For each clique --
   * a child's update set, which a contribution block couples all-to-all, so
   * any pairing inside one is a sparse sample of a coupling that is really
   * there -- its members are bucketed by label and each pair of buckets is
   * bridged by up to `k_each` DISTINCT node pairs, taken in index order and
   * cycling the shorter bucket.  Index order is what makes every rank of
   * the front derive the same edges, which it must: coordinates differing
   * in the last bit give different Morton trees.
   *
   * k is capped by each bucket's own size, so a one-node stray still gets
   * one edge and nothing changes for it -- which is right, since a piece of
   * volume 1 has an O(1) mode, not a near-zero one. Pairs already joined by
   * an edge are skipped. Returns the edges added.
   */
  int widen_join(FrontGraph& g, const std::vector<int>& label, int k_each);

  /**
   * How embedded distance grows with graph distance: the pairs that
   * embedding_spearman samples, binned by their graph distance in hops.
   *
   * Spearman says whether the embedding gets the ORDER of the distances
   * right.  It cannot see scale, and admissibility is a scale test:
   * dist(B1,B2) > eta * max(diam B1, diam B2).  An embedding that orders
   * every pair correctly and compresses the far end -- embedded distance
   * growing like log(hops), which is what commute time does on a graph of
   * low intrinsic dimension, the 2D-like separators of a 3D mesh among
   * them -- understates every far separation relative to the box
   * diameters, rejects block pairs the mesh says are admissible, and shows
   * up as rank growth rather than as a bad Spearman.  That is the one
   * failure the Spearman number cannot report, so it gets its own.
   *
   * slope is d log(mean embedded distance) / d log(hops), least squares
   * over the bins weighted by their populations.  1 is a faithful scale,
   * and the fix for a slope well under 1 is a radial remap of the whole
   * cloud -- raising every distance from a center to the power 1/slope --
   * not the per-axis rank transform, which cannot change a ratio.  r2 is
   * that fit's quality: below ~0.8 the bins are not a function of hops at
   * all and the slope means nothing.  far_slope is the same fit over the
   * top half of the hop range, the half that admissibility asks about.
   */
  struct EmbedProfile {
    std::vector<int> hops;      ///< graph distance of the bin
    std::vector<int> count;     ///< sampled pairs that landed in it
    std::vector<double> mean;   ///< their mean embedded distance
    std::vector<double> sd;     ///< and the spread within the bin
    double slope = 0., far_slope = 0., r2 = 0.;
  };

  /**
   * Spearman correlation between the embedded distance and the graph
   * distance over sampled pairs (breadth-first search from a few sources).
   * 1 means the embedding orders every sampled pair the way the graph does.
   * The diagnostic that turns SynthCoordOptions::alpha into a measurement.
   */
  double embedding_spearman(const FrontGraph& g, const double* points, int dim,
                            int sources = 4, int pairs = 4000,
                            EmbedProfile* prof = nullptr);

} // end namespace strumpack

#endif // STRUMPACK_SYNTHETIC_COORDS_HPP
