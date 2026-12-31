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
/**
 * \file BPACKMatrix.hpp
 * \brief Class wrapping around Yang Liu's ButterflyPACK, for both
 * format 1 (HODLR/HODBF) and format 7 (H2).
 */
#ifndef STRUMPACK_BPACK_MATRIX_HPP
#define STRUMPACK_BPACK_MATRIX_HPP

#include <cassert>
#include <functional>
#include <memory>
#include <mutex>

#include "kernel/Kernel.hpp"
#include "dense/DistributedMatrix.hpp"
#include "BPACKOptions.hpp"
#include "sparse/CSRGraph.hpp"
#include "structured/StructuredMatrix.hpp"

namespace strumpack {

  /**
   * Code in this namespace is a wrapper around Yang Liu's Fortran
   * code:
   *    https://github.com/liuyangzhuan/ButterflyPACK
   */
  namespace bpack {

    struct ExtractionMeta {
      std::unique_ptr<int[]> iwork;
      int Ninter, Nallrows, Nallcols,
        *allrows, *allcols, *rowids, *colids, *pgids, Npmap, *pmaps;
      std::int64_t Nalldat_loc;
    };

    /**
     * The random matrix of one sketched block, d x |rows|: its nonzero
     * entries Omega(dest[e], row[e]) = val[e], 0-based (row: a position
     * among the block's rows, dest: a row of the sketch).
     */
    struct SketchOmega {
      int d = 0;
      std::vector<int> row, dest;
      std::vector<double> val;
    };

    /**
     * A sketch's place in device memory (a GPU H2 on one rank, which asks
     * for its sketches there first): column j of the d x n sketch at p +
     * j*ld, its entries added in.
     */
    struct SketchTarget {
      void* p = nullptr;
      std::int64_t ld = 0;
    };

    /**
     * \class BPACKMatrix
     *
     * \brief Hierarchically low-rank matrix representation.
     *
     * This requires MPI support.
     *
     * There are 3 different ways to create an BPACKMatrix
     *  - By specifying a matrix-(multiple)vector multiplication
     *    routine.
     *  - By specifying an element extraction routine.
     *  - By specifying a strumpack::kernel::Kernel matrix, defined by
     *    a collection of points and a kernel function.
     *
     * \tparam scalar_t Can be double, or std::complex<double>.
     *
     * \see HSS::HSSMatrix
     */
    template<typename scalar_t> struct AelemCommPtrs;

    /**
     * Held for every ButterflyPACK call that applies an operator on the
     * GPU (gpu true; otherwise an empty lock). ButterflyPACK's GPU
     * backends keep process-wide state (the active operator's device
     * stores, streams, staging buffers), while a multifrontal solve
     * applies sibling fronts' operators in concurrent OpenMP tasks: two
     * H2 fronts under a dense parent, factored one after the other,
     * would otherwise be solved at once, each with the other's tables.
     * Recursive, so a call nested on the same thread does not block.
     */
    std::unique_lock<std::recursive_mutex> gpu_call_lock(bool gpu);

    template<typename scalar_t> class BPACKMatrix
      : public structured::StructuredMatrix<scalar_t> {
      using DenseM_t = DenseMatrix<scalar_t>;
      using DenseMW_t = DenseMatrixWrapper<scalar_t>;
      using DistM_t = DistributedMatrix<scalar_t>;
      using DistMW_t = DistributedMatrixWrapper<scalar_t>;
      using opts_t = BPACKOptions<scalar_t>;
      using Vec_t = std::vector<std::size_t>;
      using VecVec_t = std::vector<std::vector<std::size_t>>;
      using F2Cptr = void*;

    public:
      using real_t = typename RealType<scalar_t>::value_type;
      using mult_t = typename std::function
        <void(Trans, const DenseM_t&, DenseM_t&)>;
      using delem_blocks_t = typename std::function
        <void(VecVec_t& I, VecVec_t& J, std::vector<DistMW_t>& B,
              ExtractionMeta&)>;
      using elem_blocks_t = typename std::function
        <void(VecVec_t& I, VecVec_t& J, std::vector<DenseMW_t>& B,
              ExtractionMeta&)>;
      /**
       * Sketched blocks of an H2 (format 7) over distributed entries:
       * Y[k] = W[k] A(I[k], J[k]), or with transposed W[k] A(J[k],
       * I[k])^T, W[k].d x J[k].size(), into Y[k] on rank owner[k] of the
       * matrix's communicator (a one-rank matrix there, empty elsewhere).
       * Collective: every rank gets the same requests.
       */
      using delem_sketch_t = typename std::function
        <void(VecVec_t& I, VecVec_t& J, const std::vector<SketchOmega>& W,
              std::vector<DistMW_t>& Y, const std::vector<int>& owner,
              bool transposed)>;
      /**
       * The same sketches of a one-rank GPU H2 added into device memory,
       * Y[k] (zeroed by the caller), its writes complete on return; on the
       * stream's device.  False when it did not (nothing written): the
       * sketches are then asked of the host callback.
       */
      using delem_sketch_device_t = typename std::function
        <bool(VecVec_t& I, VecVec_t& J, const std::vector<SketchOmega>& W,
              bool transposed, const std::vector<SketchTarget>& Y,
              void* stream)>;
      /**
       * The same for the blocks' entries: A(I[k], J[k]) added into
       * device memory B[k] (zeroed by the caller); false, nothing
       * written, when it did not.
       */
      using delem_blocks_device_t = typename std::function
        <bool(VecVec_t& I, VecVec_t& J, const std::vector<SketchTarget>& B,
              void* stream)>;

      /**
       * Default constructor, makes an empty 0 x 0 matrix.
       */
      BPACKMatrix() {}

      /**
       * Construct a hierarchical approximation for the kernel matrix K.
       *
       * \param c MPI communicator, this communicator is copied
       * internally.
       * \param K Kernel matrix object. The data associated with this
       * kernel will be permuted according to the clustering algorithm
       * selected by the BPACKOptions objects. The permutation will be
       * stored in the kernel object.
       * \param opts object containing a number of ButterflyPACK options
       */
      BPACKMatrix(const MPIComm& c, kernel::Kernel<real_t>& K,
                  const opts_t& opts);

      /**
       * Construct a hierarchical approximation using a routine to evaluate
       * individual matrix elements. This will construct an
       * approximation of a permuted matrix, with the permutation
       * available through this->perm() (and it's inverse
       * this->iperm()). This permutation is applied symmetrically to
       * rows and columns.
       *
       * \param c MPI communicator, this communicator is copied
       * internally.
       * \param t tree specifying the matrix partitioning
       * \param Aelem Routine, std::function, which can also be a
       * lambda function or a functor (class object implementing the
       * member "scalar_t operator()(int i, int j)"), that
       * evaluates/returns the matrix element A(i,j)
       * \param opts object containing a number of ButterflyPACK options
       */
      BPACKMatrix(const MPIComm& c, const structured::ClusterTree& tree,
                  const std::function<scalar_t(int i, int j)>& Aelem,
                  const opts_t& opts);


      /**
       * Construct a hierarchical approximation using a routine to evaluate
       * multiple sub-blocks of the matrix at once. This will
       * construct an approximation of a permuted matrix, with the
       * permutation available through this->perm() (and it's inverse
       * this->iperm()). This permutation is applied symmetrically to
       * rows and columns.
       *
       * \param c MPI communicator, this communicator is copied
       * internally.
       * \param t tree specifying the matrix partitioning
       * \param Aelem Routine, std::function, which can also be a
       * lambda function or a functor. This should have the signature:
       * void(std::vector<std::vector<std::size_t>>& I,
       *       std::vector<std::vector<std::size_t>>& J,
       *       std::vector<DenseMatrixWrapper<scalar_t>>& B,
       *       ExtractionMeta&);
       * The ExtractionMeta object can be ignored.
       * \param opts object containing a number of ButterflyPACK options
       */
      BPACKMatrix(const MPIComm& c, const structured::ClusterTree& tree,
                  const elem_blocks_t& Aelem, const opts_t& opts);


      /**
       * Construct a matrix using a specified cluster tree and
       * matrix-vector multiplication routine.
       *
       * \param c MPI communicator, this communicator is copied
       * internally.
       * \param t tree specifying the matrix partitioning
       * \param Amult Routine for the matrix-vector product. Trans op
       * argument will be N, T or C for none, transpose or complex
       * conjugate. The const DenseM_t& argument is the random
       * matrix R, and the final DenseM_t& argument S is what the user
       * routine should compute as A*R, A^t*R or A^c*R. S will already
       * be allocated.
       * \param opts object containing a number of options for the
       * compression
       * \see compress, BPACKOptions
       */
      BPACKMatrix(const MPIComm& c, const structured::ClusterTree& tree,
                  const std::function<
                  void(Trans op, const DenseM_t& R, DenseM_t& S)>& Amult,
                  const opts_t& opts);

      /**
       * Construct a matrix using a specified cluster tree. After
       * construction, the matrix will be empty, and can be filled
       * by calling one of the compress member routines.
       *
       * \param c MPI communicator, this communicator is copied
       * internally.
       * \param t tree specifying the matrix partitioning
       * \param opts object containing a number of options for the
       * compression
       * \see compress, BPACKOptions
       */
      // If supplied, share the owner's process tree and BLACS grids. The
      // communicator must have the same members in the same rank order.
      // Shared ownership allows the new matrix to outlive process_tree_owner.
      BPACKMatrix(const MPIComm& c, const structured::ClusterTree& tree,
                  const opts_t& opts,
                  const BPACKMatrix* process_tree_owner = nullptr);

      /**
       * Build an H2 matrix (ButterflyPACK's format 7, opts.use_h2()) over n
       * points.  Unlike the HODLR constructors this one takes geometry
       * rather than a cluster tree: an H2 clusters the points itself and
       * returns the permutation it chose, in perm().  The matrix is empty
       * until compress() registers an element callback; for an H2 the
       * entries are only read later, by factor() or, with
       * opts.compression_only(), by compress() itself.
       *
       * \param c MPI communicator
       * \param n number of points, the dimension of the matrix
       * \param coords n*d coordinates, point-major, 1 <= d <= 3
       * \param d spatial dimension of the points
       * \param opts options, with use_h2() set
       * \param process_tree_owner if given, the matrix whose process tree
       * (communicators, BLACS grids) this one shares: same ordered group
       */
      BPACKMatrix(const MPIComm& c, int n, const real_t* coords, int d,
                  const opts_t& opts,
                  const BPACKMatrix* process_tree_owner = nullptr);

      /**
       * Construct a matrix using a specified cluster tree. After
       * construction, the matrix will be empty, and can be filled
       * by calling one of the compress member routines.
       *
       * \param c MPI communicator, this communicator is copied
       * internally.
       * \param t tree specifying the matrix partitioning
       * \param graph connectivity info for the dofs
       * \param opts object containing a number of options for the
       * compression
       * \see compress, BPACKOptions
       */
      template<typename integer_t>
      BPACKMatrix(const MPIComm& c, const structured::ClusterTree& tree,
                  const CSRGraph<integer_t>& graph, const opts_t& opts,
                  const BPACKMatrix* process_tree_owner = nullptr);

      /**
       * Copy constructor is not supported.
       */
      BPACKMatrix(const BPACKMatrix<scalar_t>& h) = delete;

      /**
       * Move constructor.
       * \param h BPACKMatrix to move from, will be emptied.
       */
      BPACKMatrix(BPACKMatrix<scalar_t>&& h) { *this = std::move(h); }

      /**
       * Virtual destructor.
       */
      virtual ~BPACKMatrix();

      /**
       * Copy assignment operator is not supported.
       */
      BPACKMatrix<scalar_t>& operator=(const BPACKMatrix<scalar_t>& h) = delete;

      /**
       * Move assignment operator.
       * \param h BPACKMatrix to move from, will be emptied.
       */
      BPACKMatrix<scalar_t>& operator=(BPACKMatrix<scalar_t>&& h);

      /**
       * Return the number of rows in the matrix.
       * \return Global number of rows in the matrix.
       */
      std::size_t rows() const override { return rows_; }
      /**
       * Return the number of columns in the matrix.
       * \return Global number of columns in the matrix.
       */
      std::size_t cols() const override { return cols_; }
      /**
       * Return the number of local rows, owned by this process.
       * \return Number of local rows.
       */
      std::size_t lrows() const { return lrows_; }
      /**
       * Return the number of local rows, owned by this process.
       * \return Number of local rows.
       */
      std::size_t local_rows() const override { return lrows(); }
      /**
       * Return the first row of the local rows owned by this process.
       * \return Return first local row
       */
      std::size_t begin_row() const override { return dist_[c_->rank()]; }
      /**
       * Return last row (+1) of the local rows (begin_rows()+lrows())
       * \return Final local row (+1).
       */
      std::size_t end_row() const override { return dist_[c_->rank()+1]; }
      /**
       * Return vector describing the 1d block row
       * distribution. dist()[rank]==begin_row() and
       * dist()[rank+1]==end_row()
       * \return 1D block row distribution
       */
      const std::vector<int>& dist() const override { return dist_; }

      /**
       * Return MPI communicator wrapper object.
       */
      const MPIComm& Comm() const { return *c_; }

      /**
       * Return the memory for this matrix, on this rank, in
       * bytes.
       */
      std::size_t memory() const override {
        return get_stat("Mem_Fill") * 1024 * 1024;
      }

      std::size_t nonzeros() const override {
        return memory() / sizeof(scalar_t);
      }

      /**
       * Return the total memory for this matrix, summed over
       * all ranks, in bytes.
       */
      std::size_t total_memory() const {
        return c_->all_reduce(memory(), MPI_SUM);
      }

      /**
       * Return the additional memory for the factorization of this
       * matrix, in bytes. This memory is only for the additional
       * storage for the factorization, not the matrix itself.
       */
      std::size_t factor_memory() const {
        return get_stat("Mem_Factor") * 1.e6;
      }

      /**
       * Return the total additional memory for the factorization of
       * this matrix, in bytes, summed over all processes in
       * Comm(). This call is collective on Comm(). This memory is
       * only for the additional storage for the factorization, not
       * the matrix itself.
       */
      std::size_t total_factor_memory() const {
        return c_->all_reduce(factor_memory(), MPI_SUM);
      }

      /**
       * Return the maximal rank encountered in this matrix.
       */
      std::size_t rank() const override { return get_stat("Rank_max"); }

      /**
       * Return the maximal rank encountered in this matrix,
       * taking the maximum over all processes. This is collective on
       * Comm().
       */
      std::size_t max_rank() const {
        return c_->all_reduce(rank(), MPI_MAX);
      }


      /**
       * Get certain statistics about the matrix.  See ButterflyPACK at
       * https://github.com/liuyangzhuan/ButterflyPACK for more info.
       *
       * \param name fi : Rank_max, Mem_Factor, Mem_Fill, Flop_Fill,
       * Flop_Factor, Flop_C_Mult
       */
      double get_stat(const std::string& name) const;

      void print_stats();

      /**
       * Construct the compressed representation of the matrix,
       * using only a matrix-(multiple)vector multiplication routine.
       *
       * \param Amult Routine for the matrix-vector product. Trans op
       * argument will be N, T or C for none, transpose or complex
       * conjugate. The const DenseM_t& argument is the the random
       * matrix R, and the final DenseM_t& argument S is what the user
       * routine should compute as A*R, A^t*R or A^c*R. S will already
       * be allocated.
       */
      void compress(const std::function
                    <void(Trans op, const DenseM_t& R,
                          DenseM_t& S)>& Amult);

      /**
       * Construct the compressed representation of the matrix,
       * using only a matrix-(multiple)vector multiplication routine.
       *
       * \param Amult Routine for the matrix-vector product. Trans op
       * argument will be N, T or C for none, transpose or complex
       * conjugate. The const DenseM_t& argument is the the random
       * matrix R, and the final DenseM_t& argument S is what the user
       * routine should compute as A*R, A^t*R or A^c*R. S will already
       * be allocated.
       * \param rank_guess Initial guess for the rank
       */
      void compress(const std::function
                    <void(Trans op, const DenseM_t& R,
                          DenseM_t& S)>& Amult,
                    int rank_guess);

      /**
       * Construct the compressed representation of the matrix,
       * using only a element evaluation (multiple blocks at once).
       *
       * \param Aelem element extraction routine, extracting multiple
       * blocks at once.
       */
      void compress(const delem_blocks_t& Aelem);

      /**
       * As compress(Aelem), and an H2's ID asks for the sketches of its
       * kernel rows (Omega A(rows, B) and Omega A(B, rows)^T) through
       * Asketch instead of their entries.  Other formats ignore it.
       */
      void compress(const delem_blocks_t& Aelem,
                    const delem_sketch_t& Asketch);
      /**
       * As compress(Aelem, Asketch), with Asketch_device tried first for
       * a one-rank GPU H2's sketches, and Aelem_device (when given) for
       * its blocks' entries.
       */
      void compress(const delem_blocks_t& Aelem,
                    const delem_sketch_t& Asketch,
                    const delem_sketch_device_t& Asketch_device,
                    const delem_blocks_device_t& Aelem_device = {});

      /**
       * Construct the compressed representation of the matrix,
       * using only a element evaluation (multiple blocks at once).
       *
       * \param Aelem element extraction routine, extracting multiple
       * blocks at once.
       */
      void compress(const elem_blocks_t& Aelem);

      /**
       * Remove the low-rank term added to the entries of the
       * compression (ButterflyMatrix::add_to_entries).
       */
      void clear_entry_addend();

      /**
       * Multiply this matrix with a dense matrix: Y =
       * op(this)*X, where op can be none, transpose or complex
       * conjugate. X and Y are the local parts of block-row
       * distributed matrices. The number of rows in X and Y should
       * correspond to the distribution of this matrix.
       *
       * \param op Transpose, conjugate, or none.
       * \param X Right-hand side matrix. This is the local part of
       * the distributed matrix X. Should be X.rows() == this.lrows().
       * \param Y Result, should be Y.cols() == X.cols(), Y.rows() ==
       * this.lrows()
       * \see lrows, begin_row, end_row, mult
       */
      void mult(Trans op, const DenseM_t& X, DenseM_t& Y) const override;

      /**
       * Multiply this matrix with a dense matrix: Y =
       * op(this)*X, where op can be none, transpose or complex
       * conjugate. X and Y are in 2D block cyclic distribution.
       *
       * \param op Transpose, conjugate, or none.
       * \param X Right-hand side matrix. Should be X.rows() ==
       * this.rows().
       * \param Y Result, should be Y.cols() == X.cols(), Y.rows() ==
       * this.rows()
       * \see mult
       */
      void mult(Trans op, const DistM_t& X, DistM_t& Y) const override;

      /**
       * Compute the factorization of this matrix.  The matrix can **not**
       * be multiplied afterwards: ButterflyPACK frees the forward
       * off-diagonal blocks during the factorization unless it was asked to
       * keep them (ErrSol=1, precon>1 or IR_HODLR>0), so form any right-hand
       * sides before calling this.  A multiply after a factorization aborts
       * with a message from HODLR_Mult rather than returning wrong numbers.
       *
       * \see solve, inv_mult
       */
      void factor() override;

      /**
       * Solve a system of linear equations A*X=B, with possibly
       * multiple right-hand sides. X and B are distributed using 1D
       * block row distribution.
       *
       * \param B Right hand side. This is the local part of
       * the distributed matrix B. Should be B.rows() == this.lrows().
       * \param X Result, should be X.cols() == B.cols(), X.rows() ==
       * this.lrows(). X should be allocated.
       * \return number of flops
       * \see factor, lrows, begin_row, end_row, inv_mult
       */
      long long int solve(const DenseM_t& B, DenseM_t& X) const;

      /**
       * Solve a system of linear equations A*X=B, with possibly
       * multiple right-hand sides. X and B are distributed using 1D
       * block row distribution. The solution X will overwrite the
       * right-hand side vector B.
       *
       * \param B Right hand side. This is the local part of the
       * distributed matrix B. Should be B.rows() == this.lrows(). Wil
       * lbe overwritten with the solution.
       *
       * \see factor, lrows, begin_row, end_row, inv_mult
       */
      void solve(DenseM_t& B) const override;

      /**
       * Solve a system of linear equations A*X=B, with possibly
       * multiple right-hand sides. X and B are in 2D block cyclic
       * distribution.
       *
       * \param B Right hand side. This is the local part of
       * the distributed matrix B. Should be B.rows() == this.rows().
       * \param X Result, should be X.cols() == B.cols(), X.rows() ==
       * this.rows(). X should be allocated.
       * \return number of flops
       *
       * \see factor, inv_mult
       */
      long long int solve(const DistM_t& B, DistM_t& X) const;

      /**
       * Solve a system of linear equations A*X=B, with possibly
       * multiple right-hand sides. X and B are in 2D block cyclic
       * distribution. The solution X will overwrite the righ-hand
       * side B.
       *
       * \param B Right hand side. This is the local part of the
       * distributed matrix B. Should be B.rows() == this.rows(). Will
       * be overwritten by the solution.
       *
       * \see factor, inv_mult, solve
       */
      void solve(DistM_t& B) const override;

      /**
       * Solve a system of linear equations op(A)*X=B, with possibly
       * multiple right-hand sides, where op can be none, transpose or
       * complex conjugate.
       *
       * \param B Right hand side. This is the local part of
       * the distributed matrix B. Should be B.rows() == this.lrows().
       * \param X Result, should be X.cols() == B.cols(), X.rows() ==
       * this.lrows(). X should be allocated.
       * \return number of flops
       * \see factor, solve, lrows, begin_row, end_row
       */
      long long int inv_mult(Trans op, const DenseM_t& B, DenseM_t& X) const;

      /**
       * inv_mult on device vectors: X = op(A)^{-1} B, B and X device
       * memory, this.lrows() x nrhs at leading dimensions ldb and ldx
       * (the rows in this matrix's order), B written on the device
       * stream `stream`, X complete on return.  Collective.  Applies
       * to an H2 factorized on the GPU (otherwise returns false on every
       * rank and writes nothing: the caller takes inv_mult on host
       * copies).
       */
      bool inv_mult_device(Trans op, int nrhs, const scalar_t* B, int ldb,
                           scalar_t* X, int ldx, void* stream) const;

      void extract_elements(const VecVec_t& I, const VecVec_t& J,
                            std::vector<DistM_t>& B);
      void extract_elements(const VecVec_t& I, const VecVec_t& J,
                            std::vector<DenseM_t>& B);
      /**
       * An H2's blocks A(I[k], J[k]), each whole on rank owner[k] (B[k],
       * empty on the other ranks), never spread over a grid.  Collective,
       * every rank passing the same request.
       */
      void extract_elements_owned(const VecVec_t& I, const VecVec_t& J,
                                  const std::vector<int>& owner,
                                  std::vector<DenseM_t>& B);
      /**
       * An H2's sketched blocks, each whole on rank owner[k]: Y[k] =
       * W[k] A(I[k], J[k]), or with transposed W[k] A(J[k], I[k])^T, d x
       * J[k].size() (W[k] over I[k]; empty on the other ranks).  A partial
       * H2 sketches its Schur complement as it computes it, never forming
       * the blocks.  Collective, every rank passing the same request.
       */
      void extract_sketches_owned(const VecVec_t& I, const VecVec_t& J,
                                  const std::vector<SketchOmega>& W,
                                  const std::vector<int>& owner,
                                  bool transposed, std::vector<DenseM_t>& Y);
      /**
       * The same sketches of a partial H2 on one rank (GPU), added into
       * device memory: Y[k]'s column c into column cols[k][c] of target
       * Y[k].  False when it declined (another format, more ranks, the
       * host's H2), nothing written.
       */
      bool extract_sketches_device(const VecVec_t& I, const VecVec_t& J,
                                   const std::vector<SketchOmega>& W,
                                   bool transposed,
                                   const std::vector<SketchTarget>& Y,
                                   const std::vector<std::vector<int>>& cols,
                                   void* stream);
      /**
       * A partial H2's blocks on one rank (GPU) added into device memory:
       * entry (i, j) of block k into (rows[k][i], cols[k][j]) of target
       * B[k].  False when it declined, nothing written.
       */
      bool extract_elements_device(const VecVec_t& I, const VecVec_t& J,
                                   const std::vector<SketchTarget>& B,
                                   const std::vector<std::vector<int>>& rows,
                                   const std::vector<std::vector<int>>& cols,
                                   void* stream);

      /**
       * Extract a submatrix defined by index sets I (rows) and J
       * (columns), and put the result in matrix B (only on the
       * root!).
       *
       * \param I set of row indices, needs to be specified on all
       * ranks!
       * \param J set of column indices, needs to be specified on all
       * ranks!
       * \param B output, the extracted elements. B should have the
       * correct size B.rows() == I.size() and B.cols() == J.size()
       */
      void extract_elements(const Vec_t& I, const Vec_t& J, DenseM_t& B);

      /**
       * Create a dense matrix from this compressed matrix. This
       * is mainly for debugging.
       *
       * \param g BLACSFGrid to be used for the output
       * \return dense matrix representation of *this, in 2D bloc
       * cyclic format.
       */
      DistM_t dense(const BLACSGrid* g) const;

      void set_sampling_parameter(double sample_param);
      void set_BACA_block(int bsize);

      DenseM_t redistribute_2D_to_1D(const DistM_t& R) const;
      void redistribute_2D_to_1D(const DistM_t& R2D, DenseM_t& R1D) const;
      void redistribute_1D_to_2D(const DenseM_t& S1D, DistM_t& S2D) const;

      DenseM_t gather_from_1D(const DenseM_t& A) const;
      DenseM_t all_gather_from_1D(const DenseM_t& A) const;
      DenseM_t scatter_to_1D(const DenseM_t& A) const;

      /**
       * The permutation for the matrix, which is applied to both rows
       * and columns. This is 1-based!.
       */
      /**
       * The F11 size of a partial factorization, 0 for a full one.
       * \see BPACKOptions::set_H2_partial
       */
      int partial() const { return h2_partial_; }

      /**
       * Declare that this H2 IS its front's contribution block in full: the
       * front eliminates nothing (dim_sep()==0), so there is no F11 to
       * factor and no Schur complement to form -- the matrix itself is what
       * the parent wants.  Such a front must NOT be factored, since a
       * factored H2 can no longer serve its own entries.
       *
       * This exists because H2_partial == 0 is otherwise ambiguous: it means
       * both "a full factorization" and "an F11 of size zero", and
       * BPACKMatrix used to read h2_partial_ itself as the is-this-partial
       * flag.  A dim_sep()==0 front then looked like a full factorization,
       * every CB path took its early-out, and the parent silently received
       * ZEROS.  The flag separates the two readings.
       */
      void set_cb_whole() { cb_whole_ = true; }

      /**
       * Whether this H2 can serve a contribution block at all -- either the
       * F22 of a partial factorization, or the whole matrix of a front that
       * eliminates nothing.  Test THIS, never partial(), before asking for
       * CB entries or a CB product.
       */
      bool cb_available() const { return h2_partial_ > 0 || cb_whole_; }

      /**
       * \see set_cb_whole
       */
      bool cb_whole() const { return cb_whole_; }

      /**
       * The F22 points a partial factorization keeps, which is the order of
       * the Schur complement it serves.  For a cb_whole() matrix that is all
       * of its rows: nothing was eliminated, so nothing was dropped.
       */
      int partial_schur_rows() const {
        if (cb_whole_) return rows_;
        return h2_partial_ > 0 ? rows_ - h2_partial_ : 0;
      }

      /**
       * The F22 part of the forward solve.  B has this matrix's rows, out2
       * the F22 ones.  partial_backward must follow with the same number of
       * columns, the state between them living in the factorization.
       */
      void partial_forward(const DenseM_t& B, DenseM_t& out2) const;

      /**
       * The F11 part of the solution, from the F22 part the parent solved.
       * \see partial_forward
       */
      void partial_backward(DenseM_t& X, const DenseM_t& X2) const;

      /**
       * On the GPU, the first solve after a factorization uploads the
       * factors that did not stay on the device and builds its launch and
       * message tables (an H2: tens to hundreds of ms a matrix).  This does
       * that now, with a zero right-hand side: for a partially factored H2
       * its forward and backward parts, otherwise a whole solve.
       * Collective over the matrix's ranks, like the solve; nothing on the
       * CPU.
       */
      void prepare_solve() const;

      /**
       * A block of the Schur complement, by 0-based indices into its
       * partial_schur_rows() x partial_schur_rows() extent.
       */
      void partial_schur_extract(const std::vector<std::size_t>& I,
                                 const std::vector<std::size_t>& J,
                                 DenseM_t& B) const;

      /**
       * Y2 = CB X2, over all the F22 points.
       */
      void partial_schur_mult(const DenseM_t& X2, DenseM_t& Y2) const;

      /**
       * Give back the Schur complement's storage, once the parent has read
       * it.  The factorization's own blocks stay, so the partial solves
       * still work.
       */
      void partial_schur_release();

      const std::vector<int>& perm() const { return perm_; }
      /**
       * The inverse permutation for the matrix, which is applied to
       * both rows and columns. This is 1-based!.
       */
      const std::vector<int>& iperm() const { return iperm_; }

    private:
      F2Cptr ho_bf_ = nullptr;     // ButterflyPACK handle from the Fortran code
      F2Cptr options_ = nullptr;   // options structure returned by Fortran code
      F2Cptr stats_ = nullptr;     // statistics structure returned by Fortran code
      F2Cptr msh_ = nullptr;       // mesh structure returned by Fortran code
      F2Cptr kerquant_ = nullptr;  // kernel quantities structure returned by Fortran code
      F2Cptr ptree_ = nullptr;     // borrowed alias of process_tree_.get()
      std::shared_ptr<void> process_tree_; // owns process tree and BLACS grids
      MPI_Fint Fcomm_ = 0;        // the fortran MPI communicator
      const MPIComm* c_ = nullptr;
      int rows_ = 0, cols_ = 0, lrows_ = 0, lvls_ = 0;
      std::vector<int> perm_, iperm_; // permutation used by ButterflyPACK
      std::vector<int> dist_;         // begin rows of each rank
      std::vector<int> leafs_;        // leaf sizes of the tree

      // An H2 (format 7).  Its vectors are in the tree's order, not the
      // caller's, and its entries are read by factor() rather than by
      // compress(), so the element callback has to outlive the compress()
      // call that registers it.
      bool h2_ = false;
      bool h2_compression_only_ = false;
      bool gpu_ = false;           // applied on the GPU: gpu_call_lock
      int h2_partial_ = 0;         // H2_partial: the leading F11 points
      // this H2 is its front's whole contribution block: nothing eliminated,
      // not factored, served as-is.  \see set_cb_whole
      bool cb_whole_ = false;
      // the spatial dimension of the points an H2 was built from, which sets
      // how its tree splits (2^h2_dim_ children a level)
      int h2_dim_ = 0;
      elem_blocks_t h2_elem_;
      // The permutation between the caller's order and the tree's, as an
      // exchange: on more than one rank a tree row's value usually lives on
      // another rank.  h2_send_[q] holds the local caller rows whose tree row
      // belongs to q, h2_recv_[p] the local tree rows whose caller row
      // belongs to p; the two are each other's transpose, so one pair serves
      // both directions (see h2_redist_init).
      std::vector<std::vector<int>> h2_send_, h2_recv_;
      // What the distributed element-block callback needs kept alive until
      // factor() reads the entries: the callback, the one-rank and null grids
      // the blocks are wrapped on (factor() then releases the grids), and the
      // struct handed to ButterflyPACK.
      delem_blocks_t h2_delem_;
      delem_sketch_t h2_dsketch_;
      delem_sketch_device_t h2_dsketch_device_;
      delem_blocks_device_t h2_delem_device_;
      std::unique_ptr<BLACSGrid> h2_gloc_, h2_gnull_;
      std::unique_ptr<AelemCommPtrs<scalar_t>> h2_delem_ptrs_;

      void clear();
      void options_init(const opts_t& opts,
                        const BPACKMatrix* process_tree_owner = nullptr);
      void perm_init();
      void dist_init();
      void h2_redist_init();
      void h2_extract_2d(const VecVec_t& I, const VecVec_t& J,
                         std::vector<DistM_t>& B);
      void h2_to_tree(const DenseM_t& X, DenseM_t& T) const;
      void h2_from_tree(const DenseM_t& T, DenseM_t& X) const;

      template<typename S> friend class ButterflyMatrix;
    };


    template<typename scalar_t> struct AelemCommPtrs {
      const typename BPACKMatrix<scalar_t>::delem_blocks_t* Aelem;
      const MPIComm* c;
      const BLACSGrid* gl;
      const BLACSGrid* g0;
      const typename BPACKMatrix<scalar_t>::delem_sketch_t* Asketch = nullptr;
      const typename BPACKMatrix<scalar_t>::delem_sketch_device_t*
      Asketch_device = nullptr;
      const typename BPACKMatrix<scalar_t>::delem_blocks_device_t*
      Aelem_device = nullptr;
    };

    template<typename scalar_t> void BPACK_block_evaluation
    (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
     int* allrows, int* allcols, scalar_t* alldat_loc,
     int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
     void* AC);

    template<typename scalar_t> void BPACK_block_evaluation_seq
    (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
     int* allrows, int* allcols, scalar_t* alldat_loc,
     int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
     void* f);

  } // end namespace bpack
} // end namespace strumpack

#endif // STRUMPACK_BPACK_MATRIX_HPP
