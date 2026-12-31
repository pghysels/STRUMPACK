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
/*! \file ButterflyMatrix.hpp
 * \brief Classes wrapping around Yang Liu's butterfly code.
 */
#ifndef STRUMPACK_BUTTERFLY_MATRIX_HPP
#define STRUMPACK_BUTTERFLY_MATRIX_HPP

#include "BPACKMatrix.hpp"

namespace strumpack {

  /**
   * Code in this namespace is a wrapper aroung Yang Liu's Fortran
   * code: https://github.com/liuyangzhuan/hod-lr-bf
   */
  namespace bpack {

    /**
     * \class ButterflyMatrix
     *
     * \brief Butterfly matrix representation, this includes low-rank
     * matrix representation as a special case.
     *
     * This requires MPI support.
     *
     * There are 2 different ways to create a ButterflyMatrix
     *  - By specifying a matrix-(multiple)vector multiplication
     *    routine.
     *  - By specifying an element extraction routine.
     *
     * \tparam scalar_t Can be double, or std::complex<double>.
     *
     * \see HSS::HSSMatrix, bpack::BPACKMatrix
     */
    template<typename scalar_t> class ButterflyMatrix
      : public structured::StructuredMatrix<scalar_t> {
      using DenseM_t = DenseMatrix<scalar_t>;
      using DenseMW_t = DenseMatrixWrapper<scalar_t>;
      using DistM_t = DistributedMatrix<scalar_t>;
      using DistMW_t = DistributedMatrixWrapper<scalar_t>;
      using opts_t = BPACKOptions<scalar_t>;
      using VecVec_t = std::vector<std::vector<std::size_t>>;
      using F2Cptr = void*;

    public:
      using mult_t = typename std::function
        <void(Trans,scalar_t,const DenseM_t&,scalar_t,DenseM_t&)>;
      using delem_blocks_t = typename BPACKMatrix<scalar_t>::delem_blocks_t;
      using elem_blocks_t = typename BPACKMatrix<scalar_t>::elem_blocks_t;

      ButterflyMatrix() {}

      ButterflyMatrix(const MPIComm& comm,
                      const structured::ClusterTree& row_tree,
                      const structured::ClusterTree& col_tree,
                      const opts_t& opts);

      /**
       * Construct the block X, subblock of the matrix [A X; Y B]
       * A and B should be defined on the same MPI communicator.
       */
      ButterflyMatrix(const BPACKMatrix<scalar_t>& A,
                      const BPACKMatrix<scalar_t>& B);

      ButterflyMatrix(const BPACKMatrix<scalar_t>& A,
                      const BPACKMatrix<scalar_t>& B,
                      DenseMatrix<int>& neighbors_rows,
                      DenseMatrix<int>& neighbors_cols,
                      const opts_t& opts);

      ButterflyMatrix(const ButterflyMatrix<scalar_t>& h) = delete;
      ButterflyMatrix(ButterflyMatrix<scalar_t>&& h) { *this = std::move(h); }
      virtual ~ButterflyMatrix();
      ButterflyMatrix<scalar_t>& operator=(const ButterflyMatrix<scalar_t>& h) = delete;
      ButterflyMatrix<scalar_t>& operator=(ButterflyMatrix<scalar_t>&& h);

      std::size_t rows() const override { return rows_; }
      std::size_t cols() const override { return cols_; }
      std::size_t lrows() const { return lrows_; }
      std::size_t local_rows() const override { return lrows_; }
      std::size_t lcols() const { return lcols_; }
      std::size_t begin_row() const override { return rdist_[c_->rank()]; }
      std::size_t end_row() const override { return rdist_[c_->rank()+1]; }
      const std::vector<int>& rdist() const override { return rdist_; }
      std::size_t begin_col() const { return cdist_[c_->rank()]; }
      std::size_t end_col() const { return cdist_[c_->rank()+1]; }
      const std::vector<int>& cdist() const override { return cdist_; }
      const MPIComm& Comm() const { return *c_; }

      std::size_t memory() const override { return get_stat("Mem_Fill") * 1e6; }
      std::size_t nonzeros() const override { return memory() / sizeof(scalar_t); }
      std::size_t rank() const override { return get_stat("Rank_max"); }

      void compress(const mult_t& Amult);
      void compress(const mult_t& Amult, int rank_guess);
      void compress(const delem_blocks_t& Aelem);
      void compress(const elem_blocks_t& Aelem);

      /**
       * Construct this block as the Schur update -F21*inv(F11)*F12,
       * from the low-rank factors of F21 and F12 and one solve with
       * the factored F11 (no random sampling). F21 and F12 have to be
       * low rank (HODLR butterfly_levels 0), this block is defined on
       * the rows of F21 and the columns of F12.
       */
      void compress_schur(const ButterflyMatrix<scalar_t>& F21,
                          const BPACKMatrix<scalar_t>& F11,
                          const ButterflyMatrix<scalar_t>& F12);

      /**
       * Add this low-rank block to every entry the next compressions
       * of H take (H on the rows and columns of this block), until
       * H.clear_entry_addend(): ButterflyPACK computes them, on the
       * GPU when H is built there, from the rows of this block's
       * factors each rank holds (those of other ranks fetched as
       * needed, not replicated), and the extraction routine passed
       * to H.compress leaves this block out.
       */
      void add_to_entries(BPACKMatrix<scalar_t>& H) const;

      void mult(Trans op, const DenseM_t& X, DenseM_t& Y) const override;

      /**
       * Multiply this low-rank (or butterfly) matrix with a dense
       * matrix: Y = op(A) * X, where op can be none,
       * transpose or complex conjugate. X and Y are in 2D block
       * cyclic distribution.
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
       * On the GPU, the first product with this butterfly sets up
       * ButterflyPACK's device state for it: its copy on the device, its
       * sweep plan and, on several ranks, the NCCL communicator of its
       * ranks with their connections.  This does that now, with a zero
       * vector, so that a later product (the solve's first) does not.
       * Collective over the butterfly's ranks, like mult; nothing on the
       * CPU.
       */
      void prepare_mult(Trans op) const;

      void extract_add_elements(const VecVec_t& I, const VecVec_t& J,
                                std::vector<DenseMW_t>& B);
      void extract_add_elements(ExtractionMeta& e, std::vector<DistMW_t>& B);
      void extract_add_elements(ExtractionMeta& e, std::vector<DenseMW_t>& B);
      /**
       * On one rank (GPU): the blocks (I[k], J[k]) (0-based rows and
       * columns of this butterfly) added into device memory: block k's
       * entry (i, j) into B[k] at (rows[k][i], cols[k][j]).  Complete on
       * return; false when the device did not (nothing written).
       */
      bool extract_add_elements_device(const VecVec_t& I, const VecVec_t& J,
                                       const std::vector<SketchTarget>& B,
                                       const std::vector<std::vector<int>>& rows,
                                       const std::vector<std::vector<int>>& cols,
                                       void* stream);
      /**
       * One rank, GPU: the entries the next compress(Aelem) asks for, from
       * Ablocks into device memory instead (ButterflyPACK's GPU block
       * evaluator, which leaves them there for the device rank-reveal).
       * Ablocks(I, J, B, stream) fills B[k] (zeroed) with A(I[k], J[k]),
       * 0-based rows and columns of this butterfly, complete on return;
       * it must fill them (there is no host fallback below it).  False when
       * this build has no GPU block evaluators.
       */
      bool set_device_blocks
      (const typename BPACKMatrix<scalar_t>::delem_blocks_device_t& Ablocks);
      /**
       * GPU: Y = alpha op(this) X + beta Y with X and Y in device memory
       * (this rank's rows, leading dimensions ldx and ldy), complete on
       * return; false when the device declined (nothing written).
       * Collective over the butterfly's ranks.
       */
      bool mult_device(Trans op, int nrhs, const scalar_t* X, int ldx,
                       scalar_t* Y, int ldy, scalar_t alpha=scalar_t(1.),
                       scalar_t beta=scalar_t(0.));
      /**
       * GPU: the black box of the next compress(Amult) on the device
       * instead: Amult(op, nvec, X, Y, stream) writes Y = op(A) X (device
       * memory, this rank's rows, leading dimensions the rows), collective
       * over the butterfly's ranks.  It must outlive that compress; an empty
       * function clears it.  False when this build has no device black
       * boxes for scalar_t.
       */
      using device_mult_t = std::function
        <void(Trans op, int nvec, const scalar_t* X, scalar_t* Y, void* stream)>;
      bool set_device_mult(const device_mult_t& Amult);

      double get_stat(const std::string& name) const;

      void print_stats();

      void set_sampling_parameter(double sample_param);
      void set_BACA_block(int bsize);

      DistM_t dense(const BLACSGrid* g) const;

      DenseM_t redistribute_2D_to_1D(const DistM_t& R2D,
                                     const std::vector<int>& dist) const;
      void redistribute_2D_to_1D(scalar_t a, const DistM_t& R2D,
                                 scalar_t b, DenseM_t& R1D,
                                 const std::vector<int>& dist) const;
      void redistribute_1D_to_2D(const DenseM_t& S1D, DistM_t& S2D,
                                 const std::vector<int>& dist) const;

    private:
      F2Cptr lr_bf_ = nullptr;     // Butterfly handle returned by Fortran code
      F2Cptr options_ = nullptr;   // options structure returned by Fortran code
      F2Cptr stats_ = nullptr;     // statistics structure returned by Fortran code
      F2Cptr msh_ = nullptr;       // mesh structure returned by Fortran code
      F2Cptr kerquant_ = nullptr;  // kernel quantities structure returned by Fortran code
      F2Cptr ptree_ = nullptr;     // borrowed alias of process_tree_.get()
      std::shared_ptr<void> process_tree_; // owns process tree and BLACS grids
      MPI_Fint Fcomm_ = 0;        // the fortran MPI communicator
      const MPIComm* c_ = nullptr;
      int rows_ = 0, cols_ = 0, lrows_ = 0, lcols_ = 0;
      std::vector<int> rdist_, cdist_;  // begin rows/cols of each rank
      bool gpu_ = false;  // applied on the GPU: gpu_call_lock
      // set_device_blocks' callback (a bpack::device_blocks_t, of the
      // internal BPACKWrapper.hpp; ButterflyPACK holds a pointer to it)
      std::shared_ptr<void> dblocks_;
      // set_device_mult's black box (ButterflyPACK holds a pointer to it)
      std::shared_ptr<device_mult_t> dmult_;

      void set_dist();

      void clear();
      void options_init(const opts_t& opts);
      void share_process_tree(const BPACKMatrix<scalar_t>& A,
                              const BPACKMatrix<scalar_t>& B);

      void set_extraction_meta_1grid(const VecVec_t& I, const VecVec_t& J,
                                     ExtractionMeta& e,
                                     int Nalldat_loc, int* pmaps) const;
    };

    template<typename integer_t> DenseMatrix<int>
    get_odiag_neighbors(int knn, const CSRGraph<integer_t>& gAB,
                        const CSRGraph<integer_t>& gA,
                        const CSRGraph<integer_t>& gB);
    /**
     * As get_odiag_neighbors, the rows shared out over comm's ranks and
     * the lists gathered on every rank.  Collective over comm.
     */
    template<typename integer_t> DenseMatrix<int>
    get_odiag_neighbors(int knn, const CSRGraph<integer_t>& gAB,
                        const CSRGraph<integer_t>& gA,
                        const CSRGraph<integer_t>& gB, const MPIComm& comm);

  } // end namespace bpack
} // end namespace strumpack

#endif // STRUMPACK_BUTTERFLY_MATRIX_HPP
