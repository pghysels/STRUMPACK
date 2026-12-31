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
 * five (5) year renewals, the U.S. Government igs granted for itself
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
#ifndef FRONTAL_MATRIX_MPI_HPP
#define FRONTAL_MATRIX_MPI_HPP

#include "Front.hpp"

#include <map>
#include "misc/MPIWrapper.hpp"
#include "dense/DistributedMatrix.hpp"

namespace strumpack {

  // Where extract_2d spends its time, this process, summed over every call
  // (all fronts, all blocks).  children: the subtrees' get_submatrix_2d
  // (a compressed child serves its F22 there); allreduce: the grid-id
  // all-reduce, the first collective over the whole front communicator, so
  // ranks arriving unevenly pool their wait here; sparse: extracting the
  // sparse matrix's entries; pack/a2a/unpack: the redistribution around them.
  struct Extract2dProfile {
    double children = 0, allreduce = 0, sparse = 0, pack = 0,
      a2a = 0, unpack = 0;
    double calls = 0;
    // inside a compressed child's extract_CB_sub_matrix_2d: mapping the
    // parent's indices into the update set and making the blocks; serving
    // the blocks from the child's F22 (extract_elements, the H2 wrapper
    // and its scatter included); the repack and all-to-all around it (an H2
    // child serving its parts whole, extract_CB_parts: the first two only)
    double cb_find = 0, cb_extract = 0, cb_repack = 0, cb_route = 0;
    // the entries requested (each call's blocks, every rank of the front
    // passes the same ones), the blocks, and the part of them a compressed
    // child served (its update set's share, this rank's calls)
    double entries = 0, blocks = 0, cb_entries = 0;
    // the sketched blocks (FrontHODLRMPI::extract_sketch_2d): the children's
    // and the sparse matrix's pieces, sketching them, the two all-to-alls,
    // the owners' sums; the calls, the requests, their blocks' entries and
    // the sketch values this rank sent
    double sk_children = 0, sk_sparse = 0, sk_sketch = 0, sk_route = 0,
      sk_add = 0, sk_calls = 0, sk_requests = 0, sk_entries = 0, sk_sent = 0;
  };
  inline Extract2dProfile& extract2d_profile() {
    static Extract2dProfile p;
    return p;
  }

  template<typename scalar_t,typename integer_t> class FrontBLRMPI;
  namespace BLR {
    template<typename scalar_t> class BLRMatrixMPI;
  }

  template<typename scalar_t,typename integer_t>
  class FrontMPI : public Front<scalar_t,integer_t> {
    using SpMat_t = CompressedSparseMatrix<scalar_t,integer_t>;
    using FMPI_t = FrontMPI<scalar_t,integer_t>;
    using FBLRMPI_t = FrontBLRMPI<scalar_t,integer_t>;
    using F_t = Front<scalar_t,integer_t>;
    using DenseM_t = DenseMatrix<scalar_t>;
    using DistM_t = DistributedMatrix<scalar_t>;
    using DistMW_t = DistributedMatrixWrapper<scalar_t>;
    using BLRMPI_t = BLR::BLRMatrixMPI<scalar_t>;
    using Opts_t = SPOptions<scalar_t>;
    using Vec_t = std::vector<std::size_t>;
    using VecVec_t = std::vector<std::vector<std::size_t>>;

  public:
    FrontMPI(integer_t sep, integer_t sep_begin,
             integer_t sep_end, std::vector<integer_t>& upd,
             const MPIComm& comm, int P);

    FrontMPI(const FrontMPI&) = delete;
    FrontMPI& operator=(FrontMPI const&) = delete;
    virtual ~FrontMPI() = default;

    virtual void sample_CB(const DistM_t& R, DistM_t& Sr,
                           DistM_t& Sc, F_t* pa) const {}
    virtual void sample_CB(Trans op, const DistM_t& R,
                           DistM_t& Sr, F_t* pa) const {};

    void sample_CB(const Opts_t& opts, const DistM_t& R,
                   DistM_t& Sr, DistM_t& Sc,
                   const DenseM_t& seqR, DenseM_t& seqSr,
                   DenseM_t& seqSc, F_t* pa) override {
      sample_CB(R, Sr, Sc, pa);
    }
    void sample_CB(Trans op, const DistM_t& R, DistM_t& S,
                   const DenseM_t& Rseq, DenseM_t& Sseq,
                   F_t* pa) const override {
      sample_CB(op, R, S, pa);
    }

    virtual integer_t maximum_rank(int task_depth) const override;

    void extract_2d(const SpMat_t& A, const VecVec_t& I, const VecVec_t& J,
                    std::vector<DistMW_t>& B, bool skip_sparse=false) const;
    void get_submatrix_2d(const VecVec_t& I, const VecVec_t& J,
                          std::vector<DistM_t>& Bdist,
                          std::vector<DenseM_t>& Bseq) const override;
    void extract_CB_sub_matrix(const Vec_t& I, const Vec_t& J,
                               DenseM_t& B, int task_depth) const override {};
    virtual void extract_CB_sub_matrix_2d(const Vec_t& I, const Vec_t& J,
                                          DistM_t& B) const {};
    virtual void extract_CB_sub_matrix_2d(const VecVec_t& I, const VecVec_t& J,
                                          std::vector<DistM_t>& B) const;

    void extend_add_b(DistM_t& b, DistM_t& bupd,
                      const DistM_t& CBl, const DistM_t& CBr,
                      const DenseM_t& seqCBl, const DenseM_t& seqCBr) const;
    void extract_b(const DistM_t& b, const DistM_t& bupd,
                   DistM_t& CBl, DistM_t& CBr,
                   DenseM_t& seqCBl, DenseM_t& seqCBr) const;

    void extend_add_copy_from_buffers(DistM_t& F11, DistM_t& F12,
                                      DistM_t& F21, DistM_t& F22,
                                      scalar_t** pbuf, const FMPI_t* pa)
      const override;
    void extend_add_column_copy_to_buffers(const DistM_t& CB,
                                           const DenseM_t& seqCB,
                                           std::vector<std::vector<scalar_t>>& sbuf,
                                           const FMPI_t* pa) const override;
    void extend_add_column_copy_from_buffers(DistM_t& B, DistM_t& Bupd,
                                             scalar_t** pbuf, const FMPI_t* pa)
      const override;
    void extract_column_copy_to_buffers(const DistM_t& b, const DistM_t& bupd,
                                        int ch_master,
                                        std::vector<std::vector<scalar_t>>& sbuf,
                                        const FMPI_t* pa) const override;
    void extract_column_copy_from_buffers(const DistM_t& b, DistM_t& CB,
                                          DenseM_t& seqCB,
                                          std::vector<scalar_t*>& pbuf,
                                          const FMPI_t* pa) const override;
    void skinny_ea_to_buffers(const DistM_t& S,
                              const DenseM_t& seqS,
                              std::vector<std::vector<scalar_t>>& sbuf,
                              const FMPI_t* pa) const override;
    void skinny_ea_from_buffers(DistM_t& S, scalar_t** pbuf,
                                const FMPI_t* pa) const override;

    void extract_from_R2D(const DistM_t& R, DistM_t& cR, DenseM_t& seqcR,
                          const FMPI_t* pa, bool visit) const override;

    bool visit(const F_t* ch) const;
    bool visit(const std::unique_ptr<F_t>& ch) const;
    int master(const F_t* ch) const;
    int master(const std::unique_ptr<F_t>& ch) const;

    // void barrier_world() const override {}

    MPIComm& Comm() { return grid()->Comm(); }
    const MPIComm& Comm() const { return grid()->Comm(); }
    BLACSGrid* grid() override { return &blacs_grid_; }
    const BLACSGrid* grid() const override { return &blacs_grid_; }
    int P() const override { return grid()->P(); }

    virtual long long factor_nonzeros(int task_depth=0) const override;
    virtual long long dense_factor_nonzeros(int task_depth=0) const override;
    virtual std::string type() const override { return "FrontMPI"; }

    // (the children this rank works on only: a sibling is kept for the
    // extend-add, and another rank's sequential child is not built here)
    void coordinate_indices(const Opts_t& opts,
                            std::vector<integer_t>& idx) const override {
      if (visit(lchild_)) lchild_->coordinate_indices(opts, idx);
      if (visit(rchild_)) rchild_->coordinate_indices(opts, idx);
    }
    virtual bool isMPI() const override { return true; }

    void partition_fronts(const Opts_t& opts, const SpMat_t& A,
                          IndexWindow<integer_t>& sorder,
                          bool is_root=true, int task_depth=0) override;

  protected:
    BLACSGrid blacs_grid_;     // 2D processor grid

    // receive sizes for the extend_add_b/extract_b exchanges, per
    // number of right-hand sides, reused for repeated solves
    mutable std::map<int,std::vector<int>> ea_b_rsizes_, ex_b_rsizes_;

    void reset_solve_caches() override {
      ea_b_rsizes_.clear();
      ex_b_rsizes_.clear();
      F_t::reset_solve_caches();
    }

    virtual long long node_factor_nonzeros() const override;

    // extract_2d's two routes, after the blocks' grids (bgrid) are known
    void extract_2d_whole(const SpMat_t& A, const VecVec_t& I,
                          const VecVec_t& J, std::vector<DistMW_t>& B,
                          const std::vector<int>& bgrid,
                          bool skip_sparse) const;
    void extract_2d_tiles(const SpMat_t& A, const VecVec_t& I,
                          const VecVec_t& J, std::vector<DistMW_t>& B,
                          const std::vector<int>& bgrid, std::size_t ssize,
                          bool skip_sparse) const;

    using F_t::lchild_;
    using F_t::rchild_;

    // suppress warnings
    using F_t::sample_CB;
    using F_t::get_submatrix_2d;

    template<typename _scalar_t,typename _integer_t> friend class ExtendAdd;
  };

} // end namespace strumpack

#endif //FRONTAL_MATRIX_MPI_HPP
