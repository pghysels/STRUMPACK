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
#ifndef FRONT_HPP
#define FRONT_HPP

#include <cstdint>
#include <iostream>
#include <vector>
#include <cmath>
#include <typeinfo>

#include "StrumpackParameters.hpp"
#include "misc/TaskTimer.hpp"
#include "dense/DenseMatrix.hpp"
#include "sparse/CompressedSparseMatrix.hpp"
#include "sparse/IndexWindow.hpp"
#include "BLR/BLRMatrix.hpp"
#if defined(_OPENMP)
#include "omp.h"
#endif
#if defined(STRUMPACK_USE_MPI)
#include "dense/DistributedMatrix.hpp"
#include "BLR/BLRMatrixMPI.hpp"
#endif

namespace strumpack {

  template<typename scalar_t,typename integer_t> class FrontMPI;
  template<typename scalar_t,typename integer_t> class FrontBLRMPI;

  struct FrontGraph;    // SyntheticCoords.hpp


  // A dense child's part in one sketch request of an H2 parent
  // (FrontH2Only::extract_sketch, Front::sketch_device_CB): the output's
  // columns and the side W is over, as positions in the child's
  // contribution block, and W's entries by their row of the sketch
  // (wptr: d+1 starts; witem: the W-side position each multiplies).
  struct CBSketchPart {
    int d = 0;
    std::vector<int> yidx, widx, wptr, witem;
    std::vector<double> wval;
  };
  // Where such a part's sketch goes when the parent keeps its sketch on
  // the device: column y added into column cols[y] of the d x n block at p
  // (column major, leading dimension ld).
  struct CBSketchTarget {
    void* p = nullptr;
    std::int64_t ld = 0;
    std::vector<int> cols;
  };
  // Where a parent's block kept on the device is (column major at p,
  // leading dimension ld): a child adds its entries there.
  struct CBBlockTarget {
    void* p = nullptr;
    std::int64_t ld = 0;
  };

  template<typename scalar_t,typename integer_t> class Front {
    using DenseM_t = DenseMatrix<scalar_t>;
    using DenseMW_t = DenseMatrixWrapper<scalar_t>;
    using SpMat_t = CompressedSparseMatrix<scalar_t,integer_t>;
    using F_t = Front<scalar_t,integer_t>;
    using Opts_t = SPOptions<scalar_t>;
    using BLRM_t = BLR::BLRMatrix<scalar_t>;
#if defined(STRUMPACK_USE_MPI)
    using DistM_t = DistributedMatrix<scalar_t>;
    using FMPI_t = FrontMPI<scalar_t,integer_t>;
    using FBLRMPI_t = FrontBLRMPI<scalar_t,integer_t>;
    using BLRMPI_t = BLR::BLRMatrixMPI<scalar_t>;
#endif

  public:
    Front(F_t* lchild, F_t* rchild,
          integer_t sep, integer_t sep_begin,
          integer_t sep_end, std::vector<integer_t>& upd);
    virtual ~Front() = default;

    integer_t sep_begin() const { return sep_begin_; }
    integer_t sep_end() const { return sep_end_; }
    integer_t dim_sep() const { return sep_end_ - sep_begin_; }
    integer_t dim_upd() const { return upd_.size(); }
    integer_t dim_blk() const { return dim_sep() + dim_upd(); }
    const std::vector<integer_t>& upd() const { return upd_; }

    void draw(std::ostream& of, int etree_level=0) const;

    void find_upd_indices(const std::vector<std::size_t>& I,
                          std::vector<std::size_t>& lI,
                          std::vector<std::size_t>& oI) const;

    void upd_to_parent(const F_t* pa, std::size_t& upd2sep,
                       std::size_t* I) const;
    void upd_to_parent(const F_t* pa, std::size_t* I) const;
    std::vector<std::size_t> upd_to_parent(const F_t* pa,
                                           std::size_t& upd2sep) const;
    std::vector<std::size_t> upd_to_parent(const F_t* pa) const;

    virtual void release_work_memory() {
      VectorPool<scalar_t> workspace;
      release_work_memory(workspace);
    }
    virtual void release_work_memory(VectorPool<scalar_t>& workspace) {
      release_work_memory();
    }

    virtual ReturnCode
    multifrontal_factorization(const SpMat_t& A, const Opts_t& opts,
                               int etree_level=0, int task_depth=0) {
      VectorPool<scalar_t> workspace;
      return factor(A, opts, workspace, etree_level, task_depth);
    }

      // TODO(Jie): make it pure virtual
      virtual ReturnCode
      multifrontal_factorization_symmetric(const SpMat_t& A, const Opts_t& opts,
                                           int etree_level=0, int task_depth=0) { abort(); };


    virtual ReturnCode factor(const SpMat_t& A, const Opts_t& opts,
                              VectorPool<scalar_t>& workspace,
                              int etree_level=0, int task_depth=0) {
      return multifrontal_factorization(A, opts, etree_level, task_depth);
    };

    virtual void delete_factors() {}

    /**
     * Make this the root front of a tree with Schur variables, which
     * form its separator. It is assembled but not factored, so that
     * its F11 block is the Schur complement onto them, and the solves
     * stop at it.
     */
    void set_schur_root() { schur_root_ = true; }

    /**
     * The Schur complement, the F11 block of the root front with
     * Schur variables (empty for front types without it). A
     * distributed front gathers it on the root of its communicator.
     */
    virtual DenseM_t schur_complement() const { return DenseM_t(); }

    /**
     * The solves of the root front with Schur variables. The forward
     * sweep condenses b onto them, in the rows of this front's
     * separator. With expand, the values of the Schur variables are
     * given in those rows, and the backward sweep then gives the
     * other variables.
     */
    void schur_solve(DenseM_t& b, bool expand) const;

    virtual void multifrontal_solve(DenseM_t& b) const;

    virtual void
    forward_multifrontal_solve(DenseM_t& b, DenseM_t* work,
                               int etree_level=0,
                               int task_depth=0) const;
    virtual void
    backward_multifrontal_solve(DenseM_t& y, DenseM_t* work,
                                int etree_level=0,
                                int task_depth=0) const;

    void fwd_solve_phase1(DenseM_t& b, DenseM_t& bupd, DenseM_t* work,
                          int etree_level, int task_depth) const;
    virtual
    void fwd_solve_phase2(DenseM_t& b, DenseM_t& bupd,
                          int etree_level, int task_depth) const {};
    void bwd_solve_phase2(DenseM_t& y, DenseM_t& yupd, DenseM_t* work,
                          int etree_level, int task_depth) const;
    virtual
    void bwd_solve_phase1(DenseM_t& y, DenseM_t& yupd,
                          int etree_level, int task_depth) const {};

    ReturnCode inertia(integer_t& neg,
                       integer_t& zero,
                       integer_t& pos) const;
    ReturnCode subnormals(std::size_t& ns, std::size_t& nz) const;
    ReturnCode pivot_growth(scalar_t& pgL, scalar_t& pgU) const;


    virtual std::size_t get_device_F22_worksize() {
      return dim_upd()*dim_upd();
    }
    virtual scalar_t* get_device_F22(scalar_t*) {
      std::cerr << "ERROR get_device_F22 not implemented for this front type"
                << std::endl;;
      assert(false);
      return nullptr;
    }

    void extend_add(DenseM_t& F11, DenseM_t& F12,
                    DenseM_t& F21, DenseM_t& F22,
                    DenseM_t& CB, const F_t* p) {
      const std::size_t pdsep = F11.rows();
      const std::size_t dupd = CB.rows();
      std::size_t upd2sep;
      auto I = upd_to_parent(p, upd2sep);
#if defined(STRUMPACK_USE_OPENMP_TASKLOOP)
#pragma omp taskloop default(shared) grainsize(64)
#endif
      for (std::size_t c=0; c<dupd; c++) {
        auto pc = I[c];
        if (pc < pdsep) {
          for (std::size_t r=0; r<upd2sep; r++)
            F11(I[r],pc) += CB(r,c);
          for (std::size_t r=upd2sep; r<dupd; r++)
            F21(I[r]-pdsep,pc) += CB(r,c);
        } else {
          for (std::size_t r=0; r<upd2sep; r++)
            F12(I[r],pc-pdsep) += CB(r, c);
          for (std::size_t r=upd2sep; r<dupd; r++)
            F22(I[r]-pdsep,pc-pdsep) += CB(r,c);
        }
      }
      STRUMPACK_FLOPS((is_complex<scalar_t>()?2:1) * dupd * dupd);
      STRUMPACK_FULL_RANK_FLOPS((is_complex<scalar_t>()?2:1) * dupd * dupd);
    }

    virtual void
    extend_add_to_dense(DenseM_t& paF11, DenseM_t& paF12,
                        DenseM_t& paF21, DenseM_t& paF22,
                        const F_t* p, int task_depth) {
      assert(false);
    }
    virtual void
    extend_add_to_dense(DenseM_t& paF11, DenseM_t& paF12,
                        DenseM_t& paF21, DenseM_t& paF22,
                        const F_t* p, VectorPool<scalar_t>& workspace,
                        int task_depth) {
      extend_add_to_dense(paF11, paF12, paF21, paF22, p, task_depth);
    }

    // TODO(Jie): make it pure virtual
    /*
     * This is for symmetric
     */
    virtual void
    extend_add_to_dense(DenseM_t& paF11,
                        DenseM_t& paF21, DenseM_t& paF22,
                        const F_t* p, int task_depth) { abort(); }

    virtual void
    extend_add_to_blr(BLRM_t& paF11, BLRM_t& paF12,
                      BLRM_t& paF21, BLRM_t& paF22,
                      const F_t* p, VectorPool<scalar_t>& workspace,
                      int task_depth, const Opts_t& opts) {}
    virtual void
    extend_add_to_blr_col(BLRM_t& paF11, BLRM_t& paF12,
                          BLRM_t& paF21, BLRM_t& paF22,
                          const F_t* p,
                          integer_t begin_col, integer_t end_col,
                          int task_depth, const Opts_t& opts) {}

    virtual int random_samples() const { return 0; }

    // TODO why not const? HSS problem?
    virtual void
    sample_CB(const Opts_t& opts, const DenseM_t& R,
              DenseM_t& Sr, DenseM_t& Sc,
              F_t* parent, int task_depth=0) { assert(false); }
    virtual void
    sample_CB(Trans op, const DenseM_t& R, DenseM_t& S, F_t* parent,
              int task_depth=0) const { assert(false); }

    virtual void
    sample_CB_to_F11(Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa,
                     int task_depth=0) const {}
    virtual void
    sample_CB_to_F12(Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa,
                     int task_depth=0) const {}
    virtual void
    sample_CB_to_F21(Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa,
                     int task_depth=0) const {}
    virtual void
    sample_CB_to_F22(Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa,
                     int task_depth=0) const {}

    virtual void
    extract_CB_sub_matrix(const std::vector<std::size_t>& I,
                          const std::vector<std::size_t>& J,
                          DenseM_t& B, int task_depth) const = 0;

    virtual void
    extract_CB_sub_matrix_blocks(const std::vector<std::vector<std::size_t>>& I,
                                 const std::vector<std::vector<std::size_t>>& J,
                                 std::vector<DenseM_t>& Bseq, int task_depth) const;
    virtual void
    extract_CB_sub_matrix_blocks(const std::vector<std::vector<std::size_t>>& I,
                                 const std::vector<std::vector<std::size_t>>& J,
                                 std::vector<DenseMW_t>& Bseq, int task_depth) const;
    // the contribution block as a dense matrix on the host, its rows and
    // columns in the order of upd(), for a parent to read in place; null
    // when the front holds it otherwise
    virtual const DenseM_t* host_CB() const { return nullptr; }
    // A GPU front may leave its contribution block on the device for a
    // parent that reads it there (an H2 parent on the GPU), asked before
    // its factorization; has_device_CB() says whether it did.  Its other
    // readers bring it to the host first.
    virtual void keep_CB_on_device(bool) {}
    virtual bool has_device_CB() const { return false; }
    // With the CB on the device: part q's sketch (d x yidx.size(), column
    // major) into out from off[q] (CBSketchPart; transposed: W over the
    // CB's columns, the output's columns its rows); false without one.
    virtual bool sketch_device_CB(bool transposed,
                                  const std::vector<CBSketchPart>& parts,
                                  std::vector<scalar_t>& out,
                                  std::vector<std::size_t>& off) const {
      return false;
    }
    // The same with part q's sketch added into its device place
    // targets[q] instead (CBSketchTarget), complete on return; false
    // without the CB on the device or the memory for it (nothing written).
    virtual bool sketch_device_CB_into
    (bool transposed, const std::vector<CBSketchPart>& parts,
     const std::vector<CBSketchTarget>& targets) const {
      return false;
    }
    // The blocks CB(I[k], J[k]) (I, J: the parent's indices, as
    // extract_CB_sub_matrix_blocks) added into device blocks targets[k]
    // from a CB on the device, complete on return; false without one or
    // the memory for it (nothing written).
    virtual bool extract_CB_sub_matrix_blocks_into
    (const std::vector<std::vector<std::size_t>>& I,
     const std::vector<std::vector<std::size_t>>& J,
     const std::vector<CBBlockTarget>& targets) const {
      return false;
    }

    void extend_add_b(DenseM_t& b, DenseM_t& bupd,
                      const DenseM_t& CB, const F_t* pa) const;
    void extract_b(const DenseM_t& y, const DenseM_t& yupd,
                   DenseM_t& CB, const F_t* pa) const;

    virtual integer_t maximum_rank(int task_depth=0) const;
    virtual integer_t front_rank(int task_depth=0) const { return 0; }

    virtual long long factor_nonzeros(int task_depth=0) const;
    virtual long long dense_factor_nonzeros(int task_depth=0) const;
    virtual bool isHSS() const { return false; }
    virtual bool isMPI() const { return false; }
    virtual bool isGPU() const { return false; }
    virtual void print_rank_statistics(std::ostream &out) const {}
    virtual std::string type() const { return "Front"; }

    /**
     * Whether the contribution block is held in a compressed format
     * (not as a dense F22), so that a dense parent has to expand it.
     * Only meaningful while the contribution block exists: between
     * this front's factorization and release_work_memory().
     */
    virtual bool compressed_CB() const = 0;

    /**
     * Whether this subtree is solved on the device, as one batched
     * solve that copies its rows of b in and out. Such a subtree is
     * not solved concurrently with its sibling (fwd_solve_phase1,
     * bwd_solve_phase2).
     */
    virtual bool solves_on_device() const { return false; }

    /**
     * Append to idx the indices, in the reordered matrix, whose
     * coordinates (SPOptions::coordinates) the fronts of this subtree
     * that this rank works on will ask for, which is an H2 front's
     * separator and update set: the distributed solver fetches just
     * these from the ranks holding them.
     */
    virtual void coordinate_indices(const Opts_t& opts,
                                    std::vector<integer_t>& idx) const {
      if (lchild_) lchild_->coordinate_indices(opts, idx);
      if (rchild_) rchild_->coordinate_indices(opts, idx);
    }
    void append_front_indices(std::vector<integer_t>& idx) const {
      for (integer_t i=sep_begin_; i<sep_end_; i++) idx.push_back(i);
      idx.insert(idx.end(), upd_.begin(), upd_.end());
    }

    /**
     * This front's graph, over the front's own index space (the separator
     * first, then the update set), from which an H2 front computes
     * synthetic coordinates when the ordering carries no geometry
     * (SyntheticCoords.hpp).
     *
     * The mesh's graph, restricted to those indices: A over the separator
     * with the paths of length up to level+1 that run through the indices
     * this front has already eliminated, which is what connects an update
     * index that reaches the front only through the subtree's interior.
     * Not the elimination fill -- SyntheticCoords.hpp says why the fill is
     * the wrong metric even though it is the right nonzero pattern.  The
     * children's update sets are carried along, but only so that the
     * embedding can report when it has placed two sets apart that a
     * contribution block couples.
     */
    void front_graph(const SpMat_t& A, FrontGraph& g, int level=1) const;

    /**
     * The two halves of front_graph, so that a distributed front can put
     * the halves of the graph its ranks can see together.  front_edges
     * gives the directed edges whose row this rank holds -- the
     * proportional mapping does not promise one rank the whole front, and
     * a rank that assembled the graph from its own rows alone would get a
     * graph in pieces and never know (measured: the root front of 100^3
     * under METIS on 64 ranks came out as 2630 components instead of one).
     * assemble_front_graph turns a complete edge list into the graph.
     */
    void front_edges(const SpMat_t& A,
                     std::vector<std::pair<int,int>>& e, int level=1) const;
    void assemble_front_graph(std::vector<std::pair<int,int>>& e,
                              FrontGraph& g) const;

    virtual void
    partition_fronts(const Opts_t& opts, const SpMat_t& A,
                     IndexWindow<integer_t>& sorder,
                     bool is_root=true, int task_depth=0);
    void permute_CB(const IndexWindow<integer_t>& perm, int task_depth=0);

    int levels() const { return levels_; }
    integer_t max_dim_upd() const { return max_dim_upd_; }

    // compute levels() and max_dim_upd() of this front and of all its
    // descendants, to be called when the tree is complete
    void setup_subtree_dims() {
      levels_ = 1;
      max_dim_upd_ = dim_upd();
      for (auto ch : {lchild_.get(), rchild_.get()})
        if (ch) {
          ch->setup_subtree_dims();
          levels_ = std::max(levels_, ch->levels_ + 1);
          max_dim_upd_ = std::max(max_dim_upd_, ch->max_dim_upd_);
        }
    }

    void set_lchild(std::unique_ptr<F_t> ch) { lchild_ = std::move(ch); }
    void set_rchild(std::unique_ptr<F_t> ch) { rchild_ = std::move(ch); }

    virtual int P() const { return 1; }

    void get_level_fronts(std::vector<const F_t*>& ldata, int elvl, int l=0) const;
    void get_level_fronts(std::vector<F_t*>& ldata, int elvl, int l=0);

    void
    get_level_fronts_gpu(std::vector<std::vector<const F_t*>>& ldata, int l=0) const {
      if (!isGPU()) throw std::exception();
      if (lchild_) lchild_->get_level_fronts_gpu(ldata, l+1);
      if (rchild_) rchild_->get_level_fronts_gpu(ldata, l+1);
      ldata[l].push_back(this);
    }
    void
    get_level_fronts_gpu(std::vector<std::vector<F_t*>>& ldata, int l=0) {
      if (!isGPU()) throw std::exception();
      if (lchild_) lchild_->get_level_fronts_gpu(ldata, l+1);
      if (rchild_) rchild_->get_level_fronts_gpu(ldata, l+1);
      ldata[l].push_back(this);
    }

#if defined(STRUMPACK_USE_MPI)
    void schur_solve(DenseM_t& bloc, DistM_t* bdist, bool expand) const;

    virtual void
    multifrontal_solve(DenseM_t& bloc, DistM_t* bdist) const;

    virtual void
    forward_multifrontal_solve(DenseM_t& bloc, DistM_t* bdist,
                               DistM_t& bupd, DenseM_t& seqbupd,
                               int etree_level=0) const;
    virtual void
    backward_multifrontal_solve(DenseM_t& yloc, DistM_t* ydist,
                                DistM_t& yupd, DenseM_t& seqyupd,
                                int etree_level=0) const;

    virtual void
    sample_CB(Trans op, const DistM_t& R, DistM_t& S,
              const DenseM_t& seqR, DenseM_t& seqS, F_t* pa) const {
      sample_CB(op, seqR, seqS, pa);
    };
    virtual void
    sample_CB(const Opts_t& opts, const DistM_t& R,
              DistM_t& Sr, DistM_t& Sc, const DenseM_t& seqR,
              DenseM_t& seqSr, DenseM_t& seqSc, F_t* pa) {
      sample_CB(opts, seqR, seqSr, seqSc, pa, 0);
    }

    virtual void
    extend_add_copy_to_buffers(std::vector<std::vector<scalar_t>>& sbuf,
                               const FMPI_t* pa) const {
      std::cerr << "Front::extend_add_copy_to_buffers"
                << " not implemented for this front type: "
                << typeid(*this).name()
                << std::endl;
      abort();
    }
    virtual void
    extend_add_copy_from_buffers(DistM_t& F11, DistM_t& F12,
                                 DistM_t& F21, DistM_t& F22,
                                 scalar_t** pbuf, const FMPI_t* pa) const;

    virtual void
    extadd_blr_copy_to_buffers(std::vector<std::vector<scalar_t>>& sbuf,
                               const FBLRMPI_t* pa) const {
      std::cerr << "Front::extadd_blr_copy_to_buffers"
                << " not implemented for this front type: "
                << typeid(*this).name()
                << std::endl;
      abort();
    }
    virtual void
    extadd_blr_copy_to_buffers_col(std::vector<std::vector<scalar_t>>& sbuf,
                                   const FBLRMPI_t* pa,
                                   integer_t begin_col, integer_t end_col,
                                   const Opts_t& opts) const {
      std::cerr << "Front::extadd_blr_copy_to_buffers_col"
                << " not implemented for this front type: "
                << typeid(*this).name()
                << std::endl;
      abort();
    }
    virtual void
    extadd_blr_copy_from_buffers(BLRMPI_t& F11, BLRMPI_t& F12,
                                 BLRMPI_t& F21, BLRMPI_t& F22,
                                 scalar_t** pbuf, const FBLRMPI_t* pa) const;

    virtual void
    extadd_blr_copy_from_buffers_col(BLRMPI_t& F11, BLRMPI_t& F12,
                                     BLRMPI_t& F21, BLRMPI_t& F22,
                                     scalar_t** pbuf, const FBLRMPI_t* pa,
                                     integer_t begin_col, integer_t end_col) const;

    virtual void
    extend_add_column_copy_to_buffers(const DistM_t& CB, const DenseM_t& seqCB,
                                      std::vector<std::vector<scalar_t>>& sbuf,
                                      const FMPI_t* pa) const;
    virtual void
    extend_add_column_copy_from_buffers(DistM_t& B, DistM_t& Bupd,
                                        scalar_t** pbuf, const FMPI_t* pa) const;
    virtual void
    extract_column_copy_to_buffers(const DistM_t& b, const DistM_t& bupd,
                                   int ch_master,
                                   std::vector<std::vector<scalar_t>>& sbuf,
                                   const FMPI_t* pa) const;
    virtual void
    extract_column_copy_from_buffers(const DistM_t& b, DistM_t& CB,
                                     DenseM_t& seqCB,
                                     std::vector<scalar_t*>& pbuf,
                                     const FMPI_t* pa) const;
    virtual void
    skinny_ea_to_buffers(const DistM_t& S, const DenseM_t& seqS,
                         std::vector<std::vector<scalar_t>>& sbuf,
                         const FMPI_t* pa) const;
    virtual void
    skinny_ea_from_buffers(DistM_t& S, scalar_t** pbuf, const FMPI_t* pa) const;

    virtual void
    extract_from_R2D(const DistM_t& R, DistM_t& cR, DenseM_t& seqcR,
                     const FMPI_t* pa, bool visit) const;

    virtual void
    get_submatrix_2d(const std::vector<std::size_t>& I,
                     const std::vector<std::size_t>& J,
                     DistM_t& Bdist, DenseM_t& Bseq) const;
    virtual void
    get_submatrix_2d(const std::vector<std::vector<std::size_t>>& I,
                     const std::vector<std::vector<std::size_t>>& J,
                     std::vector<DistM_t>& Bdist,
                     std::vector<DenseM_t>& Bseq) const;

    // As a child of a distributed front whose blocks each lie whole on one
    // rank (FrontMPI::extract_2d): this front's part of block k, at the
    // update set's indices of I[k] and J[k] (find_upd_indices, both
    // nonempty), whole on this front's rank lands[k], B[k] there (empty on
    // the other ranks and for the other blocks), the rest of the block
    // neither formed nor sent.  Collective over this front's ranks.  Only
    // fronts with CB_parts(), which holds on every rank storing this front.
    virtual bool CB_parts() const { return false; }
    virtual void
    extract_CB_parts(const std::vector<std::vector<std::size_t>>& I,
                     const std::vector<std::vector<std::size_t>>& J,
                     const std::vector<int>& lands,
                     std::vector<DenseM_t>& B) const {}

    virtual BLACSGrid* grid() { return nullptr; }
    virtual const BLACSGrid* grid() const { return nullptr; }
#endif

  protected:
    integer_t sep_, sep_begin_, sep_end_;
    std::vector<integer_t> upd_;
    std::unique_ptr<F_t> lchild_, rchild_;
    int levels_ = 0;             // levels in the subtree of this front
    integer_t max_dim_upd_ = 0;  // largest dim_upd() in this subtree
    bool schur_root_ = false;

    // cached result of upd_to_parent, used in the solve phase
    mutable std::vector<std::size_t> upd2pa_;
    mutable std::size_t upd2pa_sep_ = 0;
    mutable const F_t* upd2pa_parent_ = nullptr;

    // forget the index maps and communication patterns cached by the
    // solve phase, which depend on the update indices
    virtual void reset_solve_caches() {
      upd2pa_.clear();
      upd2pa_sep_ = 0;
      upd2pa_parent_ = nullptr;
    }

    virtual long long node_factor_nonzeros() const {
      return dense_node_factor_nonzeros();
    }

    virtual void partition(const Opts_t& opts, const SpMat_t& A,
                           SepEntries<integer_t> sorder,
                           bool is_root=true, int task_depth=0);

    virtual ReturnCode node_inertia(integer_t& neg,
                                    integer_t& zero,
                                    integer_t& pos) const {
      return ReturnCode::INACCURATE_INERTIA;
    }

    virtual ReturnCode node_subnormals(std::size_t& ns,
                                       std::size_t& nz) const {
      return ReturnCode::INACCURATE_INERTIA;
    }
    virtual ReturnCode node_pivot_growth(scalar_t& pgL,
                                         scalar_t& pgU) const {
      return ReturnCode::INACCURATE_INERTIA;
    }

  private:
    Front(const Front&) = delete;
    Front& operator=(Front const&) = delete;

    virtual void draw_node(std::ostream& of, bool is_root) const;

    virtual long long dense_node_factor_nonzeros() const {
      long long dsep = dim_sep(), dupd = dim_upd();
      return dsep * (dsep + 2 * dupd);
    }
  };

} // end namespace strumpack

#endif // FRONT_HPP
