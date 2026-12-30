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
#ifndef FRONTAL_MATRIX_GPU_HPP
#define FRONTAL_MATRIX_GPU_HPP

#include "FrontLossy.hpp"
#include "dense/GPUWrapper.hpp"

// The solve of a subtree on the device needs MAGMA's variable-size
// batched triangular solves.
#if defined(STRUMPACK_USE_MAGMA) && defined(STRUMPACK_USE_CUDA)
#define STRUMPACK_FRONTGPU_DEVICE_SOLVE
#endif

namespace strumpack {

  template<typename scalar_t, typename integer_t> class LevelInfo;

  template<typename scalar_t,typename integer_t> class FrontGPU
    : public Front<scalar_t,integer_t> {
    using F_t = Front<scalar_t,integer_t>;
    using FG_t = FrontGPU<scalar_t,integer_t>;
    using DenseM_t = DenseMatrix<scalar_t>;
    using DenseMW_t = DenseMatrixWrapper<scalar_t>;
    using SpMat_t = CompressedSparseMatrix<scalar_t,integer_t>;
    using Opts_t = SPOptions<scalar_t>;
    using LInfo_t = LevelInfo<scalar_t,integer_t>;

  public:
    FrontGPU(integer_t sep, integer_t sep_begin, integer_t sep_end,
                     std::vector<integer_t>& upd);
    ~FrontGPU();

    void release_work_memory() override;

    void extend_add_to_dense(DenseM_t& paF11, DenseM_t& paF12,
                             DenseM_t& paF21, DenseM_t& paF22,
                             const F_t* p, int task_depth) override;

    ReturnCode multifrontal_factorization(const SpMat_t& A,
                                          const SPOptions<scalar_t>& opts,
                                          int etree_level=0,
                                          int task_depth=0) override;

    // A compressed (HODLR or H2) parent reads this front's contribution
    // block by entries and by products, after the factorization, from
    // the copy on the host that a subtree root keeps (as FrontDense).
    void extract_CB_sub_matrix(const std::vector<std::size_t>& I,
                               const std::vector<std::size_t>& J,
                               DenseM_t& B, int task_depth) const override;
    void extract_CB_sub_matrix_blocks
    (const std::vector<std::vector<std::size_t>>& I,
     const std::vector<std::vector<std::size_t>>& J,
     std::vector<DenseM_t>& Bseq, int task_depth) const override;
    void extract_CB_sub_matrix_blocks
    (const std::vector<std::vector<std::size_t>>& I,
     const std::vector<std::vector<std::size_t>>& J,
     std::vector<DenseMW_t>& Bseq, int task_depth) const override;
    // (as the extraction reads it: the subtree root's F22, on the host;
    // none while it is on the device)
    const DenseM_t* host_CB() const override {
      return dCB_.size() ? nullptr : &F22_;
    }
    // an H2 parent on the GPU reads the subtree root's CB on the device:
    // its entries (extract_CB_sub_matrix_blocks) and its parts' sketches
    void keep_CB_on_device(bool keep) override { keep_CB_on_device_ = keep; }
    bool has_device_CB() const override { return dCB_.size() != 0; }
    bool sketch_device_CB(bool transposed,
                          const std::vector<CBSketchPart>& parts,
                          std::vector<scalar_t>& out,
                          std::vector<std::size_t>& off) const override;
    bool sketch_device_CB_into
    (bool transposed, const std::vector<CBSketchPart>& parts,
     const std::vector<CBSketchTarget>& targets) const override;
    bool extract_CB_sub_matrix_blocks_into
    (const std::vector<std::vector<std::size_t>>& I,
     const std::vector<std::vector<std::size_t>>& J,
     const std::vector<CBBlockTarget>& targets) const override;
    void sample_CB(const Opts_t& opts, const DenseM_t& R,
                   DenseM_t& Sr, DenseM_t& Sc, F_t* pa, int task_depth)
      override;
    void sample_CB(Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa,
                   int task_depth=0) const override;
    void sample_CB_to_F11(Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa,
                          int task_depth=0) const override;
    void sample_CB_to_F12(Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa,
                          int task_depth=0) const override;
    void sample_CB_to_F21(Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa,
                          int task_depth=0) const override;
    void sample_CB_to_F22(Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa,
                          int task_depth=0) const override;

    std::string type() const override { return "FrontGPU"; }
    bool compressed_CB() const override { return false; }
    bool isGPU() const override { return true; }

#if defined(STRUMPACK_USE_MPI)
    void
    extend_add_copy_to_buffers(std::vector<std::vector<scalar_t>>& sbuf,
                               const FrontMPI<scalar_t,integer_t>* pa)
      const override;
    void
    extadd_blr_copy_to_buffers(std::vector<std::vector<scalar_t>>& sbuf,
                               const FrontBLRMPI<scalar_t,integer_t>* pa)
      const override;
    void
    extadd_blr_copy_to_buffers_col(std::vector<std::vector<scalar_t>>& sbuf,
                                   const FrontBLRMPI<scalar_t,integer_t>* pa,
                                   integer_t begin_col, integer_t end_col,
                                   const Opts_t& opts)
      const override;
#endif

    scalar_t* get_device_F22(scalar_t* dF22) override;

#if defined(STRUMPACK_FRONTGPU_DEVICE_SOLVE)
    // A subtree root whose factors stayed on the device (see
    // multifrontal_factorization) solves its whole subtree there; any
    // other front solves on the host, as Front does.
    void forward_multifrontal_solve(DenseM_t& b, DenseM_t* work,
                                    int etree_level=0,
                                    int task_depth=0) const override;
    void backward_multifrontal_solve(DenseM_t& y, DenseM_t* work,
                                     int etree_level=0,
                                     int task_depth=0) const override;
    using F_t::forward_multifrontal_solve;
    using F_t::backward_multifrontal_solve;
#endif

  private:
    std::unique_ptr<scalar_t[]> host_factors_;
    // --h2_compress_factors (bitcomp_tolerance): F12 and F21 on the
    // host compressed, then F12_ and F21_ are empty and host_factors_
    // holds F11 alone (of the whole level, on the level's first front)
    BitcompPanel<scalar_t> cF12_, cF21_;
    void compress_panels(double tol);
    // with the host codec, then host_F11_only
    static void compress_level(LInfo_t& L, double tol);
    // the level's host copy, F11, F12, F21 a front in a row, cut to the
    // F11 blocks once the panels are compressed
    static void host_F11_only(LInfo_t& L);
#if defined(STRUMPACK_USE_CUDA) && defined(STRUMPACK_USE_BITCOMP)
    // compress_level on the device, for a level factored at dlev (F11,
    // F12, F21 a front in a row) and not yet on the host: the panels by
    // Bitcomp's batched codec, only the compressed bytes copied back
    // (into cF12_ and cF21_), and F11 cut to its blocks, through the
    // pinned halves (m entries each), as host_F11_only leaves it; with
    // keep (the device solve's) also kept there, with F11 and the pivots
    // (dpiv), one store a group of the level.  False, with no store added
    // and the level at dlev as it was, when it cannot (device memory):
    // the caller then drops keep, or copies the level over and uses
    // compress_level.
    static bool compress_level_device
    (LInfo_t& L, double tol, const scalar_t* dlev, const int* dpiv,
     std::vector<gpu::DeviceMemory<char>>* keep, gpu::Stream& stream,
     scalar_t* pinned, std::size_t m);
#endif
    long long node_factor_nonzeros() const override;
    // (the CB: on the host, or left on the device for an H2 parent and
    // brought to the host when another reader asks, CB_to_host)
    mutable std::unique_ptr<scalar_t[]> host_Schur_;
    DenseMW_t F11_, F12_, F21_;
    mutable DenseMW_t F22_;
    bool keep_CB_on_device_ = false;
    mutable gpu::DeviceMemory<scalar_t> dCB_;
    void CB_to_host() const;
    // sketch_device_CB(_into): into out from off[q], or with targets added
    // into them
    bool sketch_CB_parts(bool transposed, const std::vector<CBSketchPart>& parts,
                         std::vector<scalar_t>* out, std::vector<std::size_t>* off,
                         const std::vector<CBSketchTarget>* targets) const;
    std::vector<int> pivot_mem_;
    int* piv_ = nullptr;

#if defined(STRUMPACK_FRONTGPU_DEVICE_SOLVE)
    // On a subtree root whose factors fit: the factors and pivots of all
    // its fronts, as they were factored, kept for the solve (the host
    // copy is made as before).  Each front of the subtree points into it.
    gpu::DeviceMemory<char> dev_factors_;
    scalar_t* dfac_ = nullptr;   // this front's F11, F12, F21, in a row
    int* dpiv_ = nullptr;
    // --h2_compress_factors: the subtree's factors kept compressed instead
    // (compress_level_device), the levels' stores on the subtree root;
    // dfac_ is then F11 alone, and the panels are this front's chunks in
    // them, laid out as cF12_ and cF21_ are
    std::vector<gpu::DeviceMemory<char>> dev_levels_;
    const char *dF12c_ = nullptr, *dF21c_ = nullptr;
    bool device_kept() const
    { return dev_factors_.size() || !dev_levels_.empty(); }
  public:
    bool solves_on_device() const override
    { return device_kept() && !dsolve_failed_; }
  private:
    // the batches of the subtree's solve, made at its first solve
    struct DeviceSolve;
    mutable std::unique_ptr<DeviceSolve> dsolve_;
    mutable bool dsolve_failed_ = false;   // (then on the host)
    void device_solve(bool forward, DenseM_t& b, DenseM_t* work) const;
#endif

    FrontGPU(const FrontGPU&) = delete;
    FrontGPU& operator=(FrontGPU const&) = delete;

    void front_assembly(const SpMat_t& A, LInfo_t& L,
                        char* hea_mem, char* dea_mem);
    void factor_small_fronts(LInfo_t& L, gpu::FrontData<scalar_t>* fdata,
                             int* dinfo, const SPOptions<scalar_t>& opts);

    ReturnCode split_smaller(const SpMat_t& A, const SPOptions<scalar_t>& opts,
                             int etree_level=0, int task_depth=0);
    ReturnCode factor_node(const SPOptions<scalar_t>& opts, int task_depth);

    void fwd_solve_phase2(DenseM_t& b, DenseM_t& bupd,
                          int etree_level, int task_depth) const override;
    void bwd_solve_phase1(DenseM_t& y, DenseM_t& yupd,
                          int etree_level, int task_depth) const override;

    ReturnCode node_inertia(integer_t& neg,
                            integer_t& zero,
                            integer_t& pos) const override;

    using F_t::lchild_;
    using F_t::rchild_;
    using F_t::dim_sep;
    using F_t::dim_upd;

    // suppress warnings
    using F_t::extend_add_to_dense;
    using F_t::sample_CB;

    template<typename T,typename I> friend class LevelInfo;
  };

} // end namespace strumpack

#endif // FRONTAL_MATRIX_GPU_HPP
