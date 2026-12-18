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
/*! \file BPACKWrapper.hpp
 * \brief Interface to Yang Liu's Fortran ButterflyPACK: HODLR, butterfly
 * and H2.
 */
#ifndef STRUMPACK_BPACK_WRAPPER_HPP
#define STRUMPACK_BPACK_WRAPPER_HPP

#include <cassert>
#include <complex>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include "dense/DenseMatrix.hpp"
#include "misc/MPIWrapper.hpp"
typedef void* F2Cptr;
typedef void* C2Fptr;

namespace strumpack {
  namespace bpack {

    template<typename scalar_t> void BPACK_createptree
    (int& P, int* groups, MPI_Fint comm, F2Cptr& ptree);

    template<typename scalar_t> void BPACK_createoptions(F2Cptr& options);

    template<typename scalar_t> void BPACK_copyoptions(F2Cptr& in, F2Cptr& out);

    template<typename scalar_t> void BPACK_printoptions(F2Cptr& options, F2Cptr& ptree);

    template<typename scalar_t> void BPACK_printstats(F2Cptr& stats, F2Cptr& ptree);

    template<typename scalar_t> void BPACK_createstats(F2Cptr& stats);

    template<typename scalar_t> void BPACK_set_D_option
    (F2Cptr options, const std::string& opt, double v);

    template<typename scalar_t> void BPACK_set_I_option
    (F2Cptr options, const std::string& opt, int v);

    /**
     * Possible values:
     *
     *  Time_Fill, Time_Factor, Time_Solve, Time_Sblock, Time_Inv,
     *  Time_SMW, Time_RedistB, Time_RedistV, Time_C_Mult,
     *  Time_Direct_LU, Time_Add_Multiply, Time_Multiply, Time_XLUM,
     *  Time_Split, Time_Comm, Time_Idle
     *
     *  Flop_Fill, Flop_Factor, Flop_Solve, Flop_C_Mult
     *
     *  Mem_Factor, Mem_Fill, Mem_Sblock, Mem_SMW, Mem_Direct_inv,
     *  Mem_Direct_for, Mem_int_vec, Mem_Comp_for
     *
     *  Rank_max
     */
    template<typename scalar_t> double BPACK_get_stat
    (F2Cptr stats, const std::string& name);

    template<typename scalar_t,
             typename real_t = typename RealType<scalar_t>::value_type>
    void BPACK_construct_init
    (int N, int d, real_t* data, int* nns, int lvls, int* tree, int* perm,
     int& lrow, F2Cptr& ho_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncDistmn)(int*, int*, double*, C2Fptr),
     void (*C_FuncNearFar)(int*, int*, int*, C2Fptr), C2Fptr fdata);

    template<typename scalar_t,
             typename real_t = typename RealType<scalar_t>::value_type>
    void BPACK_construct_init_Gram
    (int N, int d, real_t* data, int* nns, int lvls, int* tree, int* perm,
     int& lrow, F2Cptr& ho_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncZmn)(int*, int*, scalar_t*, C2Fptr),
     void (*C_FuncZmnBlock)
     (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
      int* allrows, int* allcols, scalar_t* alldat_loc,
      int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
      C2Fptr elems), C2Fptr fdata);

    template<typename scalar_t> void BPACK_construct_element_compute
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncZmn)(int*, int*, scalar_t*, C2Fptr),
     void (*C_FuncZmnBlock)
     (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
      int* allrows, int* allcols, scalar_t* alldat_loc,
      int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
      C2Fptr elems), C2Fptr K);

    // Sketched blocks for an H2 (format 7) whose entries come through the
    // collective block callback: request n asks for Y_n = Omega_n A(rows,
    // columns), sketchdim[n] x colids[n] on its owner, Omega_n given by
    // omegaidx[n] (row, destination, value) triplets, 1-based
    // (BPACK_wrapper.h).  Set before BPACK_construct_element_compute; the
    // transposed callback serves Y_n = Omega_n A(columns, rows)^T, which a
    // nonsymmetric H2 needs as well.
    template<typename scalar_t> using BPACK_sketch_fn = void (*)
      (int* Nsketch, int* Nallrows, int* Nallcols, std::int64_t* Nallomega,
       std::int64_t* Nalldat_loc, int* allrows, int* allcols, int* rowids,
       int* colids, int* sketchdim, int* omegaidx, int* omega_row,
       int* omega_dest, double* omega_val, scalar_t* alldat_loc, int* pgids,
       int* Npmap, int* pmaps, C2Fptr fdata);
    template<typename scalar_t> void BPACK_set_sketch_callbacks
    (F2Cptr& ho_bf, BPACK_sketch_fn<scalar_t> sketch,
     BPACK_sketch_fn<scalar_t> sketch_transposed);
    // A sketch callback that adds on the device, tried first by a GPU H2
    // on one rank (c_bpack_func_zmn_sketch_device, BPACK_wrapper.h): one
    // orientation's requests, Y_n added into dout[n] (device memory,
    // leading dimension ldo[n], zeroed), done = 1 when every request was
    // added (complete on return), else 0 with nothing written.
    template<typename scalar_t> using BPACK_sketch_device_fn = void (*)
      (int* Nsketch, int* Nallrows, int* Nallcols, std::int64_t* Nallomega,
       int* allrows, int* allcols, int* rowids, int* colids, int* sketchdim,
       int* omegaidx, int* omega_row, int* omega_dest, double* omega_val,
       void** dout, std::int64_t* ldo, int* transposed, void* stream,
       int* done, C2Fptr fdata);
    template<typename scalar_t> void BPACK_set_sketch_device_callback
    (F2Cptr& ho_bf, BPACK_sketch_device_fn<scalar_t> sketch);
    // The same for the blocks' entries (c_bpack_func_zmn_block_device):
    // block n's K(rows, columns) added into dout[n] (leading dimension
    // ldo[n], zeroed), done as for the sketches.
    template<typename scalar_t> using BPACK_block_device_fn = void (*)
      (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
       int* allrows, int* allcols, int* rowids, int* colids, void** dout,
       std::int64_t* ldo, void* stream, int* done, C2Fptr fdata);
    template<typename scalar_t> void BPACK_set_block_device_callback
    (F2Cptr& ho_bf, BPACK_block_device_fn<scalar_t> blocks);

    template<typename scalar_t> void BPACK_construct_matvec_compute
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*matvec)
     (char const*, int*, int*, int*, const scalar_t*, scalar_t*, C2Fptr),
     C2Fptr fdata);

    template<typename scalar_t>
    void LRBF_construct_init
    (int M, int N, int& lrows, int& lcols, int* nsr, int* nnsc,
     F2Cptr rmsh, F2Cptr cmsh, F2Cptr& lr_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncDistmn)(int*, int*, double*, C2Fptr),
     void (*C_FuncNearFar)(int*, int*, int*, C2Fptr), C2Fptr fdata);

    template<typename scalar_t> void LRBF_construct_matvec_compute
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& stats, F2Cptr& msh,
     F2Cptr& kerquant, F2Cptr& ptree, void (*matvec)
     (const char*, int*, int*, int*, const scalar_t*,
      scalar_t*, C2Fptr, scalar_t*, scalar_t*), C2Fptr fdata);

    template<typename scalar_t> void BPACK_set_entry_addend
    (F2Cptr& kerquant, F2Cptr& lr_bf, F2Cptr& ptree);

    template<typename scalar_t> void BPACK_clear_entry_addend(F2Cptr& kerquant);

    template<typename scalar_t> void LRBF_schur_deterministic
    (F2Cptr& lr_bf21, F2Cptr& lr_bf12, F2Cptr& ho_bf11, F2Cptr& options11,
     F2Cptr& stats11, F2Cptr& ptree11, F2Cptr& lr_bf, F2Cptr& options,
     F2Cptr& stats, F2Cptr& ptree);

    template<typename scalar_t> void LRBF_construct_element_compute
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& stats, F2Cptr& msh,
     F2Cptr& kerquant, F2Cptr& ptree, void (*element)
     (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
      int* allrows, int* allcols, scalar_t* alldat_loc,
      int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
      C2Fptr elems), C2Fptr fdata);

    /**
     * The process-wide profile of serving entries out of compressed H2s
     * (ButterflyPACK's batched extraction): 8 step seconds, route-MPI
     * seconds, entries computed, bytes routed, calls.  Local, not collective.
     */
    template<typename scalar_t> void BPACK_get_extraction_profile(double* vals);

    /**
     * A butterfly matvec on device-resident vectors: Y = op(A) X with X and Y
     * already in GPU memory, the factors and sweep plans held on the device
     * between calls.  Returns false when the backend declines (no GPU, no room,
     * or a case its sweep does not handle), and the caller uses its host path.
     * Needed by the Schur sampling chain, which applies F12, F11's inverse and
     * F21 in turn: with host intermediates each stage pays a transfer.
     */
    template<typename scalar_t> bool BPACK_bf_gpu_mult
    (char op, const scalar_t* X, int ldX, scalar_t* Y, int ldY, int rhs,
     F2Cptr bf, F2Cptr ptree, double* flops);

    /** Release what a butterfly holds on the device; call before the block goes. */
    template<typename scalar_t> void BPACK_bf_gpu_release(F2Cptr bf);

    /**
     * Device memory from the backend's own arena, in matrix entries.  The arena
     * holds most of the device, so a separate allocation would compete with it;
     * these let a caller keep intermediates on the GPU without that fight.
     * `alloc` yields nullptr when there is no room.
     */
    template<typename scalar_t> scalar_t* BPACK_gpu_workspace_alloc(std::int64_t elements);
    template<typename scalar_t> void BPACK_gpu_workspace_free(scalar_t* ptr);
    template<typename scalar_t> void BPACK_gpu_workspace_copy
    (scalar_t* device, scalar_t* host, std::int64_t elements, bool to_device);

    template<typename scalar_t> void BPACK_extract_elements
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& msh, F2Cptr& stats,
     F2Cptr& ptree, int Ninter, int Nallrows, int Nallcols,
     std::int64_t Nalldat_loc, int* allrows, int* allcols, scalar_t* alldat_loc,
     int* rowidx, int* colidx, int* pgidx, int Npmap, int* pmaps);

    // The sketched blocks Y_n = Omega_n A(rows, columns), or with transposed
    // Omega_n A(columns, rows)^T, each to one rank (pgidx and pmaps of 1 x 1
    // grids), Omega_n given by omegaidx[n] (row, destination, value)
    // triplets, 1-based (c_bpack_extractsketch_bridge, BPACK_wrapper.h).  A
    // partial H2 sketches its Schur complement as it computes it.
    template<typename scalar_t> void BPACK_extract_sketches
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& msh, F2Cptr& stats,
     F2Cptr& ptree, int Nsketch, int Nallrows, int Nallcols,
     std::int64_t Nallomega, std::int64_t Nalldat_loc, int* allrows,
     int* allcols, int* rowidx, int* colidx, int* sketchdim, int* omegaidx,
     int* omega_row, int* omega_dest, double* omega_val, scalar_t* alldat_loc,
     int* pgidx, int Npmap, int* pmaps, bool transposed);
    // The same sketches of a partial H2 on one rank, added into device
    // outputs (c_bpack_extractsketch_device): Y_n into dout[n] (leading
    // dimension ldo[n]), its column j into column dcols[c_n + j]; false when
    // the matrix declined (nothing written).
    template<typename scalar_t> bool BPACK_extract_sketches_device
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& ptree, int Nsketch, int Nallrows,
     int Nallcols, std::int64_t Nallomega, int* allrows, int* allcols,
     int* rowidx, int* colidx, int* sketchdim, int* omegaidx, int* omega_row,
     int* omega_dest, double* omega_val, bool transposed, void** dout,
     std::int64_t* ldo, int* dcols, void* stream);
    // A partial H2's blocks on one rank added into device outputs
    // (c_bpack_extractelement_device): block n's entry (i, j) into dout[n]
    // at (drows[r_n + i], dcols[c_n + j]); false when it declined.
    template<typename scalar_t> bool BPACK_extract_elements_device
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& ptree, int Ninter, int Nallrows,
     int Nallcols, int* allrows, int* allcols, int* rowidx, int* colidx,
     void** dout, std::int64_t* ldo, int* drows, int* dcols, void* stream);

    template<typename scalar_t> void LRBF_extract_elements
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& msh, F2Cptr& stats,
     F2Cptr& ptree, int Ninter, int Nallrows, int Nallcols,
     std::int64_t Nalldat_loc, int* allrows, int* allcols, scalar_t* alldat_loc,
     int* rowidx, int* colidx, int* pgidx, int Npmap, int* pmaps);

    // A butterfly's blocks on one process added into device memory
    // (c_bf_extractelement_device), placed as BPACK_extract_elements_device
    // places them; false when it declined (nothing written).
    template<typename scalar_t> bool LRBF_extract_elements_device
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& ptree, int Ninter,
     int* allrows, int* allcols, int* rowidx, int* colidx, void** dout,
     std::int64_t* ldo, int* drows, int* dcols, void* stream);

    // One block a butterfly's GPU block evaluator asks for: out (device
    // memory, leading dimension ld) = A(rows, cols), m x n, rows and cols
    // the butterfly's 0-based ones (host arrays).
    struct DeviceBlockRequest {
      int m = 0, n = 0;
      std::int64_t ld = 0;
      void* out = nullptr;
      const std::int64_t* rows = nullptr;
      const std::int64_t* cols = nullptr;
    };
    using device_blocks_t = std::function
      <void(const std::vector<DeviceBlockRequest>&, void* stream)>;
    // f fills the blocks of the next construction from entries
    // (c_bf_set_gpu_block_evaluator with host ids; *f must outlive it);
    // false when this build has no GPU evaluators for scalar_t.
    template<typename scalar_t> bool LRBF_set_device_blocks
    (F2Cptr& lr_bf, const device_blocks_t* f);

    // A butterfly's black box on the device for its construction from
    // matvecs (c_bf_set_gpu_matvec): fn(op, nin, nout, nvec, x, y, stream,
    // user) writes y = op(A) x, device memory, leading dimensions nin and
    // nout; fn null clears it.  False when this build has no device black
    // boxes for scalar_t.
    using device_matvec_fn = void (*)(char, int, int, int, const void*, void*,
                                      void*, void*);
    template<typename scalar_t> bool LRBF_set_device_matvec
    (F2Cptr& lr_bf, device_matvec_fn fn, void* user);
    // y = alpha op(A) x + beta y, x and y device memory (c_bf_gpu_mult),
    // complete on return; false when the device declined (nothing written).
    template<typename scalar_t> bool LRBF_mult_device
    (F2Cptr& lr_bf, F2Cptr& ptree, char op, int nrhs, const scalar_t* x,
     int ldx, scalar_t* y, int ldy, scalar_t alpha, scalar_t beta);

    template<typename scalar_t> void BPACK_deletestats(F2Cptr&);

    template<typename scalar_t> void BPACK_deleteproctree(F2Cptr&);

    // Process trees contain communicators and BLACS grids, but no matrix
    // data.  Share them explicitly between blocks with the same ordered
    // communicator: a front's F11, F22, F12 and F21 had one each, and a
    // rank keeps hundreds of fronts while MPICH allows ~4096 communicators.
    template<typename scalar_t> std::shared_ptr<void>
    BPACK_shared_process_tree(const MPIComm& comm) {
      int P = comm.size();
      std::vector<int> groups(P);
      std::iota(groups.begin(), groups.end(), 0);
      F2Cptr tree = nullptr;
      BPACK_createptree<scalar_t>
        (P, groups.data(), MPI_Comm_c2f(comm.comm()), tree);
      return std::shared_ptr<void>(tree, [](void* p) {
        BPACK_deleteproctree<scalar_t>(p);
      });
    }

    template<typename scalar_t> void BPACK_deletemesh(F2Cptr&);

    template<typename scalar_t> void BPACK_deletekernelquant(F2Cptr&);

    template<typename scalar_t> void BPACK_delete(F2Cptr&);

    template<typename scalar_t> void LRBF_deletebf(F2Cptr&);

    template<typename scalar_t> void BPACK_deleteoptions(F2Cptr&);

    template<typename scalar_t> void BPACK_mult
    (char op, const scalar_t* X, scalar_t* Y, int Xlrows, int Ylrows, int cols,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree);

    template<typename scalar_t> void LRBF_mult
    (char op, const scalar_t* X, scalar_t* Y, int Xlrows, int Ylrows, int cols,
     F2Cptr lr_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree);

    template<typename scalar_t> void BPACK_factor
    (F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree, F2Cptr msh);

    template<typename scalar_t> void BPACK_solve
    (scalar_t* X, const scalar_t* B, int lrows, int rhs,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree);

    template<typename scalar_t> void BPACK_inv_mult
    (char op, const scalar_t* B, scalar_t* X, int Xlrows, int Blrows, int rhs,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree);
    // X = op(A)^{-1} B on device vectors for an H2 factorized on the GPU
    // (c_bpack_inv_mult_device, collective): B and X device memory, lrows x
    // rhs at leading dimensions ldb and ldx, B written on `stream`, X
    // complete on return; perm (may be null, the same on every rank): row i
    // of the H2's global order is the caller's row perm[i] - 1, the caller's
    // rows split over the ranks as the H2's are.  False on every rank when
    // ButterflyPACK declined (nothing written).
    template<typename scalar_t> bool BPACK_inv_mult_device
    (char op, const scalar_t* B, int ldb, scalar_t* X, int ldx, int lrows,
     int rhs, const int* perm, void* stream, F2Cptr ho_bf, F2Cptr options,
     F2Cptr stats, F2Cptr ptree);

    // The partial factorization (ButterflyPACK's H2_partial = the number of
    // leading points forming F11): factor eliminates F11 only, and the
    // object then serves the Schur complement CB = F22 - F21 F11^-1 F12 of
    // the trailing N22 = N - H2_partial points.  It needs the production
    // configuration -- H2_use_sketch 2, H2_lazy_schur 2, LU for X_RR,
    // H2_unstructured 1 and a nonsymmetric factorization -- which
    // validate_h2_backend_selection enforces; any H2_ID_proxy mode works.

    // the F22 part of the forward solve; the state it leaves is what
    // BPACK_partial_backward reads, for the same right-hand side count
    template<typename scalar_t> void BPACK_partial_forward
    (scalar_t* out2, const scalar_t* b, int lrows, int n22, int rhs,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree);

    // the F11 part of the solution, from the F22 part the parent solved
    template<typename scalar_t> void BPACK_partial_backward
    (scalar_t* x, const scalar_t* x2, int lrows, int n22, int rhs,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree);

    // one block of the CB, by 1-based indices into the N22 x N22 matrix
    template<typename scalar_t> void BPACK_partial_schur_extract
    (scalar_t* out, const int* rows, int nrows, const int* cols, int ncols,
     F2Cptr ho_bf, F2Cptr options);

    // y2 = CB x2, the whole N22 x ncol product
    template<typename scalar_t> void BPACK_partial_schur_mult
    (scalar_t* y2, const scalar_t* x2, int n22, int ncol,
     F2Cptr ho_bf, F2Cptr options);

    // the CB's own storage, once the parent has read it
    template<typename scalar_t> void BPACK_partial_schur_release
    (F2Cptr ho_bf, F2Cptr options);

    int LRBF_treeindex_merged2child(int idx_merge);

  } // end namespace bpack
} // end namespace strumpack

#endif // STRUMPACK_BPACK_WRAPPER_HPP
