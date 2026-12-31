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

#include <cassert>
#include <complex>

#define OMPI_SKIP_MPICXX 1
#include <mpi.h>

#include "misc/TaskTimer.hpp"
#include "BPACKWrapper.hpp"
// ButterflyPACK 4.1.0 renamed the installed C interface header from
// C_BPACK_wrapper.h to BPACK_wrapper.h, so the precision-prefixed headers
// are now named [sdcz]BPACK_wrapper.h. The API is unchanged, 4.1.0 only adds
// new entry points, so picking the right header name is sufficient.
#if defined(__has_include) && __has_include("sBPACK_wrapper.h")
#include "sBPACK_wrapper.h"
#include "dBPACK_wrapper.h"
#include "cBPACK_wrapper.h"
#include "zBPACK_wrapper.h"
#else
#include "sC_BPACK_wrapper.h"
#include "dC_BPACK_wrapper.h"
#include "cC_BPACK_wrapper.h"
#include "zC_BPACK_wrapper.h"
#endif

namespace strumpack {
  namespace bpack {

    template<> void BPACK_createptree<float>
    (int& P, int* groups, MPI_Fint comm, F2Cptr& ptree) {
      TIMER_TIME(TaskType::CONSTRUCT_PTREE, 0, t_construct_h);
      s_c_bpack_createptree(&P, groups, &comm, &ptree);
    }
    template<> void BPACK_createptree<double>
    (int& P, int* groups, MPI_Fint comm, F2Cptr& ptree) {
      TIMER_TIME(TaskType::CONSTRUCT_PTREE, 0, t_construct_h);
      d_c_bpack_createptree(&P, groups, &comm, &ptree);
    }
    template<> void BPACK_createptree<std::complex<float>>
    (int& P, int* groups, MPI_Fint comm, F2Cptr& ptree) {
      TIMER_TIME(TaskType::CONSTRUCT_PTREE, 0, t_construct_h);
      c_c_bpack_createptree(&P, groups, &comm, &ptree);
    }
    template<> void BPACK_createptree<std::complex<double>>
    (int& P, int* groups, MPI_Fint comm, F2Cptr& ptree) {
      TIMER_TIME(TaskType::CONSTRUCT_PTREE, 0, t_construct_h);
      z_c_bpack_createptree(&P, groups, &comm, &ptree);
    }

    template<> void BPACK_createoptions<float>(F2Cptr& options) {
      s_c_bpack_createoption(&options);
    }
    template<> void BPACK_createoptions<double>(F2Cptr& options) {
      d_c_bpack_createoption(&options);
    }
    template<> void BPACK_createoptions<std::complex<float>>(F2Cptr& options) {
      c_c_bpack_createoption(&options);
    }
    template<> void BPACK_createoptions<std::complex<double>>(F2Cptr& options) {
      z_c_bpack_createoption(&options);
    }

    template<> void BPACK_copyoptions<float>(F2Cptr& in, F2Cptr& out) {
      s_c_bpack_copyoption(&in, &out);
    }
    template<> void BPACK_copyoptions<double>(F2Cptr& in, F2Cptr& out) {
      d_c_bpack_copyoption(&in, &out);
    }
    template<> void BPACK_copyoptions<std::complex<float>>(F2Cptr& in, F2Cptr& out) {
      c_c_bpack_copyoption(&in, &out);
    }
    template<> void BPACK_copyoptions<std::complex<double>>(F2Cptr& in, F2Cptr& out) {
      z_c_bpack_copyoption(&in, &out);
    }

    template<> void BPACK_printoptions<float>(F2Cptr& options, F2Cptr& ptree) {
      s_c_bpack_printoption(&options, &ptree);
    }
    template<> void BPACK_printoptions<double>(F2Cptr& options, F2Cptr& ptree) {
      d_c_bpack_printoption(&options, &ptree);
    }
    template<> void BPACK_printoptions<std::complex<float>>(F2Cptr& options, F2Cptr& ptree) {
      c_c_bpack_printoption(&options, &ptree);
    }
    template<> void BPACK_printoptions<std::complex<double>>(F2Cptr& options, F2Cptr& ptree) {
      z_c_bpack_printoption(&options, &ptree);
    }

    template<> void BPACK_printstats<float>(F2Cptr& stats, F2Cptr& ptree) {
      s_c_bpack_printstats(&stats, &ptree);
    }
    template<> void BPACK_printstats<double>(F2Cptr& stats, F2Cptr& ptree) {
      d_c_bpack_printstats(&stats, &ptree);
    }
    template<> void BPACK_printstats<std::complex<float>>(F2Cptr& stats, F2Cptr& ptree) {
      c_c_bpack_printstats(&stats, &ptree);
    }
    template<> void BPACK_printstats<std::complex<double>>(F2Cptr& stats, F2Cptr& ptree) {
      z_c_bpack_printstats(&stats, &ptree);
    }

    template<> void BPACK_createstats<float>(F2Cptr& stats) {
      s_c_bpack_createstats(&stats);
    }
    template<> void BPACK_createstats<double>(F2Cptr& stats) {
      d_c_bpack_createstats(&stats);
    }
    template<> void BPACK_createstats<std::complex<float>>(F2Cptr& stats) {
      c_c_bpack_createstats(&stats);
    }
    template<> void BPACK_createstats<std::complex<double>>(F2Cptr& stats) {
      z_c_bpack_createstats(&stats);
    }

    template<> void BPACK_set_D_option<float>
    (F2Cptr options, const std::string& opt, double v) {
      s_c_bpack_set_D_option(&options, opt.c_str(), v);
    }
    template<> void BPACK_set_D_option<double>
    (F2Cptr options, const std::string& opt, double v) {
      d_c_bpack_set_D_option(&options, opt.c_str(), v);
    }
    template<> void BPACK_set_D_option<std::complex<float>>
    (F2Cptr options, const std::string& opt, double v) {
      c_c_bpack_set_D_option(&options, opt.c_str(), v);
    }
    template<> void BPACK_set_D_option<std::complex<double>>
    (F2Cptr options, const std::string& opt, double v) {
      z_c_bpack_set_D_option(&options, opt.c_str(), v);
    }

    template<> void BPACK_set_I_option<float>
    (F2Cptr options, const std::string& opt, int v) {
      s_c_bpack_set_I_option(&options, opt.c_str(), v);
    }
    template<> void BPACK_set_I_option<double>
    (F2Cptr options, const std::string& opt, int v) {
      d_c_bpack_set_I_option(&options, opt.c_str(), v);
    }
    template<> void BPACK_set_I_option<std::complex<float>>
    (F2Cptr options, const std::string& opt, int v) {
      c_c_bpack_set_I_option(&options, opt.c_str(), v);
    }
    template<> void BPACK_set_I_option<std::complex<double>>
    (F2Cptr options, const std::string& opt, int v) {
      z_c_bpack_set_I_option(&options, opt.c_str(), v);
    }

    template<> void BPACK_get_extraction_profile<float>(double* vals) {
      s_c_bpack_get_extraction_profile(vals);
    }
    template<> void BPACK_get_extraction_profile<double>(double* vals) {
      d_c_bpack_get_extraction_profile(vals);
    }
    template<> void BPACK_get_extraction_profile<std::complex<float>>(double* vals) {
      c_c_bpack_get_extraction_profile(vals);
    }
    template<> void BPACK_get_extraction_profile<std::complex<double>>(double* vals) {
      z_c_bpack_get_extraction_profile(vals);
    }

    // The butterfly device matvec.  Only the double precision libraries (d and
    // z) have the butterfly GPU backend; single precision reports the decline
    // so the caller keeps its host path.
    template<> bool BPACK_bf_gpu_mult<float>
    (char, const float*, int, float*, int, int, F2Cptr, F2Cptr, double* flops) {
      if (flops) *flops = 0.0;
      return false;
    }
    template<> bool BPACK_bf_gpu_mult<double>
    (char op, const double* X, int ldX, double* Y, int ldY, int rhs,
     F2Cptr bf, F2Cptr ptree, double* flops) {
      int info = 1, nrhs = rhs, lx = ldX, ly = ldY;
      double alpha = 1.0, beta = 0.0, fl = 0.0;
      d_c_bf_gpu_mult(bf, ptree, &op, &nrhs, X, &lx, Y, &ly, &alpha, &beta, &fl, &info);
      if (flops) *flops = fl;
      return info == 0;
    }
    template<> bool BPACK_bf_gpu_mult<std::complex<float>>
    (char, const std::complex<float>*, int, std::complex<float>*, int, int, F2Cptr, F2Cptr,
     double* flops) {
      if (flops) *flops = 0.0;
      return false;
    }
    template<> bool BPACK_bf_gpu_mult<std::complex<double>>
    (char op, const std::complex<double>* X, int ldX, std::complex<double>* Y, int ldY,
     int rhs, F2Cptr bf, F2Cptr ptree, double* flops) {
      int info = 1, nrhs = rhs, lx = ldX, ly = ldY;
      std::complex<double> alpha = 1.0, beta = 0.0;
      double fl = 0.0;
      z_c_bf_gpu_mult(bf, ptree, &op, &nrhs, X, &lx, Y, &ly, &alpha, &beta, &fl, &info);
      if (flops) *flops = fl;
      return info == 0;
    }

    template<> void BPACK_bf_gpu_release<float>(F2Cptr bf) { s_c_bf_gpu_release(bf); }
    template<> void BPACK_bf_gpu_release<double>(F2Cptr bf) { d_c_bf_gpu_release(bf); }
    template<> void BPACK_bf_gpu_release<std::complex<float>>(F2Cptr bf) { c_c_bf_gpu_release(bf); }
    template<> void BPACK_bf_gpu_release<std::complex<double>>(F2Cptr bf) { z_c_bf_gpu_release(bf); }

    template<> float* BPACK_gpu_workspace_alloc<float>(std::int64_t n) {
      void* p = nullptr; s_c_bpack_gpu_workspace_alloc(&n, &p);
      return static_cast<float*>(p);
    }
    template<> double* BPACK_gpu_workspace_alloc<double>(std::int64_t n) {
      void* p = nullptr; d_c_bpack_gpu_workspace_alloc(&n, &p);
      return static_cast<double*>(p);
    }
    template<> std::complex<float>* BPACK_gpu_workspace_alloc<std::complex<float>>(std::int64_t n) {
      void* p = nullptr; c_c_bpack_gpu_workspace_alloc(&n, &p);
      return static_cast<std::complex<float>*>(p);
    }
    template<> std::complex<double>* BPACK_gpu_workspace_alloc<std::complex<double>>(std::int64_t n) {
      void* p = nullptr; z_c_bpack_gpu_workspace_alloc(&n, &p);
      return static_cast<std::complex<double>*>(p);
    }

    template<> void BPACK_gpu_workspace_free<float>(float* p) { s_c_bpack_gpu_workspace_free(p); }
    template<> void BPACK_gpu_workspace_free<double>(double* p) { d_c_bpack_gpu_workspace_free(p); }
    template<> void BPACK_gpu_workspace_free<std::complex<float>>(std::complex<float>* p) {
      c_c_bpack_gpu_workspace_free(p);
    }
    template<> void BPACK_gpu_workspace_free<std::complex<double>>(std::complex<double>* p) {
      z_c_bpack_gpu_workspace_free(p);
    }

    template<> void BPACK_gpu_workspace_copy<float>
    (float* d, float* h, std::int64_t n, bool to_device) {
      int t = to_device; s_c_bpack_gpu_workspace_copy(d, h, &n, &t);
    }
    template<> void BPACK_gpu_workspace_copy<double>
    (double* d, double* h, std::int64_t n, bool to_device) {
      int t = to_device; d_c_bpack_gpu_workspace_copy(d, h, &n, &t);
    }
    template<> void BPACK_gpu_workspace_copy<std::complex<float>>
    (std::complex<float>* d, std::complex<float>* h, std::int64_t n, bool to_device) {
      int t = to_device; c_c_bpack_gpu_workspace_copy(d, h, &n, &t);
    }
    template<> void BPACK_gpu_workspace_copy<std::complex<double>>
    (std::complex<double>* d, std::complex<double>* h, std::int64_t n, bool to_device) {
      int t = to_device; z_c_bpack_gpu_workspace_copy(d, h, &n, &t);
    }

    template<> double BPACK_get_stat<float>
    (F2Cptr stats, const std::string& name) {
      double val;
      s_c_bpack_getstats(&stats, name.c_str(), &val);
      return val;
    }
    template<> double BPACK_get_stat<double>
    (F2Cptr stats, const std::string& name) {
      double val;
      d_c_bpack_getstats(&stats, name.c_str(), &val);
      return val;
    }
    template<> double BPACK_get_stat<std::complex<float>>
    (F2Cptr stats, const std::string& name) {
      double val;
      c_c_bpack_getstats(&stats, name.c_str(), &val);
      return val;
    }
    template<> double BPACK_get_stat<std::complex<double>>
    (F2Cptr stats, const std::string& name) {
      double val;
      z_c_bpack_getstats(&stats, name.c_str(), &val);
      return val;
    }

    template<> void BPACK_construct_init<float,float>
    (int N, int d, float* data, int* nns, int lvls, int* tree, int* perm,
     int& lrow, F2Cptr& ho_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncDistmn)(int*, int*, double*, C2Fptr),
     void (*C_FuncNearFar)(int*, int*, int*, C2Fptr), C2Fptr fdata) {
      if (data)
        std::cerr << "ERROR: BPACK_construct_init does "
          "not support single precision" << std::endl;
      else
        s_c_bpack_construct_init
          (&N, &d, nullptr, nns, &lvls, tree, perm, &lrow, &ho_bf, &options,
           &stats, &msh, &kerquant, &ptree, C_FuncDistmn, C_FuncNearFar,
           fdata);
    }
    template<> void BPACK_construct_init<double,double>
    (int N, int d, double* data, int* nns, int lvls, int* tree, int* perm,
     int& lrow, F2Cptr& ho_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncDistmn)(int*, int*, double*, C2Fptr),
     void (*C_FuncNearFar)(int*, int*, int*, C2Fptr), C2Fptr fdata) {
      d_c_bpack_construct_init
        (&N, &d, data, nns, &lvls, tree, perm, &lrow, &ho_bf, &options,
         &stats, &msh, &kerquant, &ptree, C_FuncDistmn, C_FuncNearFar,
         fdata);
    }
    template<> void BPACK_construct_init<std::complex<float>,float>
    (int N, int d, float* data, int* nns, int lvls, int* tree,
     int* perm, int& lrow, F2Cptr& ho_bf, F2Cptr& options,
     F2Cptr& stats, F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncDistmn)(int*, int*, double*, C2Fptr),
     void (*C_FuncNearFar)(int*, int*, int*, C2Fptr), C2Fptr fdata) {
      if (data)
        std::cerr << "ERROR: BPACK_construct_init does "
          "not support single precision" << std::endl;
      else
        c_c_bpack_construct_init
          (&N, &d, nullptr, nns, &lvls, tree, perm, &lrow, &ho_bf, &options,
           &stats, &msh, &kerquant, &ptree, C_FuncDistmn,
           C_FuncNearFar, fdata);
    }
    template<> void BPACK_construct_init<std::complex<double>,double>
    (int N, int d, double* data, int* nns, int lvls, int* tree,
     int* perm, int& lrow, F2Cptr& ho_bf, F2Cptr& options,
     F2Cptr& stats, F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncDistmn)(int*, int*, double*, C2Fptr),
     void (*C_FuncNearFar)(int*, int*, int*, C2Fptr), C2Fptr fdata) {
      z_c_bpack_construct_init
        (&N, &d, data, nns, &lvls, tree, perm, &lrow, &ho_bf, &options,
         &stats, &msh, &kerquant, &ptree, C_FuncDistmn,
         C_FuncNearFar, fdata);
    }

    template<> void BPACK_construct_init_Gram<float,float>
    (int N, int d, float* data, int* nns, int lvls, int* tree, int* perm,
     int& lrow, F2Cptr& ho_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncZmn)(int*, int*, float*, C2Fptr),
     void (*C_FuncZmnBlock)
     (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
      int* allrows, int* allcols, float* alldat_loc,
      int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
      C2Fptr elems), C2Fptr fdata) {
      if (data) {
        std::cerr << "ERROR: BPACK_construct_init_Gram "
          "does not support single precision" << std::endl;
      } else
        s_c_bpack_construct_init_gram
          (&N, &d, nullptr, nns, &lvls, tree, perm, &lrow, &ho_bf, &options,
           &stats, &msh, &kerquant, &ptree, C_FuncZmn, C_FuncZmnBlock, fdata);
    }
    template<> void BPACK_construct_init_Gram<double,double>
    (int N, int d, double* data, int* nns, int lvls, int* tree, int* perm,
     int& lrow, F2Cptr& ho_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncZmn)(int*, int*, double*, C2Fptr),
     void (*C_FuncZmnBlock)
     (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
      int* allrows, int* allcols, double* alldat_loc,
      int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
      C2Fptr elems), C2Fptr fdata) {
      d_c_bpack_construct_init_gram
        (&N, &d, data, nns, &lvls, tree, perm, &lrow, &ho_bf, &options,
         &stats, &msh, &kerquant, &ptree, C_FuncZmn, C_FuncZmnBlock, fdata);
    }
    template<> void BPACK_construct_init_Gram<std::complex<float>,float>
    (int N, int d, float* data, int* nns, int lvls, int* tree,
     int* perm, int& lrow, F2Cptr& ho_bf, F2Cptr& options,
     F2Cptr& stats, F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncZmn)(int*, int*, std::complex<float>*, C2Fptr),
     void (*C_FuncZmnBlock)
     (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
      int* allrows, int* allcols, std::complex<float>* alldat_loc,
      int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
      C2Fptr elems), C2Fptr fdata) {
      if (data)
        std::cerr << "ERROR: BPACK_construct_init_Gram "
          "does not support single precision" << std::endl;
      else
        c_c_bpack_construct_init_gram
          (&N, &d, nullptr, nns, &lvls, tree, perm, &lrow, &ho_bf, &options,
           &stats, &msh, &kerquant, &ptree,
           reinterpret_cast<
           void(*)(int*, int*, _Complex float*, C2Fptr)>(C_FuncZmn),
           reinterpret_cast<
           void(*)(int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
                   int* allrows, int* allcols, _Complex float* alldat_loc,
                   int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
                   C2Fptr elems)>(C_FuncZmnBlock), fdata);
    }
    template<> void BPACK_construct_init_Gram<std::complex<double>,double>
    (int N, int d, double* data, int* nns, int lvls, int* tree,
     int* perm, int& lrow, F2Cptr& ho_bf, F2Cptr& options,
     F2Cptr& stats, F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncZmn)(int*, int*, std::complex<double>*, C2Fptr),
     void (*C_FuncZmnBlock)
     (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
      int* allrows, int* allcols, std::complex<double>* alldat_loc,
      int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
      C2Fptr elems), C2Fptr fdata) {
      z_c_bpack_construct_init_gram
        (&N, &d, data, nns, &lvls, tree, perm, &lrow, &ho_bf, &options,
         &stats, &msh, &kerquant, &ptree,
         reinterpret_cast<
         void(*)(int*, int*, _Complex double*, C2Fptr)>(C_FuncZmn),
         reinterpret_cast<
         void(*)(int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
                 int* allrows, int* allcols, _Complex double* alldat_loc,
                 int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
                 C2Fptr elems)>(C_FuncZmnBlock), fdata);
    }


    template<> void BPACK_construct_element_compute<float>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncZmn)(int*, int*, float*, C2Fptr),
     void (*C_FuncZmnBlock)
     (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
      int* allrows, int* allcols, float* alldat_loc,
      int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
      C2Fptr elems), C2Fptr fdata) {
      s_c_bpack_construct_element_compute
        (&ho_bf, &options, &stats, &msh, &kerquant, &ptree,
         C_FuncZmn, C_FuncZmnBlock, fdata);
    }
    template<> void BPACK_construct_element_compute<double>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncZmn)(int*, int*, double*, C2Fptr),
     void (*C_FuncZmnBlock)
     (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
      int* allrows, int* allcols, double* alldat_loc,
      int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
      C2Fptr elems), C2Fptr fdata) {
      d_c_bpack_construct_element_compute
        (&ho_bf, &options, &stats, &msh, &kerquant, &ptree,
         C_FuncZmn, C_FuncZmnBlock, fdata);
    }
    template<> void BPACK_construct_element_compute<std::complex<float>>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncZmn)(int*, int*, std::complex<float>*, C2Fptr),
     void (*C_FuncZmnBlock)
     (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
      int* allrows, int* allcols, std::complex<float>* alldat_loc,
      int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
      C2Fptr elems), C2Fptr fdata) {
      c_c_bpack_construct_element_compute
        (&ho_bf, &options, &stats, &msh, &kerquant, &ptree,
         reinterpret_cast<
         void(*)(int*, int*, _Complex float*, C2Fptr)>(C_FuncZmn),
         reinterpret_cast<
         void(*)(int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
                 int* allrows, int* allcols, _Complex float* alldat_loc,
                 int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
                 C2Fptr elems)>(C_FuncZmnBlock),
         fdata);
    }
    template<> void BPACK_construct_element_compute<std::complex<double>>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncZmn)(int*, int*, std::complex<double>*, C2Fptr),
     void (*C_FuncZmnBlock)
     (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
      int* allrows, int* allcols, std::complex<double>* alldat_loc,
      int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
      C2Fptr elems), C2Fptr fdata) {
      z_c_bpack_construct_element_compute
        (&ho_bf, &options, &stats, &msh, &kerquant, &ptree,
         reinterpret_cast<
         void(*)(int*, int*, _Complex double*, C2Fptr)>(C_FuncZmn),
         reinterpret_cast<
         void(*)(int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
                 int* allrows, int* allcols, _Complex double* alldat_loc,
                 int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
                 C2Fptr elems)>(C_FuncZmnBlock),
         fdata);
    }

    template<> void BPACK_set_sketch_callbacks<float>
    (F2Cptr& ho_bf, BPACK_sketch_fn<float> sketch,
     BPACK_sketch_fn<float> sketch_transposed) {
      s_c_bpack_set_sketch_callback(&ho_bf, sketch);
      s_c_bpack_set_sketch_transpose_callback(&ho_bf, sketch_transposed);
    }
    template<> void BPACK_set_sketch_callbacks<double>
    (F2Cptr& ho_bf, BPACK_sketch_fn<double> sketch,
     BPACK_sketch_fn<double> sketch_transposed) {
      d_c_bpack_set_sketch_callback(&ho_bf, sketch);
      d_c_bpack_set_sketch_transpose_callback(&ho_bf, sketch_transposed);
    }
    template<> void BPACK_set_sketch_callbacks<std::complex<float>>
    (F2Cptr& ho_bf, BPACK_sketch_fn<std::complex<float>> sketch,
     BPACK_sketch_fn<std::complex<float>> sketch_transposed) {
      using fn = c_c_bpack_func_zmn_sketch;
      c_c_bpack_set_sketch_callback(&ho_bf, reinterpret_cast<fn>(sketch));
      c_c_bpack_set_sketch_transpose_callback
        (&ho_bf, reinterpret_cast<fn>(sketch_transposed));
    }
    template<> void BPACK_set_sketch_callbacks<std::complex<double>>
    (F2Cptr& ho_bf, BPACK_sketch_fn<std::complex<double>> sketch,
     BPACK_sketch_fn<std::complex<double>> sketch_transposed) {
      using fn = z_c_bpack_func_zmn_sketch;
      z_c_bpack_set_sketch_callback(&ho_bf, reinterpret_cast<fn>(sketch));
      z_c_bpack_set_sketch_transpose_callback
        (&ho_bf, reinterpret_cast<fn>(sketch_transposed));
    }

    // (the device callback's arguments are the same in every precision)
    template<> void BPACK_set_sketch_device_callback<float>
    (F2Cptr& ho_bf, BPACK_sketch_device_fn<float> sketch) {
      s_c_bpack_set_sketch_device_callback(&ho_bf, sketch);
    }
    template<> void BPACK_set_sketch_device_callback<double>
    (F2Cptr& ho_bf, BPACK_sketch_device_fn<double> sketch) {
      d_c_bpack_set_sketch_device_callback(&ho_bf, sketch);
    }
    template<> void BPACK_set_sketch_device_callback<std::complex<float>>
    (F2Cptr& ho_bf, BPACK_sketch_device_fn<std::complex<float>> sketch) {
      c_c_bpack_set_sketch_device_callback(&ho_bf, sketch);
    }
    template<> void BPACK_set_sketch_device_callback<std::complex<double>>
    (F2Cptr& ho_bf, BPACK_sketch_device_fn<std::complex<double>> sketch) {
      z_c_bpack_set_sketch_device_callback(&ho_bf, sketch);
    }
    template<> void BPACK_set_block_device_callback<float>
    (F2Cptr& ho_bf, BPACK_block_device_fn<float> blocks) {
      s_c_bpack_set_block_device_callback(&ho_bf, blocks);
    }
    template<> void BPACK_set_block_device_callback<double>
    (F2Cptr& ho_bf, BPACK_block_device_fn<double> blocks) {
      d_c_bpack_set_block_device_callback(&ho_bf, blocks);
    }
    template<> void BPACK_set_block_device_callback<std::complex<float>>
    (F2Cptr& ho_bf, BPACK_block_device_fn<std::complex<float>> blocks) {
      c_c_bpack_set_block_device_callback(&ho_bf, blocks);
    }
    template<> void BPACK_set_block_device_callback<std::complex<double>>
    (F2Cptr& ho_bf, BPACK_block_device_fn<std::complex<double>> blocks) {
      z_c_bpack_set_block_device_callback(&ho_bf, blocks);
    }

    template<> void BPACK_construct_matvec_compute<float>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& stats, F2Cptr& msh,
     F2Cptr& kerquant, F2Cptr& ptree, void (*matvec)
     (char const*, int*, int*, int*, const float*, float*, C2Fptr),
     C2Fptr fdata) {
      s_c_bpack_construct_matvec_compute
        (&ho_bf, &options, &stats, &msh, &kerquant, &ptree, matvec, fdata);
    }
    template<> void BPACK_construct_matvec_compute<double>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& stats, F2Cptr& msh,
     F2Cptr& kerquant, F2Cptr& ptree, void (*matvec)
     (char const*, int*, int*, int*, const double*, double*, C2Fptr),
     C2Fptr fdata) {
      d_c_bpack_construct_matvec_compute
        (&ho_bf, &options, &stats, &msh, &kerquant, &ptree, matvec, fdata);
    }
    template<> void BPACK_construct_matvec_compute<std::complex<float>>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& stats, F2Cptr& msh,
     F2Cptr& kerquant, F2Cptr& ptree, void (*matvec)
     (char const*, int*, int*, int*, const std::complex<float>*,
      std::complex<float>*, C2Fptr), C2Fptr fdata) {
      c_c_bpack_construct_matvec_compute
        (&ho_bf, &options, &stats, &msh, &kerquant, &ptree,
         reinterpret_cast<
         void(*)(char const*, int*, int*, int*, const _Complex float*,
                 _Complex float*, C2Fptr)>(matvec), fdata);
    }
    template<> void BPACK_construct_matvec_compute<std::complex<double>>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& stats, F2Cptr& msh,
     F2Cptr& kerquant, F2Cptr& ptree, void (*matvec)
     (char const*, int*, int*, int*, const std::complex<double>*,
      std::complex<double>*, C2Fptr), C2Fptr fdata) {
      z_c_bpack_construct_matvec_compute
        (&ho_bf, &options, &stats, &msh, &kerquant, &ptree,
         reinterpret_cast<
         void(*)(char const*, int*, int*, int*, const _Complex double*,
                 _Complex double*, C2Fptr)>(matvec), fdata);
    }

    template<> void LRBF_construct_init<float>
    (int M, int N, int& lrows, int& lcols, int* nnsr, int* nnsc,
     F2Cptr rmsh, F2Cptr cmsh, F2Cptr& lr_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncDistmn)(int*, int*, double*, C2Fptr),
     void (*C_FuncNearFar)(int*, int*, int*, C2Fptr), C2Fptr fdata) {
      s_c_bf_construct_init
        (&M, &N, &lrows, &lcols, nnsr, nnsc, &rmsh, &cmsh, &lr_bf, &options,
         &stats, &msh, &kerquant, &ptree, C_FuncDistmn, C_FuncNearFar,
         fdata);
    }
    template<> void LRBF_construct_init<double>
    (int M, int N, int& lrows, int& lcols, int* nnsr, int* nnsc,
     F2Cptr rmsh, F2Cptr cmsh, F2Cptr& lr_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncDistmn)(int*, int*, double*, C2Fptr),
     void (*C_FuncNearFar)(int*, int*, int*, C2Fptr), C2Fptr fdata) {
      d_c_bf_construct_init
        (&M, &N, &lrows, &lcols, nnsr, nnsc, &rmsh, &cmsh, &lr_bf, &options,
         &stats, &msh, &kerquant, &ptree, C_FuncDistmn, C_FuncNearFar,
         fdata);
    }
    template<> void LRBF_construct_init<std::complex<float>>
    (int M, int N, int& lrows, int& lcols, int* nnsr, int* nnsc,
     F2Cptr rmsh, F2Cptr cmsh, F2Cptr& lr_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncDistmn)(int*, int*, double*, C2Fptr),
     void (*C_FuncNearFar)(int*, int*, int*, C2Fptr), C2Fptr fdata) {
      c_c_bf_construct_init
        (&M, &N, &lrows, &lcols, nnsr, nnsc, &rmsh, &cmsh, &lr_bf, &options,
         &stats, &msh, &kerquant, &ptree, C_FuncDistmn, C_FuncNearFar,
         fdata);
    }
    template<> void LRBF_construct_init<std::complex<double>>
    (int M, int N, int& lrows, int& lcols, int* nnsr, int* nnsc,
     F2Cptr rmsh, F2Cptr cmsh, F2Cptr& lr_bf, F2Cptr& options, F2Cptr& stats,
     F2Cptr& msh, F2Cptr& kerquant, F2Cptr& ptree,
     void (*C_FuncDistmn)(int*, int*, double*, C2Fptr),
     void (*C_FuncNearFar)(int*, int*, int*, C2Fptr), C2Fptr fdata) {
      z_c_bf_construct_init
        (&M, &N, &lrows, &lcols, nnsr, nnsc, &rmsh, &cmsh, &lr_bf, &options,
         &stats, &msh, &kerquant, &ptree, C_FuncDistmn, C_FuncNearFar,
         fdata);
    }

    template<> void LRBF_construct_matvec_compute<float>
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& stats, F2Cptr& msh,
     F2Cptr& kerquant, F2Cptr& ptree, void (*matvec)
     (const char*, int*, int*, int*, const float*,
      float*, C2Fptr, float*, float*), C2Fptr fdata) {
      s_c_bf_construct_matvec_compute
        (&lr_bf, &options, &stats, &msh, &kerquant, &ptree,
         matvec, fdata);
    }
    template<> void LRBF_construct_matvec_compute<double>
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& stats, F2Cptr& msh,
     F2Cptr& kerquant, F2Cptr& ptree, void (*matvec)
     (const char*, int*, int*, int*, const double*,
      double*, C2Fptr, double*, double*), C2Fptr fdata) {
      d_c_bf_construct_matvec_compute
        (&lr_bf, &options, &stats, &msh, &kerquant, &ptree,
         matvec, fdata);
    }
    template<> void LRBF_construct_matvec_compute<std::complex<float>>
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& stats, F2Cptr& msh,
     F2Cptr& kerquant, F2Cptr& ptree, void (*matvec)
     (char const*, int*, int*, int*, const std::complex<float>*,
      std::complex<float>*, C2Fptr, std::complex<float>*,
      std::complex<float>*), C2Fptr fdata) {
      c_c_bf_construct_matvec_compute
        (&lr_bf, &options, &stats, &msh, &kerquant, &ptree,
         reinterpret_cast<void(*)
         (char const*, int*, int*, int*, const _Complex float*,
          _Complex float*, C2Fptr, _Complex float*,
          _Complex float*)>(matvec), fdata);
    }
    template<> void LRBF_construct_matvec_compute<std::complex<double>>
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& stats, F2Cptr& msh,
     F2Cptr& kerquant, F2Cptr& ptree, void (*matvec)
     (char const*, int*, int*, int*, const std::complex<double>*,
      std::complex<double>*, C2Fptr, std::complex<double>*,
      std::complex<double>*), C2Fptr fdata) {
      z_c_bf_construct_matvec_compute
        (&lr_bf, &options, &stats, &msh, &kerquant, &ptree,
         reinterpret_cast<void(*)
         (char const*, int*, int*, int*, const _Complex double*,
          _Complex double*, C2Fptr, _Complex double*,
          _Complex double*)>(matvec), fdata);
    }

    template<> void BPACK_set_entry_addend<float>
    (F2Cptr& kerquant, F2Cptr& lr_bf, F2Cptr& ptree) {
      s_c_bpack_set_entry_addend(&kerquant, &lr_bf, &ptree);
    }
    template<> void BPACK_clear_entry_addend<float>(F2Cptr& kerquant) {
      s_c_bpack_clear_entry_addend(&kerquant);
    }
    template<> void BPACK_set_entry_addend<double>
    (F2Cptr& kerquant, F2Cptr& lr_bf, F2Cptr& ptree) {
      d_c_bpack_set_entry_addend(&kerquant, &lr_bf, &ptree);
    }
    template<> void BPACK_clear_entry_addend<double>(F2Cptr& kerquant) {
      d_c_bpack_clear_entry_addend(&kerquant);
    }
    template<> void BPACK_set_entry_addend<std::complex<float>>
    (F2Cptr& kerquant, F2Cptr& lr_bf, F2Cptr& ptree) {
      c_c_bpack_set_entry_addend(&kerquant, &lr_bf, &ptree);
    }
    template<> void BPACK_clear_entry_addend<std::complex<float>>(F2Cptr& kerquant) {
      c_c_bpack_clear_entry_addend(&kerquant);
    }
    template<> void BPACK_set_entry_addend<std::complex<double>>
    (F2Cptr& kerquant, F2Cptr& lr_bf, F2Cptr& ptree) {
      z_c_bpack_set_entry_addend(&kerquant, &lr_bf, &ptree);
    }
    template<> void BPACK_clear_entry_addend<std::complex<double>>(F2Cptr& kerquant) {
      z_c_bpack_clear_entry_addend(&kerquant);
    }

    template<> void LRBF_schur_deterministic<float>
    (F2Cptr& lr_bf21, F2Cptr& lr_bf12, F2Cptr& ho_bf11, F2Cptr& options11,
     F2Cptr& stats11, F2Cptr& ptree11, F2Cptr& lr_bf, F2Cptr& options,
     F2Cptr& stats, F2Cptr& ptree) {
      s_c_bf_schur_deterministic
        (&lr_bf21, &lr_bf12, &ho_bf11, &options11, &stats11, &ptree11,
         &lr_bf, &options, &stats, &ptree);
    }
    template<> void LRBF_schur_deterministic<double>
    (F2Cptr& lr_bf21, F2Cptr& lr_bf12, F2Cptr& ho_bf11, F2Cptr& options11,
     F2Cptr& stats11, F2Cptr& ptree11, F2Cptr& lr_bf, F2Cptr& options,
     F2Cptr& stats, F2Cptr& ptree) {
      d_c_bf_schur_deterministic
        (&lr_bf21, &lr_bf12, &ho_bf11, &options11, &stats11, &ptree11,
         &lr_bf, &options, &stats, &ptree);
    }
    template<> void LRBF_schur_deterministic<std::complex<float>>
    (F2Cptr& lr_bf21, F2Cptr& lr_bf12, F2Cptr& ho_bf11, F2Cptr& options11,
     F2Cptr& stats11, F2Cptr& ptree11, F2Cptr& lr_bf, F2Cptr& options,
     F2Cptr& stats, F2Cptr& ptree) {
      c_c_bf_schur_deterministic
        (&lr_bf21, &lr_bf12, &ho_bf11, &options11, &stats11, &ptree11,
         &lr_bf, &options, &stats, &ptree);
    }
    template<> void LRBF_schur_deterministic<std::complex<double>>
    (F2Cptr& lr_bf21, F2Cptr& lr_bf12, F2Cptr& ho_bf11, F2Cptr& options11,
     F2Cptr& stats11, F2Cptr& ptree11, F2Cptr& lr_bf, F2Cptr& options,
     F2Cptr& stats, F2Cptr& ptree) {
      z_c_bf_schur_deterministic
        (&lr_bf21, &lr_bf12, &ho_bf11, &options11, &stats11, &ptree11,
         &lr_bf, &options, &stats, &ptree);
    }

    template<> void LRBF_construct_element_compute<float>
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& stats, F2Cptr& msh,
     F2Cptr& kerquant, F2Cptr& ptree, void (*C_FuncZmnBlock)
     (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
      int* allrows, int* allcols, float* alldat_loc,
      int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
      C2Fptr elems), C2Fptr fdata) {
      s_c_bf_construct_element_compute
        (&lr_bf, &options, &stats, &msh, &kerquant, &ptree,
         nullptr, C_FuncZmnBlock, fdata);
    }
    template<> void LRBF_construct_element_compute<double>
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& stats, F2Cptr& msh,
     F2Cptr& kerquant, F2Cptr& ptree, void (*C_FuncZmnBlock)
     (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
      int* allrows, int* allcols, double* alldat_loc,
      int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
      C2Fptr elems), C2Fptr fdata) {
      d_c_bf_construct_element_compute
        (&lr_bf, &options, &stats, &msh, &kerquant, &ptree,
         nullptr, C_FuncZmnBlock, fdata);
    }
    template<> void LRBF_construct_element_compute<std::complex<float>>
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& stats, F2Cptr& msh,
     F2Cptr& kerquant, F2Cptr& ptree, void (*C_FuncZmnBlock)
     (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
      int* allrows, int* allcols, std::complex<float>* alldat_loc,
      int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
      C2Fptr elems), C2Fptr fdata) {
      c_c_bf_construct_element_compute
        (&lr_bf, &options, &stats, &msh, &kerquant, &ptree,
         nullptr, reinterpret_cast<void(*)
         (int*, int*, int*, std::int64_t*, int*, int*, _Complex float*,
          int*, int*, int*, int*, int*, C2Fptr)>(C_FuncZmnBlock), fdata);
    }
    template<> void LRBF_construct_element_compute<std::complex<double>>
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& stats, F2Cptr& msh,
     F2Cptr& kerquant, F2Cptr& ptree, void (*C_FuncZmnBlock)
     (int* Ninter, int* Nallrows, int* Nallcols, std::int64_t* Nalldat_loc,
      int* allrows, int* allcols, std::complex<double>* alldat_loc,
      int* rowids, int* colids, int* pgids, int* Npmap, int* pmaps,
      C2Fptr elems), C2Fptr fdata) {
      z_c_bf_construct_element_compute
        (&lr_bf, &options, &stats, &msh, &kerquant, &ptree,
         nullptr, reinterpret_cast<void(*)
         (int*, int*, int*, std::int64_t*, int*, int*, _Complex double*,
          int*, int*, int*, int*, int*, C2Fptr)>(C_FuncZmnBlock), fdata);
    }

    template<> void BPACK_extract_elements<float>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& msh, F2Cptr& stats,
     F2Cptr& ptree, int Ninter, int Nallrows, int Nallcols, std::int64_t Nalldat_loc,
     int* allrows, int* allcols, float* alldat_loc, int* rowidx, int* colidx,
     int* pgidx, int Npmap, int* pmaps) {
      s_c_bpack_extractelement
        (&ho_bf, &options, &msh, &stats, &ptree, &Ninter, &Nallrows,
         &Nallcols, &Nalldat_loc, allrows, allcols, alldat_loc,
         rowidx, colidx, pgidx, &Npmap, pmaps);
#if defined(STRUMPACK_COUNT_FLOPS)
      long long int f = BPACK_get_stat<float>(stats, "Flop_C_Extract");
      STRUMPACK_FLOPS(f);
      STRUMPACK_EXTRACTION_FLOPS(f);
#endif
    }
    template<> void BPACK_extract_elements<double>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& msh, F2Cptr& stats,
     F2Cptr& ptree, int Ninter, int Nallrows, int Nallcols, std::int64_t Nalldat_loc,
     int* allrows, int* allcols, double* alldat_loc, int* rowidx, int* colidx,
     int* pgidx, int Npmap, int* pmaps) {
      d_c_bpack_extractelement
        (&ho_bf, &options, &msh, &stats, &ptree, &Ninter, &Nallrows,
         &Nallcols, &Nalldat_loc, allrows, allcols, alldat_loc,
         rowidx, colidx, pgidx, &Npmap, pmaps);
#if defined(STRUMPACK_COUNT_FLOPS)
      long long int f = BPACK_get_stat<double>(stats, "Flop_C_Extract");
      STRUMPACK_FLOPS(f);
      STRUMPACK_EXTRACTION_FLOPS(f);
#endif
    }
    template<> void BPACK_extract_elements<std::complex<float>>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& msh, F2Cptr& stats,
     F2Cptr& ptree, int Ninter, int Nallrows, int Nallcols, std::int64_t Nalldat_loc,
     int* allrows, int* allcols, std::complex<float>* alldat_loc,
     int* rowidx, int* colidx, int* pgidx, int Npmap, int* pmaps) {
      c_c_bpack_extractelement
        (&ho_bf, &options, &msh, &stats, &ptree,
         &Ninter, &Nallrows, &Nallcols, &Nalldat_loc,
         allrows, allcols, reinterpret_cast<_Complex float*>(alldat_loc),
         rowidx, colidx, pgidx, &Npmap, pmaps);
#if defined(STRUMPACK_COUNT_FLOPS)
      long long int f = BPACK_get_stat<float>(stats, "Flop_C_Extract");
      STRUMPACK_FLOPS(f);
      STRUMPACK_EXTRACTION_FLOPS(f);
#endif
    }
    template<> void BPACK_extract_elements<std::complex<double>>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& msh, F2Cptr& stats,
     F2Cptr& ptree, int Ninter, int Nallrows, int Nallcols, std::int64_t Nalldat_loc,
     int* allrows, int* allcols, std::complex<double>* alldat_loc,
     int* rowidx, int* colidx, int* pgidx, int Npmap, int* pmaps) {
      z_c_bpack_extractelement
        (&ho_bf, &options, &msh, &stats, &ptree,
         &Ninter, &Nallrows, &Nallcols, &Nalldat_loc,
         allrows, allcols, reinterpret_cast<_Complex double*>(alldat_loc),
         rowidx, colidx, pgidx, &Npmap, pmaps);
#if defined(STRUMPACK_COUNT_FLOPS)
      long long int f = BPACK_get_stat<double>(stats, "Flop_C_Extract");
      STRUMPACK_FLOPS(f);
      STRUMPACK_EXTRACTION_FLOPS(f);
#endif
    }

    template<> void BPACK_extract_sketches<float>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& msh, F2Cptr& stats,
     F2Cptr& ptree, int Nsketch, int Nallrows, int Nallcols,
     std::int64_t Nallomega, std::int64_t Nalldat_loc, int* allrows,
     int* allcols, int* rowidx, int* colidx, int* sketchdim, int* omegaidx,
     int* omega_row, int* omega_dest, double* omega_val, float* alldat_loc,
     int* pgidx, int Npmap, int* pmaps, bool transposed) {
      (transposed ? s_c_bpack_extractsketch_transpose_bridge
       : s_c_bpack_extractsketch_bridge)
        (&ho_bf, &options, &msh, &stats, &ptree, &ptree, &Nsketch,
         &Nallrows, &Nallcols, &Nallomega, &Nalldat_loc, allrows, allcols,
         rowidx, colidx, sketchdim, omegaidx, omega_row, omega_dest,
         omega_val, alldat_loc, pgidx, &Npmap, pmaps);
    }
    template<> bool BPACK_extract_sketches_device<float>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& ptree, int Nsketch, int Nallrows,
     int Nallcols, std::int64_t Nallomega, int* allrows, int* allcols,
     int* rowidx, int* colidx, int* sketchdim, int* omegaidx, int* omega_row,
     int* omega_dest, double* omega_val, bool transposed, void** dout,
     std::int64_t* ldo, int* dcols, void* stream) {
      int t = transposed ? 1 : 0, done = 0;
      s_c_bpack_extractsketch_device
        (&ho_bf, &options, &ptree, &Nsketch, &Nallrows, &Nallcols, &Nallomega,
         allrows, allcols, rowidx, colidx, sketchdim, omegaidx, omega_row,
         omega_dest, omega_val, &t, dout, ldo, dcols, stream, &done);
      return done != 0;
    }
    template<> bool BPACK_extract_sketches_device<double>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& ptree, int Nsketch, int Nallrows,
     int Nallcols, std::int64_t Nallomega, int* allrows, int* allcols,
     int* rowidx, int* colidx, int* sketchdim, int* omegaidx, int* omega_row,
     int* omega_dest, double* omega_val, bool transposed, void** dout,
     std::int64_t* ldo, int* dcols, void* stream) {
      int t = transposed ? 1 : 0, done = 0;
      d_c_bpack_extractsketch_device
        (&ho_bf, &options, &ptree, &Nsketch, &Nallrows, &Nallcols, &Nallomega,
         allrows, allcols, rowidx, colidx, sketchdim, omegaidx, omega_row,
         omega_dest, omega_val, &t, dout, ldo, dcols, stream, &done);
      return done != 0;
    }
    template<> bool BPACK_extract_sketches_device<std::complex<float>>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& ptree, int Nsketch, int Nallrows,
     int Nallcols, std::int64_t Nallomega, int* allrows, int* allcols,
     int* rowidx, int* colidx, int* sketchdim, int* omegaidx, int* omega_row,
     int* omega_dest, double* omega_val, bool transposed, void** dout,
     std::int64_t* ldo, int* dcols, void* stream) {
      int t = transposed ? 1 : 0, done = 0;
      c_c_bpack_extractsketch_device
        (&ho_bf, &options, &ptree, &Nsketch, &Nallrows, &Nallcols, &Nallomega,
         allrows, allcols, rowidx, colidx, sketchdim, omegaidx, omega_row,
         omega_dest, omega_val, &t, dout, ldo, dcols, stream, &done);
      return done != 0;
    }
    template<> bool BPACK_extract_sketches_device<std::complex<double>>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& ptree, int Nsketch, int Nallrows,
     int Nallcols, std::int64_t Nallomega, int* allrows, int* allcols,
     int* rowidx, int* colidx, int* sketchdim, int* omegaidx, int* omega_row,
     int* omega_dest, double* omega_val, bool transposed, void** dout,
     std::int64_t* ldo, int* dcols, void* stream) {
      int t = transposed ? 1 : 0, done = 0;
      z_c_bpack_extractsketch_device
        (&ho_bf, &options, &ptree, &Nsketch, &Nallrows, &Nallcols, &Nallomega,
         allrows, allcols, rowidx, colidx, sketchdim, omegaidx, omega_row,
         omega_dest, omega_val, &t, dout, ldo, dcols, stream, &done);
      return done != 0;
    }

    template<> bool BPACK_extract_elements_device<float>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& ptree, int Ninter, int Nallrows,
     int Nallcols, int* allrows, int* allcols, int* rowidx, int* colidx,
     void** dout, std::int64_t* ldo, int* drows, int* dcols, void* stream) {
      int done = 0;
      s_c_bpack_extractelement_device
        (&ho_bf, &options, &ptree, &Ninter, &Nallrows, &Nallcols, allrows,
         allcols, rowidx, colidx, dout, ldo, drows, dcols, stream, &done);
      return done != 0;
    }
    template<> bool BPACK_extract_elements_device<double>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& ptree, int Ninter, int Nallrows,
     int Nallcols, int* allrows, int* allcols, int* rowidx, int* colidx,
     void** dout, std::int64_t* ldo, int* drows, int* dcols, void* stream) {
      int done = 0;
      d_c_bpack_extractelement_device
        (&ho_bf, &options, &ptree, &Ninter, &Nallrows, &Nallcols, allrows,
         allcols, rowidx, colidx, dout, ldo, drows, dcols, stream, &done);
      return done != 0;
    }
    template<> bool BPACK_extract_elements_device<std::complex<float>>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& ptree, int Ninter, int Nallrows,
     int Nallcols, int* allrows, int* allcols, int* rowidx, int* colidx,
     void** dout, std::int64_t* ldo, int* drows, int* dcols, void* stream) {
      int done = 0;
      c_c_bpack_extractelement_device
        (&ho_bf, &options, &ptree, &Ninter, &Nallrows, &Nallcols, allrows,
         allcols, rowidx, colidx, dout, ldo, drows, dcols, stream, &done);
      return done != 0;
    }
    template<> bool BPACK_extract_elements_device<std::complex<double>>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& ptree, int Ninter, int Nallrows,
     int Nallcols, int* allrows, int* allcols, int* rowidx, int* colidx,
     void** dout, std::int64_t* ldo, int* drows, int* dcols, void* stream) {
      int done = 0;
      z_c_bpack_extractelement_device
        (&ho_bf, &options, &ptree, &Ninter, &Nallrows, &Nallcols, allrows,
         allcols, rowidx, colidx, dout, ldo, drows, dcols, stream, &done);
      return done != 0;
    }
    // ButterflyPACK's block evaluator: a batch handed to the front's
    // device_blocks_t as requests (host ids, BPACK_GPU_HOST_IDS)
    static void device_blocks_trampoline
    (const bpack_gpu_block_batch* batch, void* user) {
      std::vector<DeviceBlockRequest> b(batch->count);
      for (int k=0; k<batch->count; k++) {
        const auto& x = batch->blocks[k];
        b[k] = {x.m, x.n, std::int64_t(x.ld), x.out,
                x.row_ids_host, x.col_ids_host};
      }
      (*static_cast<const device_blocks_t*>(user))(b, batch->stream);
    }
    template<> bool LRBF_set_device_blocks<float>
    (F2Cptr&, const device_blocks_t*) { return false; }
    template<> bool LRBF_set_device_blocks<std::complex<float>>
    (F2Cptr&, const device_blocks_t*) { return false; }
    template<> bool LRBF_set_device_blocks<double>
    (F2Cptr& lr_bf, const device_blocks_t* f) {
      const int flags = BPACK_GPU_HOST_IDS;
      d_c_bf_set_gpu_block_evaluator
        (&lr_bf, &device_blocks_trampoline,
         const_cast<device_blocks_t*>(f), &flags);
      return true;
    }
    template<> bool LRBF_set_device_blocks<std::complex<double>>
    (F2Cptr& lr_bf, const device_blocks_t* f) {
      const int flags = BPACK_GPU_HOST_IDS;
      z_c_bf_set_gpu_block_evaluator
        (&lr_bf, &device_blocks_trampoline,
         const_cast<device_blocks_t*>(f), &flags);
      return true;
    }

    template<> bool LRBF_set_device_matvec<float>
    (F2Cptr&, device_matvec_fn, void*) { return false; }
    template<> bool LRBF_set_device_matvec<std::complex<float>>
    (F2Cptr&, device_matvec_fn, void*) { return false; }
    template<> bool LRBF_set_device_matvec<double>
    (F2Cptr& lr_bf, device_matvec_fn fn, void* user) {
      d_c_bf_set_gpu_matvec(&lr_bf, fn, user);
      return true;
    }
    template<> bool LRBF_set_device_matvec<std::complex<double>>
    (F2Cptr& lr_bf, device_matvec_fn fn, void* user) {
      z_c_bf_set_gpu_matvec(&lr_bf, fn, user);
      return true;
    }
    template<> bool LRBF_mult_device<float>
    (F2Cptr&, F2Cptr&, char, int, const float*, int, float*, int, float,
     float) { return false; }
    template<> bool LRBF_mult_device<std::complex<float>>
    (F2Cptr&, F2Cptr&, char, int, const std::complex<float>*, int,
     std::complex<float>*, int, std::complex<float>, std::complex<float>) {
      return false;
    }
    template<> bool LRBF_mult_device<double>
    (F2Cptr& lr_bf, F2Cptr& ptree, char op, int nrhs, const double* x,
     int ldx, double* y, int ldy, double alpha, double beta) {
      double flops = 0.;
      int info = 1;
      d_c_bf_gpu_mult(lr_bf, ptree, &op, &nrhs, x, &ldx, y, &ldy, &alpha,
                      &beta, &flops, &info);
      return info == 0;
    }
    template<> bool LRBF_mult_device<std::complex<double>>
    (F2Cptr& lr_bf, F2Cptr& ptree, char op, int nrhs,
     const std::complex<double>* x, int ldx, std::complex<double>* y, int ldy,
     std::complex<double> alpha, std::complex<double> beta) {
      double flops = 0.;
      int info = 1;
      z_c_bf_gpu_mult(lr_bf, ptree, &op, &nrhs, x, &ldx, y, &ldy, &alpha,
                      &beta, &flops, &info);
      return info == 0;
    }

#define STRUMPACK_LRBF_EXTRACT_DEVICE(T, PRE)                           \
    template<> bool LRBF_extract_elements_device<T>                     \
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& ptree, int Ninter,         \
     int* allrows, int* allcols, int* rowidx, int* colidx, void** dout, \
     std::int64_t* ldo, int* drows, int* dcols, void* stream) {         \
      int done = 0;                                                     \
      PRE##_c_bf_extractelement_device                                  \
        (&lr_bf, &options, &ptree, &Ninter, allrows, allcols, rowidx,   \
         colidx, dout, ldo, drows, dcols, stream, &done);               \
      return done != 0;                                                 \
    }
    STRUMPACK_LRBF_EXTRACT_DEVICE(float, s)
    STRUMPACK_LRBF_EXTRACT_DEVICE(double, d)
    STRUMPACK_LRBF_EXTRACT_DEVICE(std::complex<float>, c)
    STRUMPACK_LRBF_EXTRACT_DEVICE(std::complex<double>, z)
#undef STRUMPACK_LRBF_EXTRACT_DEVICE

    template<> void BPACK_extract_sketches<double>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& msh, F2Cptr& stats,
     F2Cptr& ptree, int Nsketch, int Nallrows, int Nallcols,
     std::int64_t Nallomega, std::int64_t Nalldat_loc, int* allrows,
     int* allcols, int* rowidx, int* colidx, int* sketchdim, int* omegaidx,
     int* omega_row, int* omega_dest, double* omega_val, double* alldat_loc,
     int* pgidx, int Npmap, int* pmaps, bool transposed) {
      (transposed ? d_c_bpack_extractsketch_transpose_bridge
       : d_c_bpack_extractsketch_bridge)
        (&ho_bf, &options, &msh, &stats, &ptree, &ptree, &Nsketch,
         &Nallrows, &Nallcols, &Nallomega, &Nalldat_loc, allrows, allcols,
         rowidx, colidx, sketchdim, omegaidx, omega_row, omega_dest,
         omega_val, alldat_loc, pgidx, &Npmap, pmaps);
    }
    template<> void BPACK_extract_sketches<std::complex<float>>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& msh, F2Cptr& stats,
     F2Cptr& ptree, int Nsketch, int Nallrows, int Nallcols,
     std::int64_t Nallomega, std::int64_t Nalldat_loc, int* allrows,
     int* allcols, int* rowidx, int* colidx, int* sketchdim, int* omegaidx,
     int* omega_row, int* omega_dest, double* omega_val, std::complex<float>* alldat_loc,
     int* pgidx, int Npmap, int* pmaps, bool transposed) {
      (transposed ? c_c_bpack_extractsketch_transpose_bridge
       : c_c_bpack_extractsketch_bridge)
        (&ho_bf, &options, &msh, &stats, &ptree, &ptree, &Nsketch,
         &Nallrows, &Nallcols, &Nallomega, &Nalldat_loc, allrows, allcols,
         rowidx, colidx, sketchdim, omegaidx, omega_row, omega_dest,
         omega_val, reinterpret_cast<_Complex float*>(alldat_loc), pgidx, &Npmap, pmaps);
    }
    template<> void BPACK_extract_sketches<std::complex<double>>
    (F2Cptr& ho_bf, F2Cptr& options, F2Cptr& msh, F2Cptr& stats,
     F2Cptr& ptree, int Nsketch, int Nallrows, int Nallcols,
     std::int64_t Nallomega, std::int64_t Nalldat_loc, int* allrows,
     int* allcols, int* rowidx, int* colidx, int* sketchdim, int* omegaidx,
     int* omega_row, int* omega_dest, double* omega_val, std::complex<double>* alldat_loc,
     int* pgidx, int Npmap, int* pmaps, bool transposed) {
      (transposed ? z_c_bpack_extractsketch_transpose_bridge
       : z_c_bpack_extractsketch_bridge)
        (&ho_bf, &options, &msh, &stats, &ptree, &ptree, &Nsketch,
         &Nallrows, &Nallcols, &Nallomega, &Nalldat_loc, allrows, allcols,
         rowidx, colidx, sketchdim, omegaidx, omega_row, omega_dest,
         omega_val, reinterpret_cast<_Complex double*>(alldat_loc), pgidx, &Npmap, pmaps);
    }

    template<> void LRBF_extract_elements<float>
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& msh, F2Cptr& stats,
     F2Cptr& ptree, int Ninter, int Nallrows, int Nallcols, std::int64_t Nalldat_loc,
     int* allrows, int* allcols, float* alldat_loc, int* rowidx, int* colidx,
     int* pgidx, int Npmap, int* pmaps) {
      s_c_bf_extractelement
        (&lr_bf, &options, &msh, &stats, &ptree,
         &Ninter, &Nallrows, &Nallcols, &Nalldat_loc,
         allrows, allcols, alldat_loc,
         rowidx, colidx, pgidx, &Npmap, pmaps);
#if defined(STRUMPACK_COUNT_FLOPS)
      long long int f = BPACK_get_stat<float>(stats, "Flop_C_Extract");
      STRUMPACK_FLOPS(f);
      STRUMPACK_EXTRACTION_FLOPS(f);
#endif
    }
    template<> void LRBF_extract_elements<double>
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& msh, F2Cptr& stats,
     F2Cptr& ptree, int Ninter, int Nallrows, int Nallcols, std::int64_t Nalldat_loc,
     int* allrows, int* allcols, double* alldat_loc, int* rowidx, int* colidx,
     int* pgidx, int Npmap, int* pmaps) {
      d_c_bf_extractelement
        (&lr_bf, &options, &msh, &stats, &ptree,
         &Ninter, &Nallrows, &Nallcols, &Nalldat_loc,
         allrows, allcols, alldat_loc,
         rowidx, colidx, pgidx, &Npmap, pmaps);
#if defined(STRUMPACK_COUNT_FLOPS)
      long long int f = BPACK_get_stat<double>(stats, "Flop_C_Extract");
      STRUMPACK_FLOPS(f);
      STRUMPACK_EXTRACTION_FLOPS(f);
#endif
    }
    template<> void LRBF_extract_elements<std::complex<float>>
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& msh, F2Cptr& stats,
     F2Cptr& ptree, int Ninter, int Nallrows, int Nallcols, std::int64_t Nalldat_loc,
     int* allrows, int* allcols, std::complex<float>* alldat_loc,
     int* rowidx, int* colidx, int* pgidx, int Npmap, int* pmaps) {
      c_c_bf_extractelement
        (&lr_bf, &options, &msh, &stats, &ptree,
         &Ninter, &Nallrows, &Nallcols, &Nalldat_loc,
         allrows, allcols, reinterpret_cast<_Complex float*>(alldat_loc),
         rowidx, colidx, pgidx, &Npmap, pmaps);
#if defined(STRUMPACK_COUNT_FLOPS)
      long long int f = BPACK_get_stat<std::complex<float>>(stats, "Flop_C_Extract");
      STRUMPACK_FLOPS(f);
      STRUMPACK_EXTRACTION_FLOPS(f);
#endif
    }
    template<> void LRBF_extract_elements<std::complex<double>>
    (F2Cptr& lr_bf, F2Cptr& options, F2Cptr& msh, F2Cptr& stats,
     F2Cptr& ptree, int Ninter, int Nallrows, int Nallcols, std::int64_t Nalldat_loc,
     int* allrows, int* allcols, std::complex<double>* alldat_loc,
     int* rowidx, int* colidx, int* pgidx, int Npmap, int* pmaps) {
      z_c_bf_extractelement
        (&lr_bf, &options, &msh, &stats, &ptree,
         &Ninter, &Nallrows, &Nallcols, &Nalldat_loc,
         allrows, allcols, reinterpret_cast<_Complex double*>(alldat_loc),
         rowidx, colidx, pgidx, &Npmap, pmaps);
#if defined(STRUMPACK_COUNT_FLOPS)
      long long int f = BPACK_get_stat<std::complex<double>>(stats, "Flop_C_Extract");
      STRUMPACK_FLOPS(f);
      STRUMPACK_EXTRACTION_FLOPS(f);
#endif
    }

    template<> void BPACK_deletestats<float>(F2Cptr& stats) { s_c_bpack_deletestats(&stats); }
    template<> void BPACK_deletestats<double>(F2Cptr& stats) { d_c_bpack_deletestats(&stats); }
    template<> void BPACK_deletestats<std::complex<float>>(F2Cptr& stats) { c_c_bpack_deletestats(&stats); }
    template<> void BPACK_deletestats<std::complex<double>>(F2Cptr& stats) { z_c_bpack_deletestats(&stats); }

    template<> void BPACK_deleteproctree<float>(F2Cptr& ptree) { s_c_bpack_deleteproctree(&ptree); }
    template<> void BPACK_deleteproctree<double>(F2Cptr& ptree) { d_c_bpack_deleteproctree(&ptree); }
    template<> void BPACK_deleteproctree<std::complex<float>>(F2Cptr& ptree) { c_c_bpack_deleteproctree(&ptree); }
    template<> void BPACK_deleteproctree<std::complex<double>>(F2Cptr& ptree) { z_c_bpack_deleteproctree(&ptree); }

    template<> void BPACK_deletemesh<float>(F2Cptr& mesh) { s_c_bpack_deletemesh(&mesh); }
    template<> void BPACK_deletemesh<double>(F2Cptr& mesh) { d_c_bpack_deletemesh(&mesh); }
    template<> void BPACK_deletemesh<std::complex<float>>(F2Cptr& mesh) { c_c_bpack_deletemesh(&mesh); }
    template<> void BPACK_deletemesh<std::complex<double>>(F2Cptr& mesh) { z_c_bpack_deletemesh(&mesh); }

    template<> void BPACK_deletekernelquant<float>(F2Cptr& kerquant) { s_c_bpack_deletekernelquant(&kerquant); }
    template<> void BPACK_deletekernelquant<double>(F2Cptr& kerquant) { d_c_bpack_deletekernelquant(&kerquant); }
    template<> void BPACK_deletekernelquant<std::complex<float>>(F2Cptr& kerquant) { c_c_bpack_deletekernelquant(&kerquant); }
    template<> void BPACK_deletekernelquant<std::complex<double>>(F2Cptr& kerquant) { z_c_bpack_deletekernelquant(&kerquant); }

    template<> void BPACK_delete<float>(F2Cptr& ho_bf) { s_c_bpack_delete(&ho_bf); }
    template<> void BPACK_delete<double>(F2Cptr& ho_bf) { d_c_bpack_delete(&ho_bf); }
    template<> void BPACK_delete<std::complex<float>>(F2Cptr& ho_bf) { c_c_bpack_delete(&ho_bf); }
    template<> void BPACK_delete<std::complex<double>>(F2Cptr& ho_bf) { z_c_bpack_delete(&ho_bf); }

    template<> void LRBF_deletebf<float>(F2Cptr& lr_bf) { s_c_bf_deletebf(&lr_bf); }
    template<> void LRBF_deletebf<double>(F2Cptr& lr_bf) { d_c_bf_deletebf(&lr_bf); }
    template<> void LRBF_deletebf<std::complex<float>>(F2Cptr& lr_bf) { c_c_bf_deletebf(&lr_bf); }
    template<> void LRBF_deletebf<std::complex<double>>(F2Cptr& lr_bf) { z_c_bf_deletebf(&lr_bf); }

    template<> void BPACK_deleteoptions<float>(F2Cptr& option) { s_c_bpack_deleteoption(&option); }
    template<> void BPACK_deleteoptions<double>(F2Cptr& option) { d_c_bpack_deleteoption(&option); }
    template<> void BPACK_deleteoptions<std::complex<float>>(F2Cptr& option) { c_c_bpack_deleteoption(&option); }
    template<> void BPACK_deleteoptions<std::complex<double>>(F2Cptr& option) { z_c_bpack_deleteoption(&option); }

    template<> void BPACK_mult<float>
    (char op, const float* X, float* Y, int Xlrows, int Ylrows, int cols,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree) {
      s_c_bpack_mult(&op, X, Y, &Xlrows, &Ylrows,
                     &cols, &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_mult<double>
    (char op, const double* X, double* Y, int Xlrows, int Ylrows, int cols,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree) {
      d_c_bpack_mult(&op, X, Y, &Xlrows, &Ylrows,
                     &cols, &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_mult<std::complex<float>>
    (char op, const std::complex<float>* X, std::complex<float>* Y,
     int Xlrows, int Ylrows, int cols, F2Cptr ho_bf, F2Cptr options,
     F2Cptr stats, F2Cptr ptree) {
      c_c_bpack_mult(&op, reinterpret_cast<const _Complex float*>(X),
                     reinterpret_cast<_Complex float*>(Y), &Xlrows, &Ylrows,
                     &cols, &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_mult<std::complex<double>>
    (char op, const std::complex<double>* X, std::complex<double>* Y,
     int Xlrows, int Ylrows, int cols, F2Cptr ho_bf, F2Cptr options,
     F2Cptr stats, F2Cptr ptree) {
      z_c_bpack_mult(&op, reinterpret_cast<const _Complex double*>(X),
                     reinterpret_cast<_Complex double*>(Y), &Xlrows, &Ylrows,
                     &cols, &ho_bf, &options, &stats, &ptree);
    }

    template<> void LRBF_mult<float>
    (char op, const float* X, float* Y, int Xlrows, int Ylrows, int cols,
     F2Cptr lr_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree) {
      s_c_bf_mult(&op, X, Y, &Xlrows, &Ylrows, &cols,
                  &lr_bf, &options, &stats, &ptree);
    }
    template<> void LRBF_mult<double>
    (char op, const double* X, double* Y, int Xlrows, int Ylrows, int cols,
     F2Cptr lr_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree) {
      d_c_bf_mult(&op, X, Y, &Xlrows, &Ylrows, &cols,
                  &lr_bf, &options, &stats, &ptree);
    }
    template<> void LRBF_mult<std::complex<float>>
    (char op, const std::complex<float>* X, std::complex<float>* Y,
     int Xlrows, int Ylrows, int cols, F2Cptr lr_bf, F2Cptr options,
     F2Cptr stats, F2Cptr ptree) {
      c_c_bf_mult(&op, reinterpret_cast<const _Complex float*>(X),
                  reinterpret_cast<_Complex float*>(Y),
                  &Xlrows, &Ylrows, &cols,
                  &lr_bf, &options, &stats, &ptree);
    }
    template<> void LRBF_mult<std::complex<double>>
    (char op, const std::complex<double>* X, std::complex<double>* Y,
     int Xlrows, int Ylrows, int cols, F2Cptr lr_bf, F2Cptr options,
     F2Cptr stats, F2Cptr ptree) {
      z_c_bf_mult(&op, reinterpret_cast<const _Complex double*>(X),
                  reinterpret_cast<_Complex double*>(Y),
                  &Xlrows, &Ylrows, &cols,
                  &lr_bf, &options, &stats, &ptree);
    }

    template<> void BPACK_factor<float>
    (F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree, F2Cptr msh) {
      s_c_bpack_factor(&ho_bf, &options, &stats, &ptree, &msh);
    }
    template<> void BPACK_factor<double>
    (F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree, F2Cptr msh) {
      d_c_bpack_factor(&ho_bf, &options, &stats, &ptree, &msh);
    }
    template<> void BPACK_factor<std::complex<float>>
    (F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree, F2Cptr msh) {
      c_c_bpack_factor(&ho_bf, &options, &stats, &ptree, &msh);
    }
    template<> void BPACK_factor<std::complex<double>>
    (F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree, F2Cptr msh) {
      z_c_bpack_factor(&ho_bf, &options, &stats, &ptree, &msh);
    }

    template<> void BPACK_solve<float>
    (float* X, const float* B, int lrows, int rhs,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree) {
      s_c_bpack_solve(X, const_cast<float*>(B), &lrows, &rhs,
                      &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_solve<double>
    (double* X, const double* B, int lrows, int rhs,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree) {
      d_c_bpack_solve(X, const_cast<double*>(B), &lrows, &rhs,
                      &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_solve<std::complex<float>>
    (std::complex<float>* X, const std::complex<float>* B,
     int lrows, int rhs, F2Cptr ho_bf, F2Cptr options,
     F2Cptr stats, F2Cptr ptree) {
      c_c_bpack_solve
        (reinterpret_cast<_Complex float*>(X),
         reinterpret_cast<_Complex float*>
         (const_cast<std::complex<float>*>(B)), &lrows, &rhs,
         &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_solve<std::complex<double>>
    (std::complex<double>* X, const std::complex<double>* B,
     int lrows, int rhs, F2Cptr ho_bf, F2Cptr options,
     F2Cptr stats, F2Cptr ptree) {
      z_c_bpack_solve
        (reinterpret_cast<_Complex double*>(X),
         reinterpret_cast<_Complex double*>
         (const_cast<std::complex<double>*>(B)), &lrows, &rhs,
         &ho_bf, &options, &stats, &ptree);
    }

    template<> void BPACK_inv_mult<float>
    (char op, const float* B, float* X, int Xlrows, int Blrows, int rhs,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree) {
      s_c_bpack_inv_mult
        (&op, B, X, &Xlrows, &Blrows, &rhs, &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_inv_mult<double>
    (char op, const double* B, double* X, int Xlrows, int Blrows, int rhs,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree) {
      d_c_bpack_inv_mult
        (&op, B, X, &Xlrows, &Blrows, &rhs, &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_inv_mult<std::complex<float>>
    (char op, const std::complex<float>* B, std::complex<float>* X,
     int Xlrows, int Blrows, int rhs, F2Cptr ho_bf, F2Cptr options,
     F2Cptr stats, F2Cptr ptree) {
      c_c_bpack_inv_mult
        (&op, reinterpret_cast<const _Complex float*>(B),
         reinterpret_cast<_Complex float*>(X),
         &Xlrows, &Blrows, &rhs, &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_inv_mult<std::complex<double>>
    (char op, const std::complex<double>* B, std::complex<double>* X,
     int Xlrows, int Blrows, int rhs, F2Cptr ho_bf, F2Cptr options,
     F2Cptr stats, F2Cptr ptree) {
      z_c_bpack_inv_mult
        (&op, reinterpret_cast<const _Complex double*>(B),
         reinterpret_cast<_Complex double*>(X),
         &Xlrows, &Blrows, &rhs, &ho_bf, &options, &stats, &ptree);
    }

#define STRUMPACK_BPACK_INV_MULT_DEVICE(T, CT, PRE)                     \
    template<> bool BPACK_inv_mult_device<T>                            \
    (char op, const T* B, int ldb, T* X, int ldx, int lrows, int rhs,   \
     const int* perm, void* stream, F2Cptr ho_bf, F2Cptr options,       \
     F2Cptr stats, F2Cptr ptree) {                                      \
      int done = 0;                                                     \
      PRE##_c_bpack_inv_mult_device                                     \
        (&op, reinterpret_cast<const CT*>(B), &ldb,                     \
         reinterpret_cast<CT*>(X), &ldx, &lrows, &rhs, perm, stream,    \
         &ho_bf, &options, &stats, &ptree, &done);                      \
      return done != 0;                                                 \
    }
    STRUMPACK_BPACK_INV_MULT_DEVICE(float, float, s)
    STRUMPACK_BPACK_INV_MULT_DEVICE(double, double, d)
    STRUMPACK_BPACK_INV_MULT_DEVICE(std::complex<float>, _Complex float, c)
    STRUMPACK_BPACK_INV_MULT_DEVICE(std::complex<double>, _Complex double, z)
#undef STRUMPACK_BPACK_INV_MULT_DEVICE

    template<> void BPACK_partial_forward<float>
    (float* out2, const float* b, int lrows, int n22, int rhs,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree) {
      s_c_bpack_partial_forward
        (out2, b, &lrows, &n22, &rhs,
         &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_partial_forward<double>
    (double* out2, const double* b, int lrows, int n22, int rhs,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree) {
      d_c_bpack_partial_forward
        (out2, b, &lrows, &n22, &rhs,
         &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_partial_forward<std::complex<float>>
    (std::complex<float>* out2, const std::complex<float>* b, int lrows, int n22, int rhs,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree) {
      c_c_bpack_partial_forward
        (reinterpret_cast<_Complex float*>(out2), reinterpret_cast<const _Complex float*>(b), &lrows, &n22, &rhs,
         &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_partial_forward<std::complex<double>>
    (std::complex<double>* out2, const std::complex<double>* b, int lrows, int n22, int rhs,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree) {
      z_c_bpack_partial_forward
        (reinterpret_cast<_Complex double*>(out2), reinterpret_cast<const _Complex double*>(b), &lrows, &n22, &rhs,
         &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_partial_backward<float>
    (float* x, const float* x2, int lrows, int n22, int rhs,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree) {
      s_c_bpack_partial_backward
        (x, x2, &lrows, &n22, &rhs,
         &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_partial_backward<double>
    (double* x, const double* x2, int lrows, int n22, int rhs,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree) {
      d_c_bpack_partial_backward
        (x, x2, &lrows, &n22, &rhs,
         &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_partial_backward<std::complex<float>>
    (std::complex<float>* x, const std::complex<float>* x2, int lrows, int n22, int rhs,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree) {
      c_c_bpack_partial_backward
        (reinterpret_cast<_Complex float*>(x), reinterpret_cast<const _Complex float*>(x2), &lrows, &n22, &rhs,
         &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_partial_backward<std::complex<double>>
    (std::complex<double>* x, const std::complex<double>* x2, int lrows, int n22, int rhs,
     F2Cptr ho_bf, F2Cptr options, F2Cptr stats, F2Cptr ptree) {
      z_c_bpack_partial_backward
        (reinterpret_cast<_Complex double*>(x), reinterpret_cast<const _Complex double*>(x2), &lrows, &n22, &rhs,
         &ho_bf, &options, &stats, &ptree);
    }
    template<> void BPACK_partial_schur_extract<float>
    (float* out, const int* rows, int nrows, const int* cols, int ncols,
     F2Cptr ho_bf, F2Cptr options) {
      s_c_bpack_partial_schur_extract
        (out, rows, &nrows, cols, &ncols, &ho_bf, &options);
    }
    template<> void BPACK_partial_schur_extract<double>
    (double* out, const int* rows, int nrows, const int* cols, int ncols,
     F2Cptr ho_bf, F2Cptr options) {
      d_c_bpack_partial_schur_extract
        (out, rows, &nrows, cols, &ncols, &ho_bf, &options);
    }
    template<> void BPACK_partial_schur_extract<std::complex<float>>
    (std::complex<float>* out, const int* rows, int nrows, const int* cols, int ncols,
     F2Cptr ho_bf, F2Cptr options) {
      c_c_bpack_partial_schur_extract
        (reinterpret_cast<_Complex float*>(out), rows, &nrows, cols, &ncols, &ho_bf, &options);
    }
    template<> void BPACK_partial_schur_extract<std::complex<double>>
    (std::complex<double>* out, const int* rows, int nrows, const int* cols, int ncols,
     F2Cptr ho_bf, F2Cptr options) {
      z_c_bpack_partial_schur_extract
        (reinterpret_cast<_Complex double*>(out), rows, &nrows, cols, &ncols, &ho_bf, &options);
    }
    template<> void BPACK_partial_schur_mult<float>
    (float* y2, const float* x2, int n22, int ncol,
     F2Cptr ho_bf, F2Cptr options) {
      s_c_bpack_partial_schur_mult
        (y2, x2, &n22, &ncol, &ho_bf, &options);
    }
    template<> void BPACK_partial_schur_mult<double>
    (double* y2, const double* x2, int n22, int ncol,
     F2Cptr ho_bf, F2Cptr options) {
      d_c_bpack_partial_schur_mult
        (y2, x2, &n22, &ncol, &ho_bf, &options);
    }
    template<> void BPACK_partial_schur_mult<std::complex<float>>
    (std::complex<float>* y2, const std::complex<float>* x2, int n22, int ncol,
     F2Cptr ho_bf, F2Cptr options) {
      c_c_bpack_partial_schur_mult
        (reinterpret_cast<_Complex float*>(y2), reinterpret_cast<const _Complex float*>(x2), &n22, &ncol, &ho_bf, &options);
    }
    template<> void BPACK_partial_schur_mult<std::complex<double>>
    (std::complex<double>* y2, const std::complex<double>* x2, int n22, int ncol,
     F2Cptr ho_bf, F2Cptr options) {
      z_c_bpack_partial_schur_mult
        (reinterpret_cast<_Complex double*>(y2), reinterpret_cast<const _Complex double*>(x2), &n22, &ncol, &ho_bf, &options);
    }
    template<> void BPACK_partial_schur_release<float>
    (F2Cptr ho_bf, F2Cptr options) {
      s_c_bpack_partial_schur_release(&ho_bf, &options);
    }
    template<> void BPACK_partial_schur_release<double>
    (F2Cptr ho_bf, F2Cptr options) {
      d_c_bpack_partial_schur_release(&ho_bf, &options);
    }
    template<> void BPACK_partial_schur_release<std::complex<float>>
    (F2Cptr ho_bf, F2Cptr options) {
      c_c_bpack_partial_schur_release(&ho_bf, &options);
    }
    template<> void BPACK_partial_schur_release<std::complex<double>>
    (F2Cptr ho_bf, F2Cptr options) {
      z_c_bpack_partial_schur_release(&ho_bf, &options);
    }

    int LRBF_treeindex_merged2child(int idx_merge) {
      int idx_child;
      d_c_bpack_treeindex_merged2child(&idx_merge, &idx_child);
      return idx_child;
    }

  } // end namespace bpack
} // end namespace strumpack
