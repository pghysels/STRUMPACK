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
#ifndef FRONTAL_MATRIX_DENSE_MPI_HPP
#define FRONTAL_MATRIX_DENSE_MPI_HPP

#include "FrontMPI.hpp"
#if defined(STRUMPACK_USE_ZFP)
#include "FrontLossy.hpp"
#endif
#if defined(STRUMPACK_USE_SLATE_SCALAPACK)
#define LAPACK_COMPLEX_CPP
#include <slate/slate.hh>
#endif

namespace strumpack {

  template<typename scalar_t,typename integer_t> class FrontBLRMPI;
  namespace BLR {
    template<typename scalar_t> class BLRMatrixMPI;
  }
  namespace trsmnarrow { struct Cache; }

  template<typename scalar_t,typename integer_t>
  class FrontDenseMPI : public FrontMPI<scalar_t,integer_t> {
    using SpMat_t = CompressedSparseMatrix<scalar_t,integer_t>;
    using DenseM_t = DenseMatrix<scalar_t>;
    using DistM_t = DistributedMatrix<scalar_t>;
    using DistMW_t = DistributedMatrixWrapper<scalar_t>;
    using BLRMPI_t = BLR::BLRMatrixMPI<scalar_t>;
    using FMPI_t = FrontMPI<scalar_t,integer_t>;
    using FDMPI_t = FrontDenseMPI<scalar_t,integer_t>;
    using FBLRMPI_t = FrontBLRMPI<scalar_t,integer_t>;
    using F_t = Front<scalar_t,integer_t>;
    using VecVec_t = std::vector<std::vector<std::size_t>>;

  public:
    FrontDenseMPI(integer_t sep,
                  integer_t sep_begin, integer_t sep_end,
                  std::vector<integer_t>& upd,
                  const MPIComm& comm, int P,
                  bool positive_definite=false);
    FrontDenseMPI(const FDMPI_t&) = delete;
    FrontDenseMPI& operator=(FDMPI_t const&) = delete;

    void release_work_memory() override;

    void extend_add();
    void
    extend_add_copy_to_buffers(std::vector<std::vector<scalar_t>>& sbuf,
                               const FMPI_t* pa) const override;
    void
    extadd_blr_copy_to_buffers(std::vector<std::vector<scalar_t>>& sbuf,
                               const FBLRMPI_t* pa) const override;
    void
    extadd_blr_copy_to_buffers_col(std::vector<std::vector<scalar_t>>& sbuf,
                                   const FBLRMPI_t* pa, integer_t begin_col,
                                   integer_t end_col,
                                   const SPOptions<scalar_t>& opts)
      const override;
    void
    extadd_blr_copy_from_buffers(BLRMPI_t& F11, BLRMPI_t& F12,
                                 BLRMPI_t& F21, BLRMPI_t& F22,
                                 scalar_t** pbuf, const FBLRMPI_t* pa)
      const override;
    void
    extadd_blr_copy_from_buffers_col(BLRMPI_t& F11, BLRMPI_t& F12,
                                     BLRMPI_t& F21, BLRMPI_t& F22,
                                     scalar_t** pbuf, const FBLRMPI_t* pa,
                                     integer_t begin_col, integer_t end_col)
      const override;

    void sample_CB(const DistM_t& R, DistM_t& Sr,
                   DistM_t& Sc, F_t* pa) const override;
    void sample_CB(Trans op, const DistM_t& R, DistM_t& S,
                   F_t* pa) const override;

    ReturnCode
    multifrontal_factorization(const SpMat_t& A,
                               const SPOptions<scalar_t>& opts,
                               int etree_level=0, int task_depth=0)
      override;

    DenseM_t schur_complement() const override { return F11_.gather(); }

    void
    forward_multifrontal_solve(DenseM_t& bloc, DistM_t* bdist,
                               DistM_t& bupd, DenseM_t& seqbupd,
                               int etree_level=0) const override;
    void
    backward_multifrontal_solve(DenseM_t& yloc, DistM_t* ydist,
                                DistM_t& yupd, DenseM_t& seqyupd,
                                int etree_level=0) const override;

    void
    extract_CB_sub_matrix_2d(const VecVec_t& I, const VecVec_t& J,
                             std::vector<DistM_t>& B) const override;

    std::string type() const override { return "FrontDenseMPI"; }

    long long node_factor_nonzeros() const override;
    long long dense_node_factor_nonzeros() const override;

    void node_Cholesky_fronts(std::size_t& n, std::size_t& nLU)
      const override;
    // true on the processes outside of the grid, which hold no part of
    // the update block
    bool Hermitian_CB() const override {
      return cholesky_ || !grid()->active();
    }

    void delete_factors() override;

  private:
    DistM_t F11_, F12_, F21_, F22_;
    std::vector<int> piv;
    // F11_ holds the inverse of L11 (strictly lower part), of U11,
    // instead of the factor (see SPOptions::enable_selective_inversion)
    bool inverted_L_ = false, inverted_U_ = false;
    // factor the pivot block F11 by Cholesky if it is positive
    // definite, else by LU (see is_Cholesky in FrontFactory.hpp)
    bool positive_definite_ = false;
    // F11_ holds L of F11 = L L^H (its strict upper triangle is zero),
    // F21_ holds F21 L^-H, F12_ is empty and piv is not used; the
    // same on all processes of the grid (PxPOTRF's info is global)
    bool cholesky_ = false;
#if !defined(STRUMPACK_USE_SLATE_SCALAPACK)
    long long invert_factors(const SPOptions<scalar_t>& opts,
                             double& condL, double& condU);
    void print_inversion(std::ostream& os, double condL, double condU) const;
    // false (and F11 as assembled) if F11 is not positive definite;
    // hermitian: F11 is Hermitian to the bit
    bool factor_Cholesky(long long& flops, bool hermitian);
#endif
    // F11 by LU (and its factors inverted with selective inversion),
    // returns its flops
    long long factor_LU(const SPOptions<scalar_t>& opts,
                        ReturnCode& err_code, double& condL, double& condU);

    // row interchanges (piv) as one permutation, applied to the
    // right-hand side in the forward solve, built at the first solve
    // after each factorization
    mutable LaswpPlan laswp_plan_;

    // Copies of blocks of F11 used by the triangular solves with narrow
    // right-hand sides (lower, upper), rebuilt after each factorization.
    mutable std::shared_ptr<trsmnarrow::Cache> trsm_cache_[2];

    void build_front(const SpMat_t& A);
    ReturnCode partial_factorization(const SPOptions<scalar_t>& opts);

    void fwd_solve_phase2(const DistM_t& F11, const DistM_t& F12,
                          const DistM_t& F21,
                          DistM_t& b, DistM_t& bupd) const;
    void bwd_solve_phase1(const DistM_t& F11, const DistM_t& F12,
                          const DistM_t& F21,
                          DistM_t& y, DistM_t& yupd) const;

#if defined(STRUMPACK_USE_SLATE_SCALAPACK)
    slate::Pivots slate_piv_;
    std::map<slate::Option, slate::Value> slate_opts_;

    slate::Matrix<scalar_t> slate_matrix(const DistM_t& M) const;
#endif

#if defined(STRUMPACK_USE_ZFP)
    LossyMatrix<scalar_t> F11c_, F12c_, F21c_;
    bool compressed_ = false;

    void compress(const SPOptions<scalar_t>& opts);
    void decompress(DistM_t& F11, DistM_t& F12, DistM_t& F21) const;
#endif

    ReturnCode matrix_inertia(const DistM_t& F,
                              integer_t& neg,
                              integer_t& zero,
                              integer_t& pos) const;
    ReturnCode node_inertia(integer_t& neg,
                            integer_t& zero,
                            integer_t& pos) const override;
    ReturnCode node_subnormals(std::size_t& ns,
                               std::size_t& nz) const override;

    using F_t::lchild_;
    using F_t::rchild_;
    using FMPI_t::visit;
    using FMPI_t::grid;
    using FMPI_t::Comm;

    // suppress warnings
    using F_t::sample_CB;
    using F_t::fwd_solve_phase2;
    using F_t::bwd_solve_phase1;
    using F_t::forward_multifrontal_solve;
    using F_t::backward_multifrontal_solve;
    using FMPI_t::extract_CB_sub_matrix_2d;

    template<typename _scalar_t,typename _integer_t> friend class ExtendAdd;
  };

} // end namespace strumpack

#endif // FRONTAL_MATRIX_DENSE_MPI_HPP
