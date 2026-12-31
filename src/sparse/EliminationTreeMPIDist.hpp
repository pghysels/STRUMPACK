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
#ifndef ELIMINATION_TREE_MPI_DIST_HPP
#define ELIMINATION_TREE_MPI_DIST_HPP

#include <algorithm>
#include <cstddef>
#include <algorithm>
#include <functional>
#include <map>

#include "EliminationTreeMPI.hpp"
#include "PropMapSparseMatrix.hpp"
#include "dense/DistributedMatrix.hpp"

namespace strumpack {

  // forward declarations
  template<typename scalar_t,typename integer_t> class MatrixReorderingMPI;
  template<typename scalar_t,typename integer_t> class FrontMPI;
  template<typename scalar_t,typename integer_t> class CSRMatrixMPI;
  template<typename integer_t> class RedistSubTree;

  template<typename scalar_t,typename integer_t>
  class EliminationTreeMPIDist :
    public EliminationTreeMPI<scalar_t,integer_t> {
    using DenseM_t = DenseMatrix<scalar_t>;
    using DenseMW_t = DenseMatrixWrapper<scalar_t>;
    using F_t = Front<scalar_t,integer_t>;
    using FMPI_t = FrontMPI<scalar_t,integer_t>;
    using DistM_t = DistributedMatrix<scalar_t>;
    using Opts_t = SPOptions<scalar_t>;
    using SepRange = std::pair<integer_t,integer_t>;
    using CSRMPI_t = CSRMatrixMPI<scalar_t,integer_t>;
    using Reord_t = MatrixReorderingMPI<scalar_t,integer_t>;

  public:
    EliminationTreeMPIDist(const Opts_t& opts, const CSRMPI_t& A,
                           Reord_t& nd, const MPIComm& comm);

    void update_values(const Opts_t& opts, const CSRMPI_t& A,
                       Reord_t& nd);

    ReturnCode
    multifrontal_factorization(const CompressedSparseMatrix<scalar_t,integer_t>& A,
                               const Opts_t& opts) override;

    void multifrontal_solve_dist(DenseM_t& x,
                                 const std::vector<integer_t>& dist) override;

    /**
     * The solves with Schur variables (Front::schur_solve), for x in
     * the row distribution dist of the input matrix.
     */
    void schur_solve_dist(DenseM_t& x, const std::vector<integer_t>& dist,
                          bool expand);

    std::tuple<int,int,int>
    get_sparse_mapped_destination(const CSRMPI_t& A,
                                  integer_t oi, integer_t oj,
                                  integer_t i, integer_t j,
                                  bool duplicate_fronts) const;

    void separator_reordering(const Opts_t& opts, const CSRMPI_t& A);

  private:
    using EliminationTreeMPI<scalar_t,integer_t>::comm_;
    using EliminationTreeMPI<scalar_t,integer_t>::rank_;
    using EliminationTreeMPI<scalar_t,integer_t>::P_;
    using EliminationTreeMPI<scalar_t,integer_t>::local_range_;
    using EliminationTreeMPI<scalar_t,integer_t>::subtree_ranges_;

    Reord_t& nd_;
    PropMapSparseMatrix<scalar_t,integer_t> Aprop_;
    ProportionalMapping prop_map_;

    /**
     * vector with A.local_rows() elements, storing for each row
     * which process has the corresponding separator entry
     */
    std::vector<int> row_owner_;
    void get_all_pfronts();
    void find_row_owner(const CSRMPI_t& A);

    /**
     * For each row of the reordered matrix, the parallel front it
     * belongs to (its index in all_pfronts_), or -p-1 for a row of
     * rank p's subtree.  The rows come in about 2P ranges, so they are
     * kept as ranges, not as one entry per row on every rank: range s
     * starts at pf_begin_[s] (the first at 0) and has front
     * pf_code_[s].
     */
    std::vector<integer_t> pf_begin_;
    std::vector<int> pf_code_;
    void find_row_front(const CSRMPI_t& A);
    int row_pfront(integer_t r) const {
      return pf_code_[std::upper_bound(pf_begin_.begin(), pf_begin_.end(), r)
                      - pf_begin_.begin() - 1];
    }

    /**
     * The new indices this rank works on: its subtree's and its
     * parallel fronts' separators.
     */
    std::vector<std::pair<integer_t,integer_t>> work_ranges() const {
      std::vector<std::pair<integer_t,integer_t>> r;
      if (local_range_.first < local_range_.second) r.push_back(local_range_);
      for (auto& f : local_pfronts_) r.emplace_back(f.sep_begin, f.sep_end);
      return r;
    }
    /** the ranks [first, second) whose work_ranges hold new index i */
    std::pair<int,int> holders(integer_t i) const {
      auto f = row_pfront(i);
      if (f < 0) return {-f-1, -f};
      return {all_pfronts_[f].P0, all_pfronts_[f].P0 + all_pfronts_[f].P};
    }

    /**
     * Communication pattern for the redistribution of the
     * right-hand side to/from the tree layout in
     * multifrontal_solve_dist, per number of right-hand sides.
     */
    struct SolvePerm {
      bool ready = false;
      integer_t m = 0;
      std::vector<int> scnts, sdispls, rcnts, rdispls;
      // source (row,col) in x of each value sent to the tree layout
      std::vector<integer_t> in_src_r;
      std::vector<int> in_src_c;
      // destination of each value received in the tree layout:
      // local front index (-1: local subtree) and offset
      std::vector<int> in_dst_f;
      std::vector<std::size_t> in_dst_off;
      // source of each value sent back, same encoding as in_dst_*
      std::vector<int> out_src_f;
      std::vector<std::size_t> out_src_off;
      // destination (row,col) in x of each value received back
      std::vector<integer_t> out_dst_r;
      std::vector<int> out_dst_c;
    };
    std::map<int,SolvePerm> solve_perm_;
    using TreeSolve = std::function<void(DenseM_t&,DistM_t*)>;
    void solve_dist(DenseM_t& x, const std::vector<integer_t>& dist,
                    const TreeSolve& solve);
    void multifrontal_solve_dist_cached(DenseM_t& x, const SolvePerm& sp,
                                        const TreeSolve& solve);

    struct ParallelFront {
      ParallelFront() {}
      ParallelFront
      (integer_t lo, integer_t hi, int _P0, int _P, BLACSGrid* g)
        : sep_begin(lo), sep_end(hi), P0(_P0), P(_P),
          prows(g->nprows()), pcols(g->npcols()), grid(g) {}
      integer_t dim_sep() const { return sep_end - sep_begin; }

      static MPI_Datatype pf_mpi_type;
      static MPI_Datatype mpi_type() {
        if (pf_mpi_type == MPI_DATATYPE_NULL) {
          int b[6] = {1, 1, 1, 1, 1, 1};
          MPI_Datatype t[6] =
            {strumpack::mpi_type<integer_t>(), strumpack::mpi_type<integer_t>(),
             strumpack::mpi_type<int>(), strumpack::mpi_type<int>(),
             strumpack::mpi_type<int>(), strumpack::mpi_type<int>()};
          using PF = ParallelFront;
          MPI_Aint o[6] =
            {offsetof(PF, sep_begin), offsetof(PF, sep_end), offsetof(PF, P0),
             offsetof(PF, P), offsetof(PF, prows), offsetof(PF, pcols)};
          MPI_Datatype tmp_mpi_type;
          MPI_Type_create_struct(6, b, o, t, &tmp_mpi_type);
          MPI_Type_create_resized(tmp_mpi_type, 0, sizeof(PF), &pf_mpi_type);
          MPI_Type_free(&tmp_mpi_type);
          MPI_Type_commit(&pf_mpi_type);
        }
        return pf_mpi_type;
      }
      static void free_mpi_type() {
        if (pf_mpi_type != MPI_DATATYPE_NULL) {
          MPI_Type_free(&pf_mpi_type);
          pf_mpi_type = MPI_DATATYPE_NULL;
        }
      }

      integer_t sep_begin, sep_end;
      int P0, P, prows, pcols;
      const BLACSGrid* grid;
    };

    /** all parallel fronts, all parallel fronts on which this process
        is active. */
    std::vector<ParallelFront> all_pfronts_, local_pfronts_;

    void symb_fact(const Opts_t& opts,
                   std::vector<std::vector<integer_t>>& local_upd,
                   std::vector<float>& local_subtree_work,
                   std::vector<integer_t>& dsep_upd, float& dsep_work,
                   std::vector<integer_t>& dleaf_upd, float& dleaf_work,
                   char& dleaf_comp, char& dsep_comp);

    float symb_fact_loc(const Opts_t& opts, integer_t sep,
                        std::vector<std::vector<integer_t>>& upd,
                        std::vector<float>& subtree_work, int depth);

    float front_flops(const Opts_t& opts, float d1, float d2) const;

    std::unique_ptr<F_t>
    prop_map(const Opts_t& opts,
             std::vector<std::vector<integer_t>>& upd,
             std::vector<float>& subtree_work,
             std::vector<integer_t>& dist_upd,
             std::vector<integer_t>& dleaf_upd,
             std::vector<float>& dist_subtree_work,
             integer_t dsep, int P0, int P, int P0_sib, int P_sib,
             const MPIComm& fcomm, int level,
             const std::vector<char>& dcomp);

    std::unique_ptr<F_t>
    prop_map_sub_graphs(const Opts_t& opts,
                        const RedistSubTree<integer_t>& tree,
                        int P0, int P, int P0_sib, int P_sib,
                        const MPIComm& fcomm, int level, bool force_root);

    void comm_dist_sep(integer_t dsep,
                       const std::vector<integer_t>& dupd_send,
                       integer_t& dsep_begin, integer_t& dsep_end,
                       std::vector<integer_t>& dupd_recv,
                       int P0, int P, int P0_sib, int P_sib, int owner);
  };

} // end namespace strumpack

#endif
