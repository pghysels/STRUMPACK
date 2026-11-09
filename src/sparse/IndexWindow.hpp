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
#ifndef STRUMPACK_INDEX_WINDOW_HPP
#define STRUMPACK_INDEX_WINDOW_HPP

#include <vector>
#include <utility>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <cstddef>

namespace strumpack {

  /**
   * \class IndexWindow
   *
   * \brief A map on the indices of the reordered matrix, held on a
   * few disjoint ranges of them, each range as an array.
   *
   * What one MPI rank keeps of a map on all n indices (a permutation,
   * a separator reordering): the ranges of the fronts it works on,
   * instead of n entries on every rank.  The sequential solver holds
   * the single range [0, n).
   */
  template<typename integer_t> class IndexWindow {
  public:
    IndexWindow() = default;

    /**
     * The ranges [first, second), which must not overlap (empty ones
     * are dropped), every entry v.
     */
    IndexWindow(std::vector<std::pair<integer_t,integer_t>> r,
                integer_t v) {
      r.erase(std::remove_if
              (r.begin(), r.end(),
               [](const std::pair<integer_t,integer_t>& p) {
                 return p.first >= p.second; }), r.end());
      std::sort(r.begin(), r.end());
      std::size_t s = 0;
      for (std::size_t k=0; k<r.size(); k++) {
        if (k && r[k].first < r[k-1].second)
          throw std::logic_error
            ("IndexWindow: the ranges [" + std::to_string(r[k-1].first) +
             ", " + std::to_string(r[k-1].second) + ") and [" +
             std::to_string(r[k].first) + ", " +
             std::to_string(r[k].second) + ") overlap");
        b_.push_back(r[k].first);
        e_.push_back(r[k].second);
        o_.push_back(s);
        s += r[k].second - r[k].first;
      }
      v_.assign(s, v);
    }

    /** the ranges held, in increasing order */
    std::vector<std::pair<integer_t,integer_t>> ranges() const {
      std::vector<std::pair<integer_t,integer_t>> r;
      for (std::size_t k=0; k<b_.size(); k++) r.emplace_back(b_[k], e_[k]);
      return r;
    }

    /** the number of entries held */
    std::size_t size() const { return v_.size(); }

    bool holds(integer_t i) const { return find(i) != npos; }

    integer_t operator[](integer_t i) const { return v_[at(i)]; }
    integer_t& operator[](integer_t i) { return v_[at(i)]; }

    /**
     * The entries of [lo, hi), which must lie in one range, as an
     * array: entry i at [i - lo].
     */
    integer_t* span(integer_t lo, integer_t hi) {
      return const_cast<integer_t*>
        (static_cast<const IndexWindow&>(*this).span(lo, hi));
    }
    const integer_t* span(integer_t lo, integer_t hi) const {
      if (lo >= hi) return &none_;
      auto k = std::upper_bound(b_.begin(), b_.end(), lo) - b_.begin();
      if (k == 0 || hi > e_[k-1])
        throw std::logic_error
          ("IndexWindow: [" + std::to_string(lo) + ", " + std::to_string(hi)
           + ") is not held on this rank");
      return v_.data() + o_[k-1] + (lo - b_[k-1]);
    }

    /** all entries, range after range */
    const std::vector<integer_t>& values() const { return v_; }

  private:
    static constexpr std::size_t npos = std::size_t(-1);
    std::vector<integer_t> b_, e_, v_;
    std::vector<std::size_t> o_;
    integer_t none_ = 0;  // what span gives for an empty range

    std::size_t find(integer_t i) const {
      auto k = std::upper_bound(b_.begin(), b_.end(), i) - b_.begin();
      if (k == 0 || i >= e_[k-1]) return npos;
      return o_[k-1] + (i - b_[k-1]);
    }
    std::size_t at(integer_t i) const {
      auto p = find(i);
      if (p == npos)
        throw std::logic_error
          ("IndexWindow: index " + std::to_string(i) +
           " is not held on this rank");
      return p;
    }
  };

  /**
   * A front's own entries of a map on the reordered indices, its
   * separator's [lo, lo + dim_sep), indexed by those indices: s[i] and
   * s + i for i in the separator.
   */
  template<typename integer_t> struct SepEntries {
    integer_t* p;
    integer_t lo;
    integer_t& operator[](integer_t i) const { return p[i - lo]; }
    integer_t* operator+(integer_t i) const { return p + (i - lo); }
  };

  /**
   * \class RowPermLookup
   *
   * \brief The new index (perm) of a row of the input matrix, for the
   * rows [lo, hi) one rank holds and the other rows its rows have
   * nonzeros in.
   */
  template<typename integer_t> class RowPermLookup {
  public:
    /**
     * own[r - lo] for the rows [lo, hi) (not copied: it must outlive
     * this), perm[k] for rows[k], rows sorted.
     */
    RowPermLookup(integer_t lo, integer_t hi, const integer_t* own,
                  std::vector<integer_t> rows,
                  std::vector<integer_t> perm)
      : lo_(lo), hi_(hi), own_(own), rows_(std::move(rows)),
        perm_(std::move(perm)) {}

    integer_t operator()(integer_t r) const {
      if (r >= lo_ && r < hi_) return own_[r - lo_];
      auto it = std::lower_bound(rows_.begin(), rows_.end(), r);
      if (it == rows_.end() || *it != r)
        throw std::logic_error
          ("RowPermLookup: row " + std::to_string(r) +
           " is neither this rank's nor referenced by its rows");
      return perm_[it - rows_.begin()];
    }

  private:
    integer_t lo_, hi_;
    const integer_t* own_;
    std::vector<integer_t> rows_, perm_;
  };

} // end namespace strumpack

#endif // STRUMPACK_INDEX_WINDOW_HPP
