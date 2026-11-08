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
 */
#ifndef STRUMPACK_BITCOMP_PANEL_HPP
#define STRUMPACK_BITCOMP_PANEL_HPP

#include <cstddef>
#include <functional>
#include <vector>

#include "DenseMatrix.hpp"

namespace strumpack {

  /**
   * A dense block kept lossy-compressed with nvCOMP's Bitcomp (its host
   * codec), for the off-diagonal factors of the dense fronts under H2
   * compression (--h2_compress_factors 1 or 2, a build with
   * STRUMPACK_USE_BITCOMP).
   *
   * The block is cut into chunks of whole columns, about 512 KB each,
   * every one quantized so that no entry moves by more than tol times the
   * block's largest entry.  The only use is the triangular solve's
   * y -= A x, which decompresses one chunk at a time into a small scratch
   * and multiplies it there, so the block is never decompressed whole and
   * each chunk is read from memory compressed (the dense factors compress
   * 13-24x at tol 2e-4, Poisson 200^3).
   */
  template<typename scalar_t> class BitcompPanel {
  public:
    BitcompPanel() = default;
    /**
     * Compress A (rows x cols, any leading dimension): every entry within
     * tol * max|A| (of the real and imaginary parts, for a complex A).
     * Throws when the build has no Bitcomp.
     */
    BitcompPanel(const DenseMatrix<scalar_t>& A, double tol);
    ~BitcompPanel();
    BitcompPanel(const BitcompPanel&) = delete;
    BitcompPanel& operator=(const BitcompPanel&) = delete;
    BitcompPanel(BitcompPanel&& p) noexcept { *this = std::move(p); }
    BitcompPanel& operator=(BitcompPanel&& p) noexcept;

    /** Whether this holds a block. */
    bool active() const { return active_; }
    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }
    /** The bytes this holds. */
    std::size_t memory() const;

    /**
     * y -= this * x, x cols() x nrhs, y rows() x nrhs.
     */
    void mult_sub(const DenseMatrix<scalar_t>& x,
                  DenseMatrix<scalar_t>& y) const;

    /** Whether the build has Bitcomp. */
    static bool available();

    /**
     * f(0), ..., f(n-1) as OpenMP tasks: of the current team when called
     * inside a parallel region (the elimination tree's tasks, whose idle
     * threads then take them), else in a region of their own.  Returns
     * when all are done.
     */
    static void for_tasks(std::size_t n,
                          const std::function<void(std::size_t)>& f);

  private:
    bool active_ = false;
    std::size_t rows_ = 0, cols_ = 0;
    std::size_t ccols_ = 0;            // columns a chunk
    std::vector<std::size_t> off_;     // chunk c: data_[off_[c], off_[c+1])
    std::vector<char> data_;

    void release();
  };

} // end namespace strumpack

#endif // STRUMPACK_BITCOMP_PANEL_HPP
