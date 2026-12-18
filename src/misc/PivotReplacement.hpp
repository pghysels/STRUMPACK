/*
 * Helpers for SPOptions::replace_tiny_pivots(): how a floored pivot is
 * written, and how many were floored.  Private header -- included by the
 * front implementation files, not by any installed header.
 */
#ifndef STRUMPACK_PIVOT_REPLACEMENT_HPP
#define STRUMPACK_PIVOT_REPLACEMENT_HPP

#include <atomic>

namespace strumpack {

  /**
   * Floor a pivot's magnitude at thresh while KEEPING ITS PHASE.  Of all z
   * with |z| = thresh this is the one closest to p: writing p = r*exp(i*t),
   * |thresh*exp(i*phi) - p|^2 = thresh^2 + r^2 - 2*r*thresh*cos(phi-t) is
   * minimised at phi = t, giving |z-p| = thresh-r.  So this is the SMALLEST
   * modification that achieves the floor, and never larger than landing on
   * the real axis, which costs up to thresh+r.
   *
   * For real scalars it reduces to +-thresh chosen by sign, bit for bit --
   * the behaviour this code had before -- so real builds are unchanged.  For
   * COMPLEX scalars, forcing the pivot onto the real axis discarded the
   * imaginary part, which on a time-harmonic problem carries the loss and
   * radiation physics, and rotated a purely imaginary pivot by 90 degrees.
   *
   * |p| is passed in because every caller has just computed it.  p == 0 has
   * no phase to keep and dividing by it would produce NaN, silently poisoning
   * the whole factor, so that case falls back to a real thresh.
   */
  template<typename scalar_t, typename real_t> inline scalar_t
  pivot_at_threshold(const scalar_t& p, real_t absp, real_t thresh) {
    return (absp == real_t(0)) ? scalar_t(thresh) : p * (thresh / absp);
  }

  /**
   * Diagnostic counter: how many pivots were actually floored.  Process-local
   * and summed over ranks when printed, so a run says whether the option
   * touched a handful of pivots or millions.  The device kernels keep their
   * own counters, read back once per factorization (gpu::replaced_pivots()).
   */
  inline std::atomic<long long>& replaced_pivots_counter() {
    static std::atomic<long long> c{0};
    return c;
  }
  inline void add_replaced_pivots(long long n) {
    if (n) replaced_pivots_counter().fetch_add(n, std::memory_order_relaxed);
  }
  inline long long replaced_pivots() {
    return replaced_pivots_counter().load(std::memory_order_relaxed);
  }
  inline void reset_replaced_pivots() {
    replaced_pivots_counter().store(0, std::memory_order_relaxed);
  }

} // end namespace strumpack

#endif // STRUMPACK_PIVOT_REPLACEMENT_HPP
