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
#include <array>
#include <cstdint>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <mutex>

#include "FrontGPU.hpp"
#include "misc/PivotReplacement.hpp"
#include "FrontGPUKernels.hpp"
#if defined(STRUMPACK_USE_CUDA) && defined(STRUMPACK_USE_BITCOMP)
#include <limits>
#include <nvcomp/native/bitcomp.h>
#endif
#if defined(STRUMPACK_FRONTGPU_DEVICE_SOLVE)
#include <cstring>
#include <unordered_map>
#include "dense/CUDAWrapper.hpp"
#include "dense/MAGMAWrapper.hpp"
#endif

#if defined(STRUMPACK_USE_MPI)
#include "ExtendAdd.hpp"
#include "FrontMPI.hpp"
#include "FrontBLRMPI.hpp"
#if defined(STRUMPACK_USE_CUDA)
#include "dense/CUDAWrapper.hpp"
#endif
#endif


namespace strumpack {

  namespace {
    // The pinned host memory of a subtree's factorization (the factors'
    // staging, the small fronts' data, the assembly lists), kept for the
    // run and lent to one subtree at a time: each subtree pinned ~0.4 GB
    // afresh and unpinned it again at its end, ~0.3 s a subtree (4.6 of a
    // critical rank's 9.4 s of dense subtrees under H2 fronts, Poisson
    // 400^3, 64 ranks).  A subtree that finds it lent pins its own, as
    // before.  Never freed: the CUDA runtime's shutdown would race a static
    // destructor.
    class PinnedLease {
    public:
      explicit PinnedLease(std::size_t bytes) {
        auto& c = cache();
        std::lock_guard<std::mutex> lock(c.m);
        if (c.lent) return;
        if (c.mem.size() < bytes) {
          const std::size_t grown = std::max(bytes, c.mem.size() + c.mem.size()/4);
          c.mem = gpu::HostMemory<char>();
          c.mem = gpu::HostMemory<char>(grown);
        }
        c.lent = true;
        data_ = c.mem.data();
      }
      ~PinnedLease() {
        if (!data_) return;
        auto& c = cache();
        std::lock_guard<std::mutex> lock(c.m);
        c.lent = false;
      }
      PinnedLease(const PinnedLease&) = delete;
      PinnedLease& operator=(const PinnedLease&) = delete;
      // null when another subtree holds the memory
      char* data() const { return data_; }
    private:
      struct Cache {
        std::mutex m;
        bool lent = false;
        gpu::HostMemory<char> mem;
      };
      static Cache& cache() {
        static Cache* c = new Cache;
        return *c;
      }
      char* data_ = nullptr;
    };

    // n entries from the device to new host memory through the two pinned
    // halves of m entries each, the threads copying a piece out while the
    // next comes over (a synchronous copy into a new block faults its
    // pages in on one thread); without halves (m = 0), directly
    template<typename T> void staged_to_host
    (T* dst, const T* src, std::size_t n, T* pinned, std::size_t m,
     gpu::Stream& s) {
      if (!n) return;
      if (!m) {
        s.synchronize();
        gpu::copy_device_to_host(dst, src, n);
        return;
      }
      const std::size_t pieces = (n + m - 1) / m;
      T* pin[2] = {pinned, pinned + m};
      gpu::Event got[2];
      auto start = [&](std::size_t k) {
        const std::size_t at = k * m;
        gpu::copy_device_to_host_async<T>
          (pin[k % 2], src + at, std::min(m, n - at), s);
        got[k % 2].record(s);
      };
      start(0);
      for (std::size_t k=0; k<pieces; k++) {
        if (k+1 < pieces) start(k+1);
        got[k % 2].synchronize();
        const std::size_t at = k * m, mk = std::min(m, n - at);
        const T* p = pin[k % 2];
#pragma omp parallel for schedule(static)
        for (std::size_t i=0; i<mk; i++) dst[at+i] = p[i];
      }
    }

#if defined(STRUMPACK_USE_CUDA)
    // The reads of a CB left on the device (an H2 parent's entries and
    // sketches): their own stream, never destroyed (as the pinned cache),
    // and stream-ordered device memory, so that they do not synchronize
    // the device under the parent's H2 work.
    cudaStream_t cb_stream() {
      static cudaStream_t s = [] {
        cudaStream_t x;
        gpu_check(cudaStreamCreateWithFlags(&x, cudaStreamNonBlocking));
        return x;
      }();
      return s;
    }
    // host arrays to one device allocation (null when it does not fit)
    struct DeviceBatch {
      char* base = nullptr;
      std::size_t bytes = 0;
      explicit DeviceBatch(std::size_t b) : bytes(b) {
        if (b && cudaMallocAsync((void**)&base, b, cb_stream()) != cudaSuccess) {
          (void)cudaGetLastError();
          base = nullptr;
        }
      }
      ~DeviceBatch() { if (base) cudaFreeAsync(base, cb_stream()); }
      DeviceBatch(const DeviceBatch&) = delete;
      DeviceBatch& operator=(const DeviceBatch&) = delete;
      template<typename T> T* at(std::size_t off) const {
        return reinterpret_cast<T*>(base + off);
      }
      void upload(std::size_t off, const void* src, std::size_t n) const {
        if (n) gpu_check(cudaMemcpyAsync(base + off, src, n, cudaMemcpyHostToDevice, cb_stream()));
      }
    };
    // Sub-region offsets inside a DeviceBatch must meet the alignment of
    // EVERY type read at them, and `at<T>` does no adjusting: it hands back
    // base + off.  cudaMallocAsync aligns `base` to 256, so only the offsets
    // matter -- and `scalar_t` can be std::complex<double>, 16 bytes, which
    // the kernels load and store as one 16-byte vector.  Rounding the regions
    // to 8 therefore built a legal offset for int/double/item/task and an
    // ILLEGAL one for scalar_t whenever the preceding regions summed to
    // 8 mod 16, which faults as "misaligned address".  Two sites take a
    // scalar_t* at such an offset (the `dout` of cb_gather and of cb_sketch).
    // Real-valued runs never saw it because 8 is enough for a double; it
    // surfaced on NSTX-U order 3, the first complex problem with enough
    // fronts for the sum to land wrong (job 61060171, all four arms).
    // 16 covers every scalar_t, and the few padding bytes a region are
    // irrelevant next to the data.  The totals passed to DeviceBatch are
    // built from these same values, so offsets and allocation stay in step.
    inline std::size_t align16(std::size_t b) { return (b + 15) / 16 * 16; }

    // stream-ordered device memory, released on its stream (a cudaFree
    // would wait for the whole device, other threads' work included)
    struct StreamBuf {
      char* p = nullptr;
      cudaStream_t s = nullptr;
      StreamBuf(std::size_t b, cudaStream_t st) : s(st) {
        if (b && cudaMallocAsync((void**)&p, b, s) != cudaSuccess) {
          (void)cudaGetLastError();
          p = nullptr;
          throw std::bad_alloc();
        }
      }
      ~StreamBuf() { if (p) cudaFreeAsync(p, s); }
      StreamBuf(const StreamBuf&) = delete;
      StreamBuf& operator=(const StreamBuf&) = delete;
    };
#endif

#if defined(STRUMPACK_USE_CUDA) && defined(STRUMPACK_USE_BITCOMP)
    void bitcomp_check(bitcompResult_t r, const char* what) {
      if (r != BITCOMP_SUCCESS)
        throw std::runtime_error
          (std::string("Bitcomp ") + what + " failed: " + std::to_string(int(r)));
    }
    template<typename real_t> bitcompDataType_t bitcomp_dtype();
    template<> bitcompDataType_t bitcomp_dtype<double>()
    { return BITCOMP_FP64_DATA; }
    template<> bitcompDataType_t bitcomp_dtype<float>()
    { return BITCOMP_FP32_DATA; }
    bitcompResult_t batch_compress
    (bitcompHandle_t h, const void* const* in, void* const* out,
     const std::size_t* nbytes, std::size_t* osize, double* delta) {
      return bitcompBatchCompressLossy_fp64
        (h, reinterpret_cast<const double* const*>(in), out, nbytes, osize, delta);
    }
    bitcompResult_t batch_compress
    (bitcompHandle_t h, const void* const* in, void* const* out,
     const std::size_t* nbytes, std::size_t* osize, float* delta) {
      return bitcompBatchCompressLossy_fp32
        (h, reinterpret_cast<const float* const*>(in), out, nbytes, osize, delta);
    }
    inline std::size_t up16(std::size_t b) { return (b + 15) / 16 * 16; }
    // the staging of a level's compression: its groups of panels fit it
    constexpr std::size_t kCompressStaging = std::size_t(256) << 20;
    // the compression ratio a kept copy is estimated at (the dense fronts'
    // panels measured 13-24x at the H2 rule, Poisson 200^3)
    constexpr std::size_t kKeepRatio = 8;
#endif

#if defined(STRUMPACK_FRONTGPU_DEVICE_SOLVE) && defined(STRUMPACK_USE_BITCOMP)
    // The device scratch of the compressed device solves, where a level's
    // panels are decompressed for its products: the subtrees solving at
    // once share these, each taking one for its call (a subtree's own,
    // for the run, would be its largest level's panels, uncompressed).
    class SolveScratch {
      std::mutex m_;
      std::vector<gpu::DeviceMemory<char>> free_;
    public:
      gpu::DeviceMemory<char> take(std::size_t bytes) {
        {
          std::lock_guard<std::mutex> g(m_);
          int best = -1;
          for (int i=0; i<int(free_.size()); i++)
            if (free_[i].size() >= bytes &&
                (best < 0 || free_[i].size() < free_[best].size()))
              best = i;
          if (best >= 0) {
            auto d = std::move(free_[best]);
            free_.erase(free_.begin() + best);
            return d;
          }
          // none is large enough: the largest goes, a larger one comes
          if (!free_.empty())
            free_.erase(std::max_element
                        (free_.begin(), free_.end(),
                         [](const gpu::DeviceMemory<char>& a,
                            const gpu::DeviceMemory<char>& b) {
                           return a.size() < b.size(); }));
        }
        return gpu::DeviceMemory<char>(bytes);
      }
      void give(gpu::DeviceMemory<char>&& d) {
        std::lock_guard<std::mutex> g(m_);
        free_.push_back(std::move(d));
      }
    };
    // never freed (as the pinned cache: CUDA may be gone at exit)
    SolveScratch& solve_scratch() {
      static SolveScratch* s = new SolveScratch;
      return *s;
    }
#endif
  }

  template<typename scalar_t, typename integer_t> class LevelInfo {
    using F_t = Front<scalar_t,integer_t>;
    using FG_t = FrontGPU<scalar_t,integer_t>;
    using DenseMW_t = DenseMatrixWrapper<scalar_t>;
    using SpMat_t = CompressedSparseMatrix<scalar_t,integer_t>;

  public:
    LevelInfo() {}

    LevelInfo(const std::vector<F_t*>& fronts, gpu::Handle& handle,
              int max_streams, const SpMat_t* A=nullptr) {
      f.reserve(fronts.size());
      for (auto& F : fronts)
        f.push_back(dynamic_cast<FG_t*>(F));
      // This pragma causes "internal error: null pointer" on the
      // intel compiler.  It seems to be because the variables are
      // class members.
      // #pragma omp parallel for reduction(+:L_size,U_size,Schur_size,piv_size,total_upd_size,N8,N16,N24,N32,factors_small) reduction(max:max_dsep)
      for (std::size_t i=0; i<f.size(); i++) {
        auto F = f[i];
        const std::size_t dsep = F->dim_sep();
        const std::size_t dupd = F->dim_upd();
        L_size += dsep*(dsep + dupd);
        U_size += dsep*dupd;
        Schur_size += dupd*dupd;
        piv_size += dsep;
        total_upd_size += dupd;
        if (dsep <= 32) {
          factors_small += dsep*(dsep + 2*dupd);
          if (dsep <= 8)       N8++;
          else if (dsep <= 16) N16++;
          else if (dsep <= 24) N24++;
          else N32++;
        } else
          getrf_work_size = std::max
            (getrf_work_size, std::max
             (gpu::getrf_buffersize<scalar_t>(handle, dsep),
              gpu::getrs_buffersize<scalar_t>
              (handle, Trans::N, dsep, dupd, dsep, dsep)));
      }
      small_fronts = N8 + N16 + N24 + N32;
      if (small_fronts && small_fronts != f.size())
        std::partition
          (f.begin(), f.end(), [](const FG_t* const& a) -> bool {
            return a->dim_sep() <= 32; });
      if (A) {
        auto N = f.size();
        elems11.resize(N+1);
        elems12.resize(N+1);
        elems21.resize(N+1);
        Isize.resize(N+1);
#pragma omp parallel for
        for (std::size_t i=0; i<N; i++) {
          auto& F = *(f[i]);
          A->count_front_elements
            (F.sep_begin(), F.sep_end(), F.upd(),
             elems11[i+1], elems12[i+1], elems21[i+1]);
          if (F.lchild_) Isize[i+1] += F.lchild_->dim_upd();
          if (F.rchild_) Isize[i+1] += F.rchild_->dim_upd();
        }
        for (std::size_t i=0; i<N; i++) {
          elems11[i+1] += elems11[i];
          elems12[i+1] += elems12[i];
          elems21[i+1] += elems21[i];
          Isize[i+1] += Isize[i];
        }
      }
      factor_size = L_size + U_size;

      factor_bytes = sizeof(scalar_t) * factor_size;
      factor_bytes = gpu::round_up(factor_bytes);

      work_bytes = sizeof(scalar_t) * (Schur_size + getrf_work_size * max_streams);
      work_bytes = gpu::round_up(work_bytes);
      work_bytes += sizeof(int) * (piv_size + f.size());
      work_bytes = gpu::round_up(work_bytes);
      work_bytes += sizeof(gpu::FrontData<scalar_t>) * (N8 + N16 + N24 + N32);
      work_bytes = gpu::round_up(work_bytes);

      ea_bytes = sizeof(gpu::AssembleData<scalar_t>) * f.size();
      ea_bytes = gpu::round_up(ea_bytes);
      ea_bytes += sizeof(std::size_t) * Isize.back();
      ea_bytes = gpu::round_up(ea_bytes);
      ea_bytes += sizeof(Triplet<scalar_t>) * (elems11.back() + elems12.back() + elems21.back());
      ea_bytes = gpu::round_up(ea_bytes);
    }

    void print_info(int l, int lvls) {
      std::cout << "#  level " << l << " of " << lvls
                << " has " << f.size() << " nodes and "
                << N8 << " <=8, " << N16 << " <=16, "
                << N24 << " <=24, " << N32 << " <=32, needs "
                << factor_bytes / 1.e6
                << " MB for factors, "
                << Schur_size * sizeof(scalar_t) / 1.e6
                << " MB for Schur complements" << std::endl;
    }

    void flops(long long& level_flops, long long& small_flops) {
      level_flops = small_flops = 0;
      auto N = f.size();
#pragma omp parallel for reduction(+: level_flops, small_flops)
      for (std::size_t i=0; i<N; i++) {
        auto F = f[i];
        auto flops = LU_flops(F->F11_) +
          gemm_flops(Trans::N, Trans::N, scalar_t(-1.),
                     F->F21_, F->F12_, scalar_t(1.)) +
          trsm_flops(Side::L, scalar_t(1.), F->F11_, F->F12_) +
          trsm_flops(Side::R, scalar_t(1.), F->F11_, F->F21_);
        level_flops += flops;
        if (F->dim_sep() <= 32)
          small_flops += flops;
      }
    }

    /*
     * first store L factors, then U factors,
     *  F11, F21, F11, F21, ..., F12, F12, ...
     */
    void set_factor_pointers(scalar_t* factors) {
      for (auto F : f) {
        const std::size_t dsep = F->dim_sep();
        const std::size_t dupd = F->dim_upd();
        F->F11_ = DenseMW_t(dsep, dsep, factors, dsep); factors += dsep*dsep;
        F->F12_ = DenseMW_t(dsep, dupd, factors, dsep); factors += dsep*dupd;
        F->F21_ = DenseMW_t(dupd, dsep, factors, dupd); factors += dupd*dsep;
      }
    }

    void set_pivot_pointers(int* pmem) {
      for (auto F : f) {
        F->piv_ = pmem;
        pmem += F->dim_sep();
      }
    }

    void set_work_pointers(void* wmem, int max_streams) {
      auto schur = gpu::aligned_ptr<scalar_t>(wmem);
      for (auto F : f) {
        const int dupd = F->dim_upd();
        if (dupd) {
          F->F22_ = DenseMW_t(dupd, dupd, schur, dupd);
          schur += dupd*dupd;
        }
      }
      dev_getrf_work = schur;
      schur += max_streams * getrf_work_size;
      auto imem = gpu::aligned_ptr<int>(schur);
      for (auto F : f) {
        F->piv_ = imem;
        imem += F->dim_sep();
      }
      dev_getrf_err = imem;   imem += f.size();
      auto fdat = gpu::aligned_ptr<gpu::FrontData<scalar_t>>(imem);
      f8  = fdat;  fdat += N8;
      f16 = fdat;  fdat += N16;
      f24 = fdat;  fdat += N24;
      f32 = fdat;  fdat += N32;
    }

    int align = 0;
    std::vector<FG_t*> f;
    std::size_t L_size = 0, U_size = 0, factor_size = 0,
      factors_small = 0, Schur_size = 0, piv_size = 0,
      total_upd_size = 0;
    std::size_t N8 = 0, N16 = 0, N24 = 0, N32 = 0, small_fronts = 0;
    std::size_t work_bytes = 0, ea_bytes = 0, factor_bytes = 0;
    std::vector<std::size_t> elems11, elems12, elems21, Isize;
    scalar_t* dev_getrf_work = nullptr;
    int* dev_getrf_err = nullptr;
    std::int64_t getrf_work_size = 0;
    gpu::FrontData<scalar_t> *f8 = nullptr, *f16 = nullptr,
      *f24 = nullptr, *f32 = nullptr;
  };


  template<typename scalar_t,typename integer_t>
  FrontGPU<scalar_t,integer_t>::FrontGPU
  (integer_t sep, integer_t sep_begin, integer_t sep_end,
   std::vector<integer_t>& upd)
    : F_t(nullptr, nullptr, sep, sep_begin, sep_end, upd) {}

  template<typename scalar_t,typename integer_t>
  FrontGPU<scalar_t,integer_t>::~FrontGPU() {
#if defined(STRUMPACK_COUNT_FLOPS)
    const std::size_t dupd = dim_upd();
    const std::size_t dsep = dim_sep();
    // (compressed: the panels were counted off then, and count themselves)
    if (cF12_.active() || cF21_.active()) {
      STRUMPACK_SUB_MEMORY(dsep*dsep*sizeof(scalar_t));
    } else {
      STRUMPACK_SUB_MEMORY(dsep*(dsep+2*dupd)*sizeof(scalar_t));
    }
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::compress_panels(double tol) {
    if (!dim_sep() || !dim_upd()) return;
    cF12_ = BitcompPanel<scalar_t>(F12_, tol);
    cF21_ = BitcompPanel<scalar_t>(F21_, tol);
    STRUMPACK_SUB_MEMORY(2*std::size_t(dim_sep())*dim_upd()*sizeof(scalar_t));
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::compress_level(LInfo_t& L, double tol) {
    // a task a front, whose panels' chunks are tasks too (BitcompPanel)
    BitcompPanel<scalar_t>::for_tasks
      (L.f.size(), [&](std::size_t i) { L.f[i]->compress_panels(tol); });
    host_F11_only(L);
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::host_F11_only(LInfo_t& L) {
    std::size_t n11 = 0;
    for (auto F : L.f) n11 += std::size_t(F->dim_sep()) * F->dim_sep();
    std::unique_ptr<scalar_t[]> f11(new scalar_t[std::max<std::size_t>(n11, 1)]);
    scalar_t* p = f11.get();
    for (auto F : L.f) {
      const std::size_t dsep = F->dim_sep();
      std::copy(F->F11_.data(), F->F11_.data() + dsep*dsep, p);
      F->F11_ = DenseMW_t(dsep, dsep, p, dsep);
      F->F12_ = DenseMW_t();
      F->F21_ = DenseMW_t();
      p += dsep*dsep;
    }
    L.f[0]->host_factors_ = std::move(f11);
  }

#if defined(STRUMPACK_USE_CUDA) && defined(STRUMPACK_USE_BITCOMP)
  template<typename scalar_t,typename integer_t> bool
  FrontGPU<scalar_t,integer_t>::compress_level_device
  (LInfo_t& L, double tol, const scalar_t* dlev, const int* dpiv,
   std::vector<gpu::DeviceMemory<char>>* keep, gpu::Stream& gs,
   scalar_t* pinned, std::size_t max_pinned) {
    using real_t = typename RealType<scalar_t>::value_type;
    using BP = BitcompPanel<scalar_t>;
    constexpr std::size_t per = sizeof(scalar_t) / sizeof(real_t);
    cudaStream_t stream = gpu::get_cuda_stream(gs);
    // each front's F11 in the level's layout (LevelInfo::set_factor_pointers)
    std::vector<std::size_t> o11(L.f.size());
    std::size_t n11 = 0;
    for (std::size_t i=0, o=0; i<L.f.size(); i++) {
      const std::size_t ds = L.f[i]->dim_sep(), du = L.f[i]->dim_upd();
      o11[i] = o;
      o += ds*(ds + 2*du);
      n11 += ds*ds;
    }
    // the panels, F12 then F21 of every front with both, and their
    // chunks, as BitcompPanel cuts them
    struct Panel {
      FG_t* f; bool f21; std::size_t rows, cols, off, c0, c1;
    };
    std::vector<Panel> P;
    std::vector<gpu::AbsMaxItem> items;
    std::vector<std::size_t> cbytes;
    for (std::size_t i=0; i<L.f.size(); i++) {
      auto F = L.f[i];
      const std::size_t ds = F->dim_sep(), du = F->dim_upd();
      if (!ds || !du) continue;
      const std::size_t o = o11[i] + ds*ds;
      for (int k=0; k<2; k++) {
        Panel p{F, k == 1, k ? du : ds, k ? ds : du, o + (k ? ds*du : 0),
                items.size(), 0};
        const std::size_t cc = BP::chunk_columns(p.rows);
        for (std::size_t j0=0; j0<p.cols; j0+=cc) {
          const std::size_t n = std::min(cc, p.cols - j0) * p.rows;
          items.push_back({dlev + p.off + j0*p.rows, n*per});
          cbytes.push_back(n*sizeof(scalar_t));
        }
        p.c1 = items.size();
        P.push_back(p);
      }
    }
    std::vector<gpu::DeviceMemory<char>> stores;
    try {
      if (!P.empty()) {
        const std::size_t nch = items.size();
        // the chunks' largest entries, then the panels' and their steps
        // (error <= delta/2, Bitcomp rounds delta down to a power of two)
        std::vector<real_t> cmax(nch), delta(nch);
        {
          StreamBuf d(nch*(sizeof(gpu::AbsMaxItem) + sizeof(real_t)), stream);
          auto ditems = reinterpret_cast<gpu::AbsMaxItem*>(d.p);
          auto dmax = reinterpret_cast<real_t*>(d.p + nch*sizeof(gpu::AbsMaxItem));
          gpu_check(cudaMemcpyAsync(ditems, items.data(), nch*sizeof(gpu::AbsMaxItem),
                                    cudaMemcpyHostToDevice, stream));
          gpu::chunk_absmax<real_t>(ditems, int(nch), dmax, stream);
          gpu_check(cudaMemcpyAsync(cmax.data(), dmax, nch*sizeof(real_t),
                                    cudaMemcpyDeviceToHost, stream));
          gpu_check(cudaStreamSynchronize(stream));
        }
        for (auto& p : P) {
          real_t m = 0;
          for (auto c=p.c0; c<p.c1; c++) m = std::max(m, cmax[c]);
          const real_t dl = std::max
            (real_t(2 * tol * m), std::numeric_limits<real_t>::min());
          for (auto c=p.c0; c<p.c1; c++) delta[c] = dl;
        }
        // each chunk's worst case in the staging, which whole panels share
        std::vector<std::size_t> slot(nch);
        std::size_t total = 0, widest = 0;
        for (auto& p : P) {
          std::size_t w = 0;
          for (auto c=p.c0; c<p.c1; c++) {
            slot[c] = gpu::round_up(bitcompMaxBuflen(cbytes[c]));
            w += slot[c];
          }
          total += w;
          widest = std::max(widest, w);
        }
        StreamBuf staging(std::min(total, std::max(kCompressStaging, widest)), stream);
        const std::size_t sbytes = std::min(total, std::max(kCompressStaging, widest));
        // the batches' device arrays: inputs, outputs, sizes, compressed
        // sizes, steps, and the packing's spans
        const std::size_t a8 = align16(nch*sizeof(void*)), s8 = align16(nch*sizeof(std::size_t)),
          r8 = align16(nch*sizeof(real_t));
        StreamBuf meta(2*a8 + 2*s8 + r8 + nch*sizeof(gpu::CopySpan), stream);
        auto din = reinterpret_cast<const void**>(meta.p);
        auto dout = reinterpret_cast<void**>(meta.p + a8);
        auto dnb = reinterpret_cast<std::size_t*>(meta.p + 2*a8);
        auto dos = reinterpret_cast<std::size_t*>(meta.p + 2*a8 + s8);
        auto ddl = reinterpret_cast<real_t*>(meta.p + 2*a8 + 2*s8);
        auto dsp = reinterpret_cast<gpu::CopySpan*>(meta.p + 2*a8 + 2*s8 + r8);
        {
          std::vector<const void*> in(nch);
          for (std::size_t c=0; c<nch; c++) in[c] = items[c].p;
          gpu_check(cudaMemcpyAsync(din, in.data(), nch*sizeof(void*), cudaMemcpyHostToDevice, stream));
          gpu_check(cudaMemcpyAsync(dnb, cbytes.data(), nch*sizeof(std::size_t), cudaMemcpyHostToDevice, stream));
          gpu_check(cudaMemcpyAsync(ddl, delta.data(), nch*sizeof(real_t), cudaMemcpyHostToDevice, stream));
        }
        for (std::size_t p0=0; p0<P.size(); ) {
          // a group: whole panels whose worst cases fit the staging
          std::size_t p1 = p0, used = 0;
          while (p1 < P.size()) {
            std::size_t w = 0;
            for (auto c=P[p1].c0; c<P[p1].c1; c++) w += slot[c];
            if (p1 > p0 && used + w > sbytes) break;
            used += w;
            p1++;
          }
          const std::size_t k0 = P[p0].c0, k1 = P[p1-1].c1, ng = k1 - k0;
          std::vector<void*> out(ng);
          for (std::size_t c=k0, at=0; c<k1; at+=slot[c], c++) out[c-k0] = staging.p + at;
          gpu_check(cudaMemcpyAsync(dout + k0, out.data(), ng*sizeof(void*), cudaMemcpyHostToDevice, stream));
          bitcompHandle_t h;
          bitcomp_check(bitcompCreateBatchPlan(&h, ng, bitcomp_dtype<real_t>(),
                                               BITCOMP_LOSSY_FP_TO_SIGNED,
                                               BITCOMP_DEFAULT_ALGO), "plan");
          std::vector<std::size_t> os(ng);
          try {
            bitcomp_check(bitcompSetStream(h, stream), "stream");
            bitcomp_check(batch_compress(h, din + k0, dout + k0, dnb + k0, dos + k0, ddl + k0),
                          "compression");
            gpu_check(cudaMemcpyAsync(os.data(), dos + k0, ng*sizeof(std::size_t),
                                      cudaMemcpyDeviceToHost, stream));
            gpu_check(cudaStreamSynchronize(stream));
          } catch (...) { bitcompDestroyPlan(h); throw; }
          bitcompDestroyPlan(h);
          // packed: each chunk at a multiple of 16, the panels one after
          // another, so a panel's chunk offsets are BitcompPanel's
          std::vector<std::size_t> at(ng+1, 0);
          for (std::size_t c=0; c<ng; c++) at[c+1] = at[c] + up16(os[c]);
          const std::size_t bytes = at[ng];
          gpu::DeviceMemory<char> kept;
          std::unique_ptr<StreamBuf> tmp;
          char* pk = nullptr;
          if (keep) { kept = gpu::DeviceMemory<char>(bytes); pk = kept; }
          else { tmp.reset(new StreamBuf(bytes, stream)); pk = tmp->p; }
          std::vector<gpu::CopySpan> sp(ng);
          for (std::size_t c=0; c<ng; c++)
            sp[c] = {static_cast<const char*>(out[c]), pk + at[c], up16(os[c])};
          gpu_check(cudaMemcpyAsync(dsp, sp.data(), ng*sizeof(gpu::CopySpan),
                                    cudaMemcpyHostToDevice, stream));
          gpu::copy_spans(dsp, int(ng), stream);
          std::vector<char> host(bytes);
          gpu_check(cudaMemcpyAsync(host.data(), pk, bytes, cudaMemcpyDeviceToHost, stream));
          gpu_check(cudaStreamSynchronize(stream));
          for (std::size_t q=p0; q<p1; q++) {
            auto& p = P[q];
            const std::size_t b0 = at[p.c0-k0], b1 = at[p.c1-k0];
            std::vector<std::size_t> off(p.c1 - p.c0 + 1);
            for (auto c=p.c0; c<=p.c1; c++) off[c-p.c0] = at[c-k0] - b0;
            BP panel(p.rows, p.cols, std::move(off),
                     std::vector<char>(host.begin() + b0, host.begin() + b1));
            if (p.f21) p.f->cF21_ = std::move(panel);
            else p.f->cF12_ = std::move(panel);
#if defined(STRUMPACK_FRONTGPU_DEVICE_SOLVE)
            if (keep) (p.f21 ? p.f->dF21c_ : p.f->dF12c_) = pk + b0;
#endif
          }
          if (keep) stores.push_back(std::move(kept));
          p0 = p1;
        }
      }
      // F11, cut to its blocks from where the level was factored, to the
      // host; with keep kept there too, with the pivots
      const std::size_t b11 = gpu::round_up(std::max<std::size_t>(n11, 1)*sizeof(scalar_t)),
        bpiv = keep ? gpu::round_up(std::max<std::size_t>(L.piv_size, 1)*sizeof(int)) : 0;
      gpu::DeviceMemory<char> st;
      std::unique_ptr<StreamBuf> tmp11;
      char* g11 = nullptr;
      if (keep) { st = gpu::DeviceMemory<char>(b11 + bpiv); g11 = st; }
      else { tmp11.reset(new StreamBuf(b11, stream)); g11 = tmp11->p; }
      auto d11 = reinterpret_cast<scalar_t*>(g11);
      {
        std::vector<gpu::CopySpan> sp;
        for (std::size_t i=0, at=0; i<L.f.size(); i++) {
          const std::size_t ds = L.f[i]->dim_sep();
          if (!ds) continue;
          sp.push_back({reinterpret_cast<const char*>(dlev + o11[i]),
                        reinterpret_cast<char*>(d11 + at), ds*ds*sizeof(scalar_t)});
          at += ds*ds;
        }
        if (!sp.empty()) {
          StreamBuf dsp(sp.size()*sizeof(gpu::CopySpan), stream);
          gpu_check(cudaMemcpyAsync(dsp.p, sp.data(), sp.size()*sizeof(gpu::CopySpan),
                                    cudaMemcpyHostToDevice, stream));
          gpu::copy_spans(reinterpret_cast<gpu::CopySpan*>(dsp.p), int(sp.size()), stream);
        }
      }
      std::unique_ptr<scalar_t[]> f11(new scalar_t[std::max<std::size_t>(n11, 1)]);
      staged_to_host(f11.get(), d11, n11, pinned, max_pinned, gs);
#if defined(STRUMPACK_FRONTGPU_DEVICE_SOLVE)
      if (keep) {
        auto dp = reinterpret_cast<int*>(g11 + b11);
        if (L.piv_size)
          gpu_check(cudaMemcpyAsync(dp, dpiv, L.piv_size*sizeof(int),
                                    cudaMemcpyDeviceToDevice, stream));
        gpu_check(cudaStreamSynchronize(stream));
        for (std::size_t i=0, at=0; i<L.f.size(); i++) {
          auto F = L.f[i];
          F->dfac_ = d11 + at;
          F->dpiv_ = dp + (F->piv_ - L.f[0]->piv_);
          at += std::size_t(F->dim_sep()) * F->dim_sep();
        }
        stores.push_back(std::move(st));
      }
#endif
      // the host copy is F11 alone (host_F11_only's layout)
      scalar_t* p = f11.get();
      for (auto F : L.f) {
        const std::size_t ds = F->dim_sep();
        F->F11_ = DenseMW_t(ds, ds, p, ds);
        F->F12_ = DenseMW_t();
        F->F21_ = DenseMW_t();
        p += ds*ds;
      }
      L.f[0]->host_factors_ = std::move(f11);
    } catch (const std::exception&) {
      (void)cudaStreamSynchronize(stream);
      return false;
    }
    // the panels now count as their compressed bytes (BitcompPanel)
    for (auto F : L.f)
      if (F->dim_sep() && F->dim_upd())
        STRUMPACK_SUB_MEMORY(2*std::size_t(F->dim_sep())*F->dim_upd()*sizeof(scalar_t));
    if (keep) for (auto& d : stores) keep->push_back(std::move(d));
    return true;
  }
#endif

  template<typename scalar_t,typename integer_t> long long
  FrontGPU<scalar_t,integer_t>::node_factor_nonzeros() const {
    if (!cF12_.active() && !cF21_.active())
      return F_t::node_factor_nonzeros();
    // F11 and the compressed bytes, as entries
    const long long dsep = dim_sep(), s = sizeof(scalar_t);
    return dsep * dsep + (cF12_.memory() + cF21_.memory() + s - 1) / s;
  }

  template<typename scalar_t,typename integer_t> scalar_t*
  FrontGPU<scalar_t,integer_t>::get_device_F22(scalar_t* dF22) {
    CB_to_host();
    gpu::copy_host_to_device(dF22, F22_);
    return dF22;
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::release_work_memory() {
    F22_.clear();
    host_Schur_.reset(nullptr);
    dCB_.release();
  }

  // a CB left on the device, to the host for a reader that wants it there
  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::CB_to_host() const {
    if (!dCB_.size()) return;
    const std::size_t dupd = dim_upd();
    host_Schur_.reset(new scalar_t[dupd*dupd]);
    gpu::copy_device_to_host(host_Schur_.get(), dCB_.template as<scalar_t>(), dupd*dupd);
    F22_ = DenseMW_t(dupd, dupd, host_Schur_.get(), dupd);
    dCB_.release();
  }

#if defined(STRUMPACK_USE_MPI)
  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::extend_add_copy_to_buffers
  (std::vector<std::vector<scalar_t>>& sbuf,
   const FrontMPI<scalar_t,integer_t>* pa) const {
    CB_to_host();
    ExtendAdd<scalar_t,integer_t>::extend_add_seq_copy_to_buffers
      (F22_, sbuf, pa, this);
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::extadd_blr_copy_to_buffers
  (std::vector<std::vector<scalar_t>>& sbuf,
   const FrontBLRMPI<scalar_t,integer_t>* pa) const {
    CB_to_host();
    BLR::BLRExtendAdd<scalar_t,integer_t>::
      seq_copy_to_buffers(F22_, sbuf, pa, this);
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::extadd_blr_copy_to_buffers_col
  (std::vector<std::vector<scalar_t>>& sbuf,
   const FrontBLRMPI<scalar_t,integer_t>* pa,
   integer_t begin_col, integer_t end_col, const Opts_t& opts) const {
    CB_to_host();
    BLR::BLRExtendAdd<scalar_t,integer_t>::
      seq_copy_to_buffers_col(F22_, sbuf, pa, this, begin_col, end_col);
  }
#endif

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::extend_add_to_dense
  (DenseM_t& paF11, DenseM_t& paF12, DenseM_t& paF21, DenseM_t& paF22,
   const F_t* p, int task_depth) {
    CB_to_host();
    this->extend_add(paF11, paF12, paF21, paF22, F22_, p);
    release_work_memory();
  }

  // The blocks CB(I[k], J[k]) (I, J: the parent's indices) added into
  // *B[k] from a CB on the device: each block's rows and columns in the
  // update set gathered there into a packed buffer, a batch of blocks up
  // to 2^25 values at a time, and added in on the host.  Returns how many
  // blocks it added (all, or the blocks before a batch that found no
  // device memory; none without a device CB).
  template<typename scalar_t,typename integer_t> std::size_t
  device_CB_extract_blocks
  (const Front<scalar_t,integer_t>& f, const scalar_t* dCB,
   const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   const std::vector<DenseMatrix<scalar_t>*>& B) {
#if defined(STRUMPACK_USE_CUDA)
    if (!dCB) return 0;
    const std::size_t nb = I.size(), ld = f.dim_upd();
    std::vector<std::vector<std::size_t>> lI(nb), oI(nb), lJ(nb), oJ(nb);
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t k=0; k<nb; k++) {
      f.find_upd_indices(J[k], lJ[k], oJ[k]);
      if (!lJ[k].empty()) f.find_upd_indices(I[k], lI[k], oI[k]);
    }
    std::vector<scalar_t> out;
    for (std::size_t b0=0; b0<nb;) {
      std::size_t b1 = b0, nval = 0, nidx = 0;
      while (b1 < nb && (b1 == b0 || nval + lI[b1].size()*lJ[b1].size()
                         <= (std::size_t(1) << 25))) {
        nval += lI[b1].size() * lJ[b1].size();
        nidx += lI[b1].size() + lJ[b1].size();
        b1++;
      }
      // the rows and columns (positions in the CB), the items and tasks
      // (a task about 2^16 values of a block's columns), then the values
      std::vector<int> idx;
      idx.reserve(nidx);
      std::vector<gpu::CBGatherItem> items;
      std::vector<gpu::CBGatherTask> tasks;
      std::vector<std::size_t> ioff;
      for (std::size_t k=b0, off=0; k<b1; k++) {
        const int m = lI[k].size(), n = lJ[k].size();
        if (!m || !n) continue;
        ioff.push_back(idx.size());
        for (auto i : lI[k]) idx.push_back(int(i));
        for (auto j : lJ[k]) idx.push_back(int(j));
        const int it = items.size();
        items.push_back({m, nullptr, nullptr, off});
        const int w = std::max(1, (1 << 16) / m);
        for (int j=0; j<n; j+=w) tasks.push_back({it, j, std::min(n, j+w)});
        off += std::size_t(m) * n;
      }
      if (!items.empty()) {
        const std::size_t b_idx = align16(idx.size()*sizeof(int)),
          b_items = align16(items.size()*sizeof(gpu::CBGatherItem)),
          b_tasks = align16(tasks.size()*sizeof(gpu::CBGatherTask));
        DeviceBatch dev(b_idx + b_items + b_tasks + nval*sizeof(scalar_t));
        if (!dev.base) return b0;
        const int* didx = dev.at<int>(0);
        for (std::size_t q=0, k=b0; q<items.size(); k++) {
          if (lI[k].empty() || lJ[k].empty()) continue;
          items[q].ri = didx + ioff[q];
          items[q].cj = didx + ioff[q] + lI[k].size();
          q++;
        }
        dev.upload(0, idx.data(), idx.size()*sizeof(int));
        dev.upload(b_idx, items.data(), items.size()*sizeof(gpu::CBGatherItem));
        dev.upload(b_idx + b_items, tasks.data(), tasks.size()*sizeof(gpu::CBGatherTask));
        auto dout = dev.at<scalar_t>(b_idx + b_items + b_tasks);
        gpu::cb_gather(dCB, ld, dev.at<gpu::CBGatherItem>(b_idx),
                       dev.at<gpu::CBGatherTask>(b_idx + b_items),
                       int(tasks.size()), dout, cb_stream());
        out.resize(nval);
        gpu_check(cudaMemcpyAsync(out.data(), dout, nval*sizeof(scalar_t),
                                  cudaMemcpyDeviceToHost, cb_stream()));
        gpu_check(cudaStreamSynchronize(cb_stream()));
        // (the blocks' values in, a thread a block)
        std::vector<std::size_t> boff(b1-b0+1, 0);
        for (std::size_t k=b0; k<b1; k++)
          boff[k-b0+1] = boff[k-b0] + lI[k].size()*lJ[k].size();
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
        for (std::size_t k=b0; k<b1; k++) {
          const std::size_t m = lI[k].size(), n = lJ[k].size();
          const scalar_t* v = out.data() + boff[k-b0];
          auto& Bk = *B[k];
          for (std::size_t j=0; j<n; j++)
            for (std::size_t i=0; i<m; i++)
              Bk(oI[k][i], oJ[k][j]) += v[i+j*m];
        }
      }
      b0 = b1;
    }
    return nb;
#else
    return 0;
#endif
  }

  template<typename scalar_t,typename integer_t> bool
  FrontGPU<scalar_t,integer_t>::sketch_device_CB
  (bool transposed, const std::vector<CBSketchPart>& parts,
   std::vector<scalar_t>& out, std::vector<std::size_t>& off) const {
    return sketch_CB_parts(transposed, parts, &out, &off, nullptr);
  }

  template<typename scalar_t,typename integer_t> bool
  FrontGPU<scalar_t,integer_t>::sketch_device_CB_into
  (bool transposed, const std::vector<CBSketchPart>& parts,
   const std::vector<CBSketchTarget>& targets) const {
    return sketch_CB_parts(transposed, parts, nullptr, nullptr, &targets);
  }

  template<typename scalar_t,typename integer_t> bool
  FrontGPU<scalar_t,integer_t>::sketch_CB_parts
  (bool transposed, const std::vector<CBSketchPart>& parts,
   std::vector<scalar_t>* out, std::vector<std::size_t>* off,
   const std::vector<CBSketchTarget>* targets) const {
#if defined(STRUMPACK_USE_CUDA)
    if (!dCB_.size()) return false;
    const std::size_t np = parts.size();
    std::vector<std::size_t> o(np+1, 0);
    std::size_t nint = 0, nval = 0;
    for (std::size_t q=0; q<np; q++) {
      const auto& p = parts[q];
      o[q+1] = o[q] + std::size_t(p.d) * p.yidx.size();
      nint += p.yidx.size() + p.widx.size() + p.wptr.size() + p.witem.size();
      if (targets) nint += (*targets)[q].cols.size();
      nval += p.wval.size();
    }
    if (out) {
      *off = o;
      out->assign(o[np], scalar_t(0));
    }
    if (!o[np]) return true;
    // the parts' lists and W's values packed, the items and tasks (a task
    // about 2^16 multiply-adds of a part's columns); with targets each
    // part's output columns' places too, and no output of its own
    std::vector<int> ints;
    ints.reserve(nint);
    std::vector<double> vals;
    vals.reserve(nval);
    std::vector<gpu::CBSketchItem> items(np);
    std::vector<gpu::CBSketchTask> tasks;
    std::vector<std::size_t> at(np), vat(np), dat(np);
    for (std::size_t q=0; q<np; q++) {
      const auto& p = parts[q];
      at[q] = ints.size();
      ints.insert(ints.end(), p.yidx.begin(), p.yidx.end());
      ints.insert(ints.end(), p.widx.begin(), p.widx.end());
      ints.insert(ints.end(), p.wptr.begin(), p.wptr.end());
      ints.insert(ints.end(), p.witem.begin(), p.witem.end());
      if (targets) {
        dat[q] = ints.size();
        ints.insert(ints.end(), (*targets)[q].cols.begin(),
                    (*targets)[q].cols.end());
      }
      items[q] = {p.d, int(p.yidx.size()), nullptr, nullptr, nullptr, nullptr,
                  nullptr, o[q]};
      vat[q] = vals.size();
      vals.insert(vals.end(), p.wval.begin(), p.wval.end());
      const int ny = p.yidx.size(),
        w = std::max(1, (1 << 16) / std::max(1, int(p.wval.size())));
      if (p.d > 0)
        for (int y=0; y<ny; y+=w)
          tasks.push_back({int(q), y, std::min(ny, y+w)});
    }
    const std::size_t b_int = align16(ints.size()*sizeof(int)),
      b_val = align16(vals.size()*sizeof(double)),
      b_items = align16(np*sizeof(gpu::CBSketchItem)),
      b_tasks = align16(tasks.size()*sizeof(gpu::CBSketchTask)),
      b_out = targets ? 0 : o[np]*sizeof(scalar_t);
    DeviceBatch dev(b_int + b_val + b_items + b_tasks + b_out);
    if (!dev.base) return false;
    const int* dint = dev.at<int>(0);
    const double* dval = dev.at<double>(b_int);
    for (std::size_t q=0; q<np; q++) {
      const auto& p = parts[q];
      const int* a = dint + at[q];
      items[q].yidx = a;
      items[q].widx = a + p.yidx.size();
      items[q].wptr = a + p.yidx.size() + p.widx.size();
      items[q].witem = a + p.yidx.size() + p.widx.size() + p.wptr.size();
      items[q].wval = dval + vat[q];
      if (targets) {
        items[q].dst = (*targets)[q].p;
        items[q].dld = (*targets)[q].ld;
        items[q].dcols = dint + dat[q];
      }
    }
    dev.upload(0, ints.data(), ints.size()*sizeof(int));
    dev.upload(b_int, vals.data(), vals.size()*sizeof(double));
    dev.upload(b_int + b_val, items.data(), np*sizeof(gpu::CBSketchItem));
    dev.upload(b_int + b_val + b_items, tasks.data(), tasks.size()*sizeof(gpu::CBSketchTask));
    auto dout = targets ? nullptr : dev.at<scalar_t>(b_int + b_val + b_items + b_tasks);
    gpu::cb_sketch(dCB_.template as<scalar_t>(), std::size_t(dim_upd()), transposed,
                   dev.at<gpu::CBSketchItem>(b_int + b_val),
                   dev.at<gpu::CBSketchTask>(b_int + b_val + b_items),
                   int(tasks.size()), dout, cb_stream());
    if (out)
      gpu_check(cudaMemcpyAsync(out->data(), dout, o[np]*sizeof(scalar_t),
                                cudaMemcpyDeviceToHost, cb_stream()));
    gpu_check(cudaStreamSynchronize(cb_stream()));
    return true;
#else
    return false;
#endif
  }

  template<typename scalar_t,typename integer_t> bool
  FrontGPU<scalar_t,integer_t>::extract_CB_sub_matrix_blocks_into
  (const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   const std::vector<CBBlockTarget>& targets) const {
#if defined(STRUMPACK_USE_CUDA)
    if (!dCB_.size()) return false;
    const std::size_t nb = I.size(), ld = dim_upd();
    std::vector<std::vector<std::size_t>> lI(nb), oI(nb), lJ(nb), oJ(nb);
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t k=0; k<nb; k++) {
      this->find_upd_indices(J[k], lJ[k], oJ[k]);
      if (!lJ[k].empty()) this->find_upd_indices(I[k], lI[k], oI[k]);
    }
    // each block's lists (its rows and columns in the CB, then in the
    // parent's block), the items and tasks (a task about 2^16 values of a
    // block's columns); the values go straight into the targets
    std::vector<int> idx;
    std::vector<gpu::CBGatherItem> items;
    std::vector<gpu::CBGatherTask> tasks;
    std::vector<std::size_t> ioff;
    for (std::size_t k=0; k<nb; k++) {
      const int m = lI[k].size(), n = lJ[k].size();
      if (!m || !n) continue;
      ioff.push_back(idx.size());
      for (auto i : lI[k]) idx.push_back(int(i));
      for (auto j : lJ[k]) idx.push_back(int(j));
      for (auto i : oI[k]) idx.push_back(int(i));
      for (auto j : oJ[k]) idx.push_back(int(j));
      const int it = items.size();
      gpu::CBGatherItem g{m, nullptr, nullptr, 0};
      g.dst = targets[k].p;
      g.dld = targets[k].ld;
      items.push_back(g);
      const int w = std::max(1, (1 << 16) / m);
      for (int j=0; j<n; j+=w) tasks.push_back({it, j, std::min(n, j+w)});
    }
    if (items.empty()) return true;
    const std::size_t b_idx = align16(idx.size()*sizeof(int)),
      b_items = align16(items.size()*sizeof(gpu::CBGatherItem)),
      b_tasks = align16(tasks.size()*sizeof(gpu::CBGatherTask));
    DeviceBatch dev(b_idx + b_items + b_tasks);
    if (!dev.base) return false;
    const int* didx = dev.at<int>(0);
    for (std::size_t q=0, k=0; q<items.size(); k++) {
      if (lI[k].empty() || lJ[k].empty()) continue;
      const std::size_t m = lI[k].size(), n = lJ[k].size();
      items[q].ri = didx + ioff[q];
      items[q].cj = items[q].ri + m;
      items[q].drows = items[q].cj + n;
      items[q].dcols = items[q].drows + m;
      q++;
    }
    dev.upload(0, idx.data(), idx.size()*sizeof(int));
    dev.upload(b_idx, items.data(), items.size()*sizeof(gpu::CBGatherItem));
    dev.upload(b_idx + b_items, tasks.data(), tasks.size()*sizeof(gpu::CBGatherTask));
    gpu::cb_gather(dCB_.template as<scalar_t>(), ld, dev.at<gpu::CBGatherItem>(b_idx),
                   dev.at<gpu::CBGatherTask>(b_idx + b_items), int(tasks.size()),
                   static_cast<scalar_t*>(nullptr), cb_stream());
    gpu_check(cudaStreamSynchronize(cb_stream()));
    return true;
#else
    return false;
#endif
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::extract_CB_sub_matrix
  (const std::vector<std::size_t>& I, const std::vector<std::size_t>& J,
   DenseM_t& B, int task_depth) const {
    CB_to_host();
    FrontDense<scalar_t,integer_t>::dense_CB_extract(*this, F22_, I, J, B);
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::extract_CB_sub_matrix_blocks
  (const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   std::vector<DenseM_t>& Bseq, int task_depth) const {
    // (as Front's: block i into Bseq[i], new blocks appended)
    std::vector<DenseM_t*> B(I.size());
    for (std::size_t i=0; i<I.size(); i++)
      Bseq.emplace_back(I[i].size(), J[i].size());
    for (std::size_t i=0; i<I.size(); i++) B[i] = &Bseq[i];
#pragma omp parallel for schedule(dynamic, 1) if(!omp_in_parallel())
    for (std::size_t i=0; i<I.size(); i++) B[i]->zero();
    const auto done = device_CB_extract_blocks(*this, dCB_.template as<scalar_t>(), I, J, B);
    if (done == I.size()) return;
    // (the rest from the host)
    CB_to_host();
    if (!done) {
      FrontDense<scalar_t,integer_t>::dense_CB_extract_blocks
        (*this, F22_, I, J, B);
      return;
    }
    std::vector<std::vector<std::size_t>> Ir(I.begin()+done, I.end()),
      Jr(J.begin()+done, J.end());
    std::vector<DenseM_t*> Br(B.begin()+done, B.end());
    FrontDense<scalar_t,integer_t>::dense_CB_extract_blocks
      (*this, F22_, Ir, Jr, Br);
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::extract_CB_sub_matrix_blocks
  (const std::vector<std::vector<std::size_t>>& I,
   const std::vector<std::vector<std::size_t>>& J,
   std::vector<DenseMW_t>& Bseq, int task_depth) const {
    std::vector<DenseM_t*> B(I.size());
    for (std::size_t i=0; i<I.size(); i++) B[i] = &Bseq[i];
    const auto done = device_CB_extract_blocks(*this, dCB_.template as<scalar_t>(), I, J, B);
    if (done == I.size()) return;
    // (the rest from the host)
    CB_to_host();
    if (!done) {
      FrontDense<scalar_t,integer_t>::dense_CB_extract_blocks
        (*this, F22_, I, J, B);
      return;
    }
    std::vector<std::vector<std::size_t>> Ir(I.begin()+done, I.end()),
      Jr(J.begin()+done, J.end());
    std::vector<DenseM_t*> Br(B.begin()+done, B.end());
    FrontDense<scalar_t,integer_t>::dense_CB_extract_blocks
      (*this, F22_, Ir, Jr, Br);
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::sample_CB
  (const Opts_t& opts, const DenseM_t& R, DenseM_t& Sr,
   DenseM_t& Sc, F_t* pa, int task_depth) {
    CB_to_host();
    FrontDense<scalar_t,integer_t>::dense_CB_sample
      (*this, F22_, R, Sr, Sc, pa, task_depth);
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::sample_CB
  (Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa, int task_depth) const {
    CB_to_host();
    FrontDense<scalar_t,integer_t>::dense_CB_sample
      (*this, F22_, op, R, S, pa, task_depth);
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::sample_CB_to_F11
  (Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa, int task_depth) const {
    CB_to_host();
    FrontDense<scalar_t,integer_t>::dense_CB_sample_to_F11
      (*this, F22_, op, R, S, pa, task_depth);
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::sample_CB_to_F12
  (Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa, int task_depth) const {
    CB_to_host();
    FrontDense<scalar_t,integer_t>::dense_CB_sample_to_F12
      (*this, F22_, op, R, S, pa, task_depth);
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::sample_CB_to_F21
  (Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa, int task_depth) const {
    CB_to_host();
    FrontDense<scalar_t,integer_t>::dense_CB_sample_to_F21
      (*this, F22_, op, R, S, pa, task_depth);
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::sample_CB_to_F22
  (Trans op, const DenseM_t& R, DenseM_t& S, F_t* pa, int task_depth) const {
    CB_to_host();
    FrontDense<scalar_t,integer_t>::dense_CB_sample_to_F22
      (*this, F22_, op, R, S, pa, task_depth);
  }

  template<typename scalar_t,typename integer_t>
  std::size_t peak_device_memory
  (const std::vector<LevelInfo<scalar_t,integer_t>>& ldata) {
    std::size_t peak_dmem = 0;
    for (std::size_t l=0; l<ldata.size(); l++) {
      auto& L = ldata[l];
      // memory needed on this level: factors,
      // schur updates, pivot vectors, cuSOLVER work space,
      // assembly data (indices, sparse elements)
      std::size_t level_mem = L.factor_bytes + L.work_bytes + L.ea_bytes;
      // the contribution blocks of the previous level are still
      // needed for the extend-add
      if (l+1 < ldata.size())
        level_mem += ldata[l+1].work_bytes;
      peak_dmem = std::max(peak_dmem, level_mem);
    }
    return peak_dmem;
  }

  template<typename scalar_t, typename integer_t> void
  FrontGPU<scalar_t,integer_t>::front_assembly
  (const SpMat_t& A, LInfo_t& L, char* hea_mem, char* dea_mem) {
    using Trip_t = Triplet<scalar_t>;
    auto N = L.f.size();
    auto hasmbl = gpu::aligned_ptr<gpu::AssembleData<scalar_t>>(hea_mem);
    auto Iptr   = gpu::aligned_ptr<std::size_t>(hasmbl + N);
    auto e11    = gpu::aligned_ptr<Trip_t>(Iptr + L.Isize.back());
    auto e12    = e11 + L.elems11.back();
    auto e21    = e12 + L.elems12.back();
    auto dasmbl = gpu::aligned_ptr<gpu::AssembleData<scalar_t>>(dea_mem);
    auto dIptr  = gpu::aligned_ptr<std::size_t>(dasmbl + N);
    auto de11   = gpu::aligned_ptr<Trip_t>(dIptr + L.Isize.back());
    auto de12   = de11 + L.elems11.back();
    auto de21   = de12 + L.elems12.back();

#pragma omp parallel for
    for (std::size_t n=0; n<N; n++) {
      auto& f = *(L.f[n]);
      A.set_front_elements
        (f.sep_begin_, f.sep_end_, f.upd_,
         e11+L.elems11[n], e12+L.elems12[n], e21+L.elems21[n]);
      hasmbl[n] = gpu::AssembleData<scalar_t>
        (f.dim_sep(), f.dim_upd(), f.F11_.data(), f.F12_.data(),
         f.F21_.data(), f.F22_.data(),
         L.elems11[n+1]-L.elems11[n], L.elems12[n+1]-L.elems12[n],
         L.elems21[n+1]-L.elems21[n],
         de11+L.elems11[n], de12+L.elems12[n], de21+L.elems21[n]);
      auto fIptr = Iptr + L.Isize[n];
      auto fdIptr = dIptr + L.Isize[n];
      if (f.lchild_) {
        auto c = dynamic_cast<FG_t*>(f.lchild_.get());
        hasmbl[n].set_ext_add_left(c->dim_upd(), c->F22_.data(), fdIptr);
        c->upd_to_parent(&f, fIptr);
        fIptr += c->dim_upd();
        fdIptr += c->dim_upd();
      }
      if (f.rchild_) {
        auto c = dynamic_cast<FG_t*>(f.rchild_.get());
        hasmbl[n].set_ext_add_right(c->dim_upd(), c->F22_.data(), fdIptr);
        c->upd_to_parent(&f, fIptr);
      }
    }
    gpu::copy_host_to_device<char>(dea_mem, hea_mem, L.ea_bytes);
    gpu::assemble(N, hasmbl, dasmbl);
  }

  template<typename scalar_t, typename integer_t> void
  FrontGPU<scalar_t,integer_t>::factor_small_fronts
  (LInfo_t& L, gpu::FrontData<scalar_t>* fdata, int* dinfo,
   const SPOptions<scalar_t>& opts) {
    if (!L.small_fronts) return;
    for (std::size_t n=0, n8=0, n16=L.N8, n24=n16+L.N16, n32=n24+L.N24;
         n<L.small_fronts; n++) {
      auto& f = *(L.f[n]);
      const auto dsep = f.dim_sep();
      gpu::FrontData<scalar_t>
        t(dsep, f.dim_upd(), f.F11_.data(), f.F12_.data(),
          f.F21_.data(), f.F22_.data(), f.piv_);
      if (dsep <= 8)       fdata[n8++] = t;
      else if (dsep <= 16) fdata[n16++] = t;
      else if (dsep <= 24) fdata[n24++] = t;
      else                 fdata[n32++] = t;
    }
    gpu::copy_host_to_device(L.f8, fdata, L.small_fronts);
    auto replace = opts.replace_tiny_pivots();
    auto thresh = opts.pivot_threshold();
    gpu::factor_block_batch<scalar_t,8>(L.N8, L.f8, replace, thresh, dinfo);
    gpu::factor_block_batch<scalar_t,16>(L.N16, L.f16, replace, thresh, dinfo+L.N8);
    gpu::factor_block_batch<scalar_t,24>(L.N24, L.f24, replace, thresh, dinfo+L.N8+L.N16);
    gpu::factor_block_batch<scalar_t,32>(L.N32, L.f32, replace, thresh, dinfo+L.N8+L.N16+L.N24);
  }

  // This front's LU and Schur update, once F11_, F12_, F21_ and F22_
  // (on the host) hold it assembled: on the device when all of its
  // buffers fit there, else on the host.  The device may be mostly
  // taken: in a HODLR or H2 solve ButterflyPACK reserves most of the
  // free memory on its first use and keeps it.  Either way F11 = LU,
  // F12 = F11^{-1} F12 and F22 -= F21 F12, which is what the solve reads.
  template<typename scalar_t,typename integer_t> ReturnCode
  FrontGPU<scalar_t,integer_t>::factor_node
  (const SPOptions<scalar_t>& opts, int task_depth) {
    const std::size_t dupd = dim_upd(), dsep = dim_sep();
    ReturnCode err_code = ReturnCode::SUCCESS;
    gpu::activate();
    gpu::Handle h;
    const std::size_t lwork = gpu::getrf_buffersize<scalar_t>(h, dsep);
    // every buffer before any factor changes: running out halfway would
    // leave nothing to take the host factorization up from
    const std::size_t delems = dsep*dsep + lwork + 2*dsep*dupd + dupd*dupd;
    gpu::DeviceMemory<scalar_t> dm;
    gpu::DeviceMemory<int> dpiv;
    if (delems*sizeof(scalar_t) < 0.9 * gpu::available_memory()) {
      try {
        dm = gpu::DeviceMemory<scalar_t>(delems);
        dpiv = gpu::DeviceMemory<int>(dsep+1); // and ierr
      } catch (const std::bad_alloc&) {
        dm.release();
        dpiv.release();
      }
    }
    if (!dpiv.size()) {
      if (F11_.LU(pivot_mem_, task_depth)) err_code = ReturnCode::ZERO_PIVOT;
      piv_ = pivot_mem_.data();
      if (opts.replace_tiny_pivots()) {
        auto thresh = opts.pivot_threshold();
        long long nrep = 0;
        for (std::size_t i=0; i<dsep; i++) {
          auto a = std::abs(F11_(i,i));
          if (a < thresh) {
            F11_(i,i) = pivot_at_threshold(F11_(i,i), a, thresh);
            nrep++;
          }
        }
        add_replaced_pivots(nrep);
      }
      if (dupd) {
        F11_.solve_LU_in_place(F12_, piv_, task_depth);
        gemm(Trans::N, Trans::N, scalar_t(-1.), F21_, F12_,
             scalar_t(1.), F22_, task_depth);
      }
      return err_code;
    }
    DenseMW_t dF11(dsep, dsep, dm, dsep);
    scalar_t* dwork = dm + dsep*dsep;
    DenseMW_t dF12(dsep, dupd, dwork + lwork, dsep);
    DenseMW_t dF21(dupd, dsep, dF12.data() + dsep*dupd, dupd);
    DenseMW_t dF22(dupd, dupd, dF21.data() + dupd*dsep, dupd);
    gpu::copy_host_to_device(dF11, F11_);
    gpu::getrf(h, dF11, dwork, lwork, dpiv, dpiv+dsep);
    if (opts.replace_tiny_pivots())
      gpu::replace_pivots
        (F11_.rows(), dF11.data(), opts.pivot_threshold());
    int info;
    gpu::copy_device_to_host(&info, dpiv+dsep, 1);
    if (info) err_code = ReturnCode::ZERO_PIVOT;
    pivot_mem_.resize(dsep);
    piv_ = pivot_mem_.data();
    gpu::copy_device_to_host(piv_, dpiv.as<int>(), dsep);
    gpu::copy_device_to_host(F11_, dF11);
    if (dupd) {
      gpu::copy_host_to_device(dF12, F12_);
      gpu::getrs(h, Trans::N, dF11, dpiv, dF12, dpiv+dsep);
      gpu::copy_device_to_host(F12_, dF12);
      gpu::copy_host_to_device(dF21, F21_);
      gpu::copy_host_to_device(dF22, host_Schur_.get());
      gpu::gemm(h, Trans::N, Trans::N, scalar_t(-1.),
                dF21, dF12, scalar_t(1.), dF22);
      gpu::copy_device_to_host(host_Schur_.get(), dF22);
    }
    return err_code;
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontGPU<scalar_t,integer_t>::split_smaller
  (const SpMat_t& A, const SPOptions<scalar_t>& opts,
   int etree_level, int task_depth) {
    const std::size_t dupd = dim_upd(), dsep = dim_sep();
    ReturnCode err_code = ReturnCode::SUCCESS;
    if (lchild_) {
      auto el = lchild_->multifrontal_factorization
        (A, opts, etree_level+1, task_depth);
      if (el != ReturnCode::SUCCESS) err_code = el;
    }
    if (rchild_) {
      auto er = rchild_->multifrontal_factorization
        (A, opts, etree_level+1, task_depth);
      if (er != ReturnCode::SUCCESS) err_code = er;
    }
    STRUMPACK_ADD_MEMORY(dsep*(dsep+2*dupd)*sizeof(scalar_t));
    STRUMPACK_ADD_MEMORY(dupd*dupd*sizeof(scalar_t));
    host_factors_.reset(new scalar_t[dsep*(dsep+2*dupd)]);
    host_Schur_.reset(new scalar_t[dupd*dupd]);
    {
      auto fmem = host_factors_.get();
      F11_ = DenseMW_t(dsep, dsep, fmem, dsep); fmem += dsep*dsep;
      F12_ = DenseMW_t(dsep, dupd, fmem, dsep); fmem += dsep*dupd;
      F21_ = DenseMW_t(dupd, dsep, fmem, dupd);
    }
    F22_ = DenseMW_t(dupd, dupd, host_Schur_.get(), dupd);
    F11_.zero(); F12_.zero();
    F21_.zero(); F22_.zero();
    A.extract_front
      (F11_, F12_, F21_, this->sep_begin_, this->sep_end_,
       this->upd_, task_depth);
    if (lchild_) {
#pragma omp parallel
#pragma omp single
      lchild_->extend_add_to_dense(F11_, F12_, F21_, F22_, this, 0);
    }
    if (rchild_) {
#pragma omp parallel
#pragma omp single
      rchild_->extend_add_to_dense(F11_, F12_, F21_, F22_, this, 0);
    }
    // TaskTimer tl("");
    // tl.start();
    if (dsep) {
      auto ef = factor_node(opts, task_depth);
      if (ef != ReturnCode::SUCCESS) err_code = ef;
    }
    // count flops
    auto level_flops = LU_flops(F11_) +
      gemm_flops(Trans::N, Trans::N, scalar_t(-1.), F21_, F12_, scalar_t(1.)) +
      trsm_flops(Side::L, scalar_t(1.), F11_, F12_) +
      trsm_flops(Side::R, scalar_t(1.), F11_, F21_);
    (void)level_flops;
    STRUMPACK_FULL_RANK_FLOPS(level_flops);
    // --h2_compress_factors: as compress_level, for this front's own copy
    if (const double ctol = FrontDense<scalar_t,integer_t>::bitcomp_tol
        (opts, etree_level); ctol > 0 && dsep && dupd) {
      compress_panels(ctol);
      std::unique_ptr<scalar_t[]> f11(new scalar_t[dsep*dsep]);
      std::copy(F11_.data(), F11_.data() + dsep*dsep, f11.get());
      F11_ = DenseMW_t(dsep, dsep, f11.get(), dsep);
      F12_ = DenseMW_t();
      F21_ = DenseMW_t();
      host_factors_ = std::move(f11);
    }
    // if (opts.verbose()) {
    //   auto level_time = tl.elapsed();
    //   std::cout << "#   GPU Factorization complete, took: "
    //             << level_time << " seconds, "
    //             << level_flops / 1.e9 << " GFLOPS, "
    //             << (float(level_flops) / level_time) / 1.e9
    //             << " GFLOP/s" << std::endl;
    // }
    return err_code;
  }

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontGPU<scalar_t,integer_t>::multifrontal_factorization
  (const SpMat_t& A, const SPOptions<scalar_t>& opts,
   int etree_level, int task_depth) {
    ReturnCode err_code = ReturnCode::SUCCESS;
    // this thread, and below each task's, may be newer than gpu::init()
    gpu::activate();
#if defined(STRUMPACK_FRONTGPU_DEVICE_SOLVE)
    // (a previous factorization's)
    dsolve_.reset();
    dev_factors_.release();
    dev_levels_.clear();
    dF12c_ = dF21c_ = nullptr;
#endif
    const int max_streams = opts.gpu_streams();
    std::vector<gpu::Handle> handles(max_streams);
    const int lvls = this->levels();
    std::vector<LInfo_t> ldata(lvls);
    {
      std::vector<std::vector<F_t*>> fp(lvls);
      try {
        this->get_level_fronts_gpu(fp);
      } catch (...) {
        return split_smaller(A, opts, etree_level, task_depth);
      }
      for (int l=lvls-1; l>=0; l--)
        ldata[l] = LInfo_t(fp[l], handles[0], max_streams, &A);
    }

    auto peak_dmem = peak_device_memory(ldata);
    if (peak_dmem >= 0.9 * gpu::available_memory()) {
      if (opts.verbose())
        std::cout << "# Factorization does not fit in GPU memory, "
          "splitting in smaller traversals." << std::endl;
      return split_smaller(A, opts, etree_level, task_depth);
    }

    bool keep_compressed = false;
    (void)keep_compressed;
#if defined(STRUMPACK_FRONTGPU_DEVICE_SOLVE)
    // The subtree's factors and pivots kept on the device for the solve,
    // when they fit beside the factorization's own memory and leave a
    // tenth of the device free: each level is factored in its place there
    // instead of in the reused work memory, and copied to the host as
    // before.  Otherwise the subtree solves on the host.  (The reserve is
    // for what comes after: with ButterflyPACK's pool holding 85% of the
    // memory it found, factors kept down to its last few GB starved the
    // later subtrees' factorizations, and the first solve, which sets up
    // NCCL, hung; Poisson 150^3, 4 ranks, 40 GB A100s.)
    std::vector<std::size_t> keep_fac(lvls), keep_piv(lvls);
    std::size_t keep_bytes = 0;
    for (int l=lvls-1; l>=0; l--) {
      keep_fac[l] = keep_bytes;
      keep_bytes += ldata[l].factor_bytes;
    }
    for (int l=lvls-1; l>=0; l--) {
      keep_piv[l] = keep_bytes;
      keep_bytes += gpu::round_up(ldata[l].piv_size*sizeof(int));
    }
    std::size_t free_dmem = 0, total_dmem = 0;
    gpu_check(cudaMemGetInfo(&free_dmem, &total_dmem));
    // --h2_compress_factors: the copy kept compressed instead, level by
    // level as compress_level_device makes it, when an estimate fits (the
    // panels at kKeepRatio, F11 and the pivots as they are, the
    // compression's staging); never the raw one
    std::size_t keep_est = 0;
#if defined(STRUMPACK_USE_BITCOMP)
    const bool compress = FrontDense<scalar_t,integer_t>::bitcomp_tol
      (opts, etree_level) > 0;
    if (compress) {
      for (auto& L : ldata) {
        for (auto F : L.f) {
          const std::size_t ds = F->dim_sep(), du = F->dim_upd();
          keep_est += (ds*ds + 2*ds*du / kKeepRatio) * sizeof(scalar_t);
        }
        keep_est += gpu::round_up(L.piv_size*sizeof(int));
      }
      keep_compressed =
        peak_dmem + kCompressStaging + keep_est + total_dmem / 10 < free_dmem;
    }
#else
    const bool compress = false;
#endif
    if (!compress && peak_dmem + keep_bytes + total_dmem / 10 < free_dmem) {
      try {
        dev_factors_ = gpu::DeviceMemory<char>(keep_bytes);
      } catch (const std::bad_alloc&) {}
    }
    if (opts.verbose()) {
      std::size_t nf = 0;
      for (auto& L : ldata) nf += L.f.size();
      std::cout << "# GPU subtree of " << nf << " fronts: factors "
                << keep_bytes / 1.e6 << " MB "
                << (dev_factors_.size() ? "kept on the device" :
                    keep_compressed ? "kept compressed on the device" :
                    "on the host only");
      if (keep_compressed) std::cout << " (estimate " << keep_est / 1.e6 << " MB)";
      std::cout << " (" << free_dmem / 1.e6 << " MB free)" << std::endl;
    }
#endif

    std::vector<gpu::Stream> streams(max_streams);
    gpu::Stream copy_stream;
    for (int i=0; i<max_streams; i++)
      handles[i].set_stream(streams[i]);
    std::size_t max_small_fronts = 0, max_pinned = 0;
    for (int l=lvls-1; l>=0; l--) {
      auto& L = ldata[l];
      max_small_fronts = std::max(max_small_fronts, L.N8+L.N16+L.N24+L.N32);
      for (auto& f : L.f) {
        const std::size_t dsep = f->dim_sep();
        const std::size_t dupd = f->dim_upd();
        std::size_t fs = dsep*(dsep + 2*dupd);
        max_pinned = std::max(max_pinned, fs);
      }
      max_pinned = std::max(max_pinned, L.factors_small);
    }
    std::size_t peak_hea_mem = 0;
    for (int l=lvls-1; l>=0; l--)
      peak_hea_mem = std::max(peak_hea_mem, ldata[l].ea_bytes);
    // the factors' staging (two halves), the small fronts' data and the
    // assembly lists, in the lent pinned memory when it is free
    auto up = [](std::size_t b) { return (b + 255) / 256 * 256; };
    const std::size_t b_pinned = up(2*max_pinned*sizeof(scalar_t)),
      b_fdata = up(max_small_fronts*sizeof(gpu::FrontData<scalar_t>));
    PinnedLease lease(b_pinned + b_fdata + peak_hea_mem);
    gpu::HostMemory<scalar_t> own_pinned;
    gpu::HostMemory<gpu::FrontData<scalar_t>> own_fdata;
    gpu::HostMemory<char> own_hea_mem;
    scalar_t* pinned;
    gpu::FrontData<scalar_t>* fdata;
    char* hea_mem;
    if (lease.data()) {
      pinned = reinterpret_cast<scalar_t*>(lease.data());
      fdata = reinterpret_cast<gpu::FrontData<scalar_t>*>
        (lease.data() + b_pinned);
      hea_mem = lease.data() + b_pinned + b_fdata;
    } else {
      own_pinned = gpu::HostMemory<scalar_t>(2*max_pinned);
      own_fdata = gpu::HostMemory<gpu::FrontData<scalar_t>>(max_small_fronts);
      own_hea_mem = gpu::HostMemory<char>(peak_hea_mem);
      pinned = own_pinned.data();
      fdata = own_fdata.data();
      hea_mem = own_hea_mem.data();
    }
    gpu::DeviceMemory<char> all_dmem;
    try {
      all_dmem = gpu::DeviceMemory<char>(peak_dmem);
    } catch (const std::bad_alloc&) {
      // nothing is factored yet: front by front, each where it fits
#if defined(STRUMPACK_FRONTGPU_DEVICE_SOLVE)
      dev_factors_.release();
#endif
      return split_smaller(A, opts, etree_level, task_depth);
    }
    char* old_work = nullptr;
    for (int l=lvls-1; l>=0; l--) {
      // TaskTimer tl("");
      // tl.start();
      auto& L = ldata[l];
      // if (opts.verbose()) L.print_info(l, lvls);
      long long level_flops = 0, small_flops = 0;
      try {
        char *work_mem = nullptr, *dea_mem = nullptr;
        scalar_t* dev_factors = nullptr;
        if (l % 2) {
          work_mem = all_dmem;
          dea_mem = work_mem + L.work_bytes;
          dev_factors = gpu::aligned_ptr<scalar_t>(dea_mem + L.ea_bytes);
        } else {
          work_mem = all_dmem + peak_dmem - L.work_bytes;
          dea_mem = work_mem - L.ea_bytes;
          dev_factors = gpu::aligned_ptr<scalar_t>(dea_mem - L.factor_bytes);
        }
#if defined(STRUMPACK_FRONTGPU_DEVICE_SOLVE)
        if (dev_factors_.size())
          dev_factors = reinterpret_cast<scalar_t*>
            (static_cast<char*>(dev_factors_) + keep_fac[l]);
#endif
        gpu::memset<scalar_t>(work_mem, 0, L.Schur_size);
        gpu::memset<scalar_t>(dev_factors, 0, L.factor_size);
        L.set_factor_pointers(dev_factors);
#if defined(STRUMPACK_FRONTGPU_DEVICE_SOLVE)
        for (auto F : L.f) F->dF12c_ = F->dF21c_ = nullptr;
#endif
        L.set_work_pointers(work_mem, max_streams);
        old_work = work_mem;

        // default stream
        front_assembly(A, L, hea_mem, dea_mem);
        gpu::Event e_assemble;
        e_assemble.record();

        // default stream
        factor_small_fronts(L, fdata, L.dev_getrf_err, opts);
        gpu::Event e_small;
        e_small.record();

        for (auto& s : streams)
          e_assemble.wait(s);

        // larger fronts in multiple streams.  Copy back in nchunks
        // chunks, but a single chunk cannot be larger than the pinned
        // buffer
        const int nchunks = 16;
        std::size_t Bf = (L.f.size()-L.small_fronts + nchunks - 1) / nchunks;
        std::vector<std::size_t> chunks, factors_chunk;
        for (std::size_t n=L.small_fronts, fc=0, c=0; n<L.f.size(); n++) {
          auto& f = *(L.f[n]);
          const std::size_t dsep = f.dim_sep();
          const std::size_t dupd = f.dim_upd();
          std::size_t size_front = dsep * (dsep + 2*dupd);
          if (c == Bf || fc + size_front > max_pinned) {
            chunks.push_back(c);
            factors_chunk.push_back(fc);
            c = fc = 0;
          }
          c++;
          fc += size_front;
          if (n == L.f.size()-1) { // final chunk
            chunks.push_back(c);
            factors_chunk.push_back(fc);
          }
        }

        // --h2_compress_factors: F12 and F21 compressed on the device,
        // where only F11 and the compressed bytes leave it
        // (compress_level_device); the level comes to the host whole only
        // when that cannot run
        const double ctol = FrontDense<scalar_t,integer_t>::bitcomp_tol
          (opts, etree_level + l);
        bool on_device = false;
#if defined(STRUMPACK_USE_CUDA) && defined(STRUMPACK_USE_BITCOMP)
        on_device = ctol > 0;
#endif
        e_small.wait(copy_stream);
        STRUMPACK_ADD_MEMORY(L.factor_bytes);
        scalar_t* host_factors = nullptr;
        if (!on_device) {
          gpu::copy_device_to_host_async<scalar_t>
            (pinned, dev_factors, L.factors_small, copy_stream);
          L.f[0]->host_factors_.reset(new scalar_t[L.factor_size]);
          host_factors = L.f[0]->host_factors_.get();
          copy_stream.synchronize();
#pragma omp parallel for
          for (std::size_t i=0; i<L.factors_small; i++)
            host_factors[i] = pinned[i];
          host_factors += L.factors_small;
        }

        if (!chunks.empty()) {
          scalar_t* pin[2] = {pinned, pinned + max_pinned};
          std::vector<gpu::Event> events(chunks.size());

          for (std::size_t c=0, n=L.small_fronts; c<chunks.size(); c++) {
            int s = c % streams.size(), n0 = n;
#pragma omp parallel
#pragma omp single
            {
              if (c && !on_device) {
#pragma omp task
                {
                  gpu::activate();
                  copy_stream.synchronize();
                  auto fc = factors_chunk[c-1];
#if defined(STRUMPACK_USE_OPENMP_TASKLOOP)
#pragma omp taskloop //num_tasks(omp_get_num_threads()-1)
#endif
                  for (std::size_t i=0; i<fc; i++)
                    host_factors[i] = pin[(c-1) % 2][i];
                  host_factors += fc;
                }
              }
#pragma omp task
              {
                gpu::activate();
                for (std::size_t ci=0; ci<chunks[c]; ci++, n++) {
                  auto& f = *(L.f[n]);
                  gpu::getrf
                    (handles[s], f.F11_, L.dev_getrf_work + s * L.getrf_work_size,
                     L.getrf_work_size, f.piv_, L.dev_getrf_err + n);
                  if (opts.replace_tiny_pivots())
                    gpu::replace_pivots
                      (f.dim_sep(), f.F11_.data(),
                       opts.pivot_threshold(), &streams[s]);
                  if (f.dim_upd()) {
                    gpu::getrs
                      (handles[s], Trans::N, f.F11_, f.piv_,
                       f.F12_, L.dev_getrf_err + n,
                       L.dev_getrf_work + s * L.getrf_work_size,
                       L.getrf_work_size);
                    gpu::gemm
                      (handles[s], Trans::N, Trans::N,
                       scalar_t(-1.), f.F21_, f.F12_, scalar_t(1.), f.F22_);
                  }
                }
                events[c].record(streams[s]);
                events[c].wait(copy_stream);
                if (!on_device) {
                  auto& f = *(L.f[n0]);
                  gpu::copy_device_to_host_async<scalar_t>
                    (pin[c % 2], f.F11_.data(), factors_chunk[c], copy_stream);
                }
              }
            }
          }
          copy_stream.synchronize();
          if (!on_device) {
            auto fc = factors_chunk.back();
#pragma omp parallel for
            for (std::size_t i=0; i<fc; i++)
              host_factors[i] = pin[(chunks.size()-1) % 2][i];
          }
        }

        L.f[0]->pivot_mem_.resize(L.piv_size);
        copy_stream.synchronize();
        gpu::copy_device_to_host
          (L.f[0]->pivot_mem_.data(), L.f[0]->piv_, L.piv_size);
#if defined(STRUMPACK_FRONTGPU_DEVICE_SOLVE)
        if (dev_factors_.size()) {
          // the factors stay where this level was factored; the pivots
          // leave the work memory, which the next levels reuse
          auto dpiv = reinterpret_cast<int*>
            (static_cast<char*>(dev_factors_) + keep_piv[l]);
          gpu::copy_device_to_device(dpiv, L.f[0]->piv_, L.piv_size);
          for (auto F : L.f) {
            F->dfac_ = F->F11_.data();
            F->dpiv_ = dpiv + (F->piv_ - L.f[0]->piv_);
          }
        }
#endif
        const int* dpiv_level = L.f[0]->piv_;  // (the device's, still)
        (void)dpiv_level;
        L.set_pivot_pointers(L.f[0]->pivot_mem_.data());
        // (by the blocks' sizes, before the panels go)
        L.flops(level_flops, small_flops);
        bool done = !on_device;
#if defined(STRUMPACK_USE_CUDA) && defined(STRUMPACK_USE_BITCOMP)
        if (on_device) {
          // F12 and F21 compressed, F11 to the host (cut to its blocks),
          // with the device solve's copy compressed too when it is kept
          std::vector<gpu::DeviceMemory<char>>* keep = nullptr;
#if defined(STRUMPACK_FRONTGPU_DEVICE_SOLVE)
          if (keep_compressed) keep = &dev_levels_;
#endif
          done = compress_level_device
            (L, ctol, dev_factors, dpiv_level, keep, copy_stream,
             pinned, max_pinned);
#if defined(STRUMPACK_FRONTGPU_DEVICE_SOLVE)
          if (!done && keep) {
            // no room for the kept copy after all: the subtree solves on
            // the host
            keep_compressed = false;
            dev_levels_.clear();
            for (auto& Lk : ldata)
              for (auto F : Lk.f) {
                F->dF12c_ = F->dF21c_ = nullptr;
                F->dfac_ = nullptr;
                F->dpiv_ = nullptr;
              }
            done = compress_level_device
              (L, ctol, dev_factors, dpiv_level, nullptr, copy_stream,
               pinned, max_pinned);
          }
#endif
        }
#endif
        if (!done) {
          // the whole level to the host after all, compressed there
          L.f[0]->host_factors_.reset(new scalar_t[L.factor_size]);
          staged_to_host(L.f[0]->host_factors_.get(), dev_factors,
                         L.factor_size, pinned, max_pinned, copy_stream);
        }
        if (!on_device || !done)
          L.set_factor_pointers(L.f[0]->host_factors_.get());
        if (ctol > 0 && !(on_device && done)) compress_level(L, ctol);

        std::vector<int> getrf_infos(L.f.size());
        gpu::copy_device_to_host
          (getrf_infos.data(), L.dev_getrf_err, L.f.size());
        for (auto ierr : getrf_infos)
          if (ierr) {
            err_code = ReturnCode::ZERO_PIVOT;
            break;
          }
      } catch (const std::bad_alloc& e) {
        std::cerr << "Out of memory" << std::endl;
        abort();
      }
      STRUMPACK_FULL_RANK_FLOPS(level_flops);
      STRUMPACK_FLOPS(small_flops);
      // if (opts.verbose()) {
      //   auto level_time = tl.elapsed();
      //   std::cout << "#   GPU Factorization complete, took: "
      //             << level_time << " seconds, "
      //             << level_flops / 1.e9 << " GFLOPS, "
      //             << (float(level_flops) / level_time) / 1.e9
      //             << " GFLOP/s" << std::endl;
      // }
    }
#if defined(STRUMPACK_FRONTGPU_DEVICE_SOLVE)
    // the solve's batches now, for one right-hand side, rather than in the
    // first solve (which makes them for other counts, or when the rows
    // are not contiguous and the batches need all of b's)
    if (device_kept()) {
      try { dsolve_.reset(new DeviceSolve(*this, 0, 1)); }
      catch (const std::exception&) { dsolve_.reset(); }
    }
#endif
    const std::size_t dupd = dim_upd();
    if (dupd) for (auto& s : streams) s.synchronize();
#if defined(STRUMPACK_USE_CUDA)
    // an H2 parent on the GPU reads the CB on the device: a copy there,
    // when it takes at most a quarter of the free memory
    if (dupd && keep_CB_on_device_ &&
        dupd*dupd*sizeof(scalar_t) < gpu::available_memory() / 4) {
      try {
        dCB_ = gpu::DeviceMemory<scalar_t>(dupd*dupd);
        gpu::copy_device_to_device
          (dCB_.template as<scalar_t>(), reinterpret_cast<scalar_t*>(old_work), dupd*dupd);
        F22_.clear();
        return err_code;
      } catch (const std::bad_alloc&) {
        dCB_.release();
      }
    }
#endif
    if (dupd) {
      // get the contribution block from the device through the pinned
      // halves, the threads copying a piece out while the next comes over
      // (a synchronous copy into the new block faulted its pages in on one
      // thread: 1.8 of those 9.4 s)
      host_Schur_.reset(new scalar_t[dupd*dupd]);
      staged_to_host(host_Schur_.get(), reinterpret_cast<const scalar_t*>(old_work),
                     dupd*dupd, pinned, max_pinned, copy_stream);
      F22_ = DenseMW_t(dupd, dupd, host_Schur_.get(), dupd);
    }
    return err_code;
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::fwd_solve_phase2
  (DenseM_t& b, DenseM_t& bupd, int etree_level, int task_depth) const {
    if (dim_sep()) {
      DenseMW_t bloc(dim_sep(), b.cols(), b, this->sep_begin_, 0);
      F11_.solve_LU_in_place(bloc, piv_, task_depth);
      if (dim_upd()) {
        if (cF21_.active())
          cF21_.mult_sub(bloc, bupd);
        else if (b.cols() == 1)
          gemv(Trans::N, scalar_t(-1.), F21_, bloc,
               scalar_t(1.), bupd, task_depth);
        else
          gemm(Trans::N, Trans::N, scalar_t(-1.), F21_, bloc,
               scalar_t(1.), bupd, task_depth);
      }
    }
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::bwd_solve_phase1
  (DenseM_t& y, DenseM_t& yupd, int etree_level, int task_depth) const {
    if (dim_sep()) {
      DenseMW_t yloc(dim_sep(), y.cols(), y, this->sep_begin_, 0);
      if (!dim_upd()) return;
      if (cF12_.active())
        cF12_.mult_sub(yupd, yloc);
      else if (y.cols() == 1)
        gemv(Trans::N, scalar_t(-1.), F12_, yupd,
             scalar_t(1.), yloc, task_depth);
      else
        gemm(Trans::N, Trans::N, scalar_t(-1.), F12_, yupd,
             scalar_t(1.), yloc, task_depth);
    }
  }

#if defined(STRUMPACK_FRONTGPU_DEVICE_SOLVE)
  // The solve of a subtree whose factors are on the device, as
  // FrontMAGMA::gpu_solve: one batch a level, all of the level's fronts,
  // from the leaves up (forward) and back down (backward).  The batches
  // point at the factors and at a device copy of the subtree's rows of
  // the right-hand side (the separators of its fronts, which nested
  // dissection numbers contiguously; all rows otherwise), and are made
  // once per number of right-hand sides.
  template<typename scalar_t,typename integer_t>
  struct FrontGPU<scalar_t,integer_t>::DeviceSolve {
    using AD_t = gpu::AssembleData<scalar_t>;
    struct Level {
      std::size_t N = 0, upd_size = 0;
      int max_d1 = 0, max_d2 = 0;
      // MAGMA's batch arrays, the size arrays one longer than the batch
      int *d1 = nullptr, *d2 = nullptr, *ld1 = nullptr, *ld2 = nullptr,
        *nrhs = nullptr, *ldb = nullptr, *inc = nullptr;
      scalar_t **F11 = nullptr, **F12 = nullptr, **F21 = nullptr,
        **rhs = nullptr, **upd = nullptr;
      int **ipiv = nullptr;
      // the extend-add of the children's update parts (host and device)
      std::vector<AD_t> hasm;
      AD_t* dasm = nullptr;
#if defined(STRUMPACK_USE_BITCOMP)
      // compressed panels (compress_level_device), per sweep, [0] the
      // forward one's F21 and [1] the backward one's F12: the chunks'
      // device addresses, their outputs in the scratch and the products'
      // F21 or F12 there (both set at each call, set_scratch), the plan
      // of the level's one decompression
      bool cmp = false;
      std::size_t nch[2] = {0, 0};
      const void** cin[2] = {nullptr, nullptr};
      void** cout[2] = {nullptr, nullptr};
      scalar_t** Fs[2] = {nullptr, nullptr};
      bitcompHandle_t plan[2] = {nullptr, nullptr};
      cudaEvent_t done = nullptr;   // its decompression (on dstream)
#endif
    };
    int nrhs = 0;
    std::size_t lo = 0, n = 0;
    std::vector<Level> L;
    gpu::DeviceMemory<char> mem;
    // the rows of b; each level's update parts, alternating
    scalar_t *b = nullptr, *upd[2] = {nullptr, nullptr};
    gpu::Stream stream;
    gpu::Handle handle;
#if defined(STRUMPACK_USE_BITCOMP)
    // the decompressions' stream: a level's runs while the level before
    // it is solved, into the other half of the scratch (by level parity)
    gpu::Stream dstream;
    // the scratch a call needs (two of its widest level, uncompressed); per
    // sweep the device region of the levels' cout and Fs, as offsets into
    // the scratch on the host, and the scratch it was last set for
    std::size_t scratch_bytes = 0;
    char* dyn[2] = {nullptr, nullptr};
    std::vector<std::size_t> dyn_img[2];
    const char* scratch_set[2] = {nullptr, nullptr};
    void set_scratch(const char* base, int d) {
      if (scratch_set[d] == base || dyn_img[d].empty()) return;
      std::vector<std::uintptr_t> img(dyn_img[d].size());
      for (std::size_t k=0; k<img.size(); k++)
        img[k] = reinterpret_cast<std::uintptr_t>(base) + dyn_img[d][k];
      auto s = gpu::get_cuda_stream(stream);
      gpu_check(cudaMemcpyAsync(dyn[d], img.data(), img.size()*sizeof(std::uintptr_t),
                                cudaMemcpyHostToDevice, s));
      gpu_check(cudaStreamSynchronize(s));
      scratch_set[d] = base;
    }
    ~DeviceSolve() {
      for (auto& Lv : L) {
        for (int d=0; d<2; d++)
          if (Lv.plan[d]) bitcompDestroyPlan(Lv.plan[d]);
        if (Lv.done) cudaEventDestroy(Lv.done);
      }
    }
    // level l's decompression for sweep d, on dstream
    void decompress(int l, int d) {
      auto& Lv = L[l];
      if (!Lv.cmp || !Lv.nch[d]) return;
      bitcomp_check(bitcompBatchUncompress(Lv.plan[d], Lv.cin[d], Lv.cout[d]),
                    "decompression");
      gpu_check(cudaEventRecord(Lv.done, gpu::get_cuda_stream(dstream)));
    }
    // the solve's stream waits for level l's decompression
    void await(int l) {
      auto& Lv = L[l];
      if (Lv.cmp && (Lv.nch[0] || Lv.nch[1]))
        gpu_check(cudaStreamWaitEvent(gpu::get_cuda_stream(stream), Lv.done, 0));
    }
#endif

    DeviceSolve(const FG_t& root, std::size_t brows, int nrhs_)
      : nrhs(nrhs_), handle(stream) {
      std::vector<std::vector<const F_t*>> fp(root.levels());
      root.get_level_fronts_gpu(fp);
      const std::size_t lvls = fp.size();
      std::vector<std::vector<const FG_t*>> fg(lvls);
      std::size_t first = root.sep_begin(), rows = 0, Itot = 0, max_upd = 0;
      L.resize(lvls);
      for (std::size_t l=0; l<lvls; l++) {
        auto& Lv = L[l];
        for (auto F : fp[l]) {
          auto G = dynamic_cast<const FG_t*>(F);
          if (!G || (!G->dfac_ && (G->dim_sep() || G->dim_upd())))
            throw std::logic_error("FrontGPU: a front without device factors");
          fg[l].push_back(G);
          first = std::min(first, std::size_t(G->sep_begin()));
          rows += G->dim_sep();
          Lv.upd_size += G->dim_upd();
          Lv.max_d1 = std::max(Lv.max_d1, int(G->dim_sep()));
          Lv.max_d2 = std::max(Lv.max_d2, int(G->dim_upd()));
          if (G->lchild_) Itot += G->lchild_->dim_upd();
          if (G->rchild_) Itot += G->rchild_->dim_upd();
#if defined(STRUMPACK_USE_BITCOMP)
          if (G->dF21c_ || G->dF12c_) {
            Lv.cmp = true;
            Lv.nch[0] += G->cF21_.chunks();
            Lv.nch[1] += G->cF12_.chunks();
          }
#endif
        }
        Lv.N = fg[l].size();
        max_upd = std::max(max_upd, Lv.upd_size);
      }
#if defined(STRUMPACK_USE_BITCOMP)
      // each front's panel at its place in the scratch, a level at a
      // time, the levels of each parity in their half of it
      std::vector<std::vector<std::size_t>> pan(lvls);
      std::size_t half = 0;
      for (std::size_t l=0; l<lvls; l++) {
        if (!L[l].cmp) continue;
        std::size_t at = 0;
        for (auto G : fg[l]) {
          pan[l].push_back(at);
          at += gpu::round_up(std::size_t(G->dim_sep()) * G->dim_upd() * sizeof(scalar_t));
        }
        half = std::max(half, at);
      }
      for (std::size_t l=0; l<lvls; l++)
        for (auto& o : pan[l]) o += (l % 2) * half;
      scratch_bytes = 2 * half;
#endif
      if (rows == std::size_t(root.sep_end()) - first) { lo = first; n = rows; }
      else if (brows) { lo = 0; n = brows; }
      else throw std::logic_error("FrontGPU: the subtree's rows are not contiguous");

      auto up = [](std::size_t bytes) { return gpu::round_up(bytes); };
      const std::size_t bbytes = up(n*nrhs*sizeof(scalar_t)),
        ubytes = up(max_upd*nrhs*sizeof(scalar_t));
      std::size_t bytes = bbytes + 2*ubytes;
      std::vector<std::size_t> off(lvls);
      for (std::size_t l=0; l<lvls; l++) {
        const std::size_t N = L[l].N;
        off[l] = bytes;
        bytes += up(7*(N+1)*sizeof(int)) + up(5*N*sizeof(scalar_t*)) +
          up(N*sizeof(int*)) + up(N*sizeof(AD_t));
#if defined(STRUMPACK_USE_BITCOMP)
        bytes += up(L[l].nch[0]*sizeof(void*)) + up(L[l].nch[1]*sizeof(void*));
#endif
      }
      const std::size_t Ioff = bytes;
      bytes += up(Itot*sizeof(std::size_t));
#if defined(STRUMPACK_USE_BITCOMP)
      std::size_t dyn_off[2] = {0, 0};
      for (int s=0; s<2; s++) {
        dyn_off[s] = bytes;
        std::size_t n = 0;
        for (auto& Lv : L) if (Lv.cmp) n += Lv.nch[s] + Lv.N;
        bytes += up(n*sizeof(void*));
      }
#endif
      mem = gpu::DeviceMemory<char>(bytes);
      char* d = mem;
#if defined(STRUMPACK_USE_BITCOMP)
      dyn[0] = d + dyn_off[0];
      dyn[1] = d + dyn_off[1];
      std::size_t dyn_at[2] = {0, 0};   // entries, per sweep
#endif
      b = reinterpret_cast<scalar_t*>(d);
      upd[0] = reinterpret_cast<scalar_t*>(d + bbytes);
      upd[1] = reinterpret_cast<scalar_t*>(d + bbytes + ubytes);

      // each front's update part, in its level's half
      std::unordered_map<const F_t*, scalar_t*> upd_of;
      for (std::size_t l=0; l<lvls; l++) {
        auto u = upd[l % 2];
        for (auto G : fg[l]) {
          upd_of[G] = u;
          u += std::size_t(nrhs) * G->dim_upd();
        }
      }
      // the batches, staged on the host as they lie on the device
      const std::size_t meta = off.empty() ? Ioff : off[0];
      std::vector<char> h(bytes - meta);
      auto host = [&](std::size_t o) { return h.data() + (o - meta); };
      auto dI = reinterpret_cast<std::size_t*>(d + Ioff);
      auto hI = reinterpret_cast<std::size_t*>(host(Ioff));
      for (std::size_t l=0; l<lvls; l++) {
        auto& Lv = L[l];
        const std::size_t N = Lv.N;
        std::size_t o = off[l];
        auto hint = reinterpret_cast<int*>(host(o));
        Lv.d1 = reinterpret_cast<int*>(d + o);
        Lv.d2 = Lv.d1 + (N+1);     Lv.ld1 = Lv.d2 + (N+1);
        Lv.ld2 = Lv.ld1 + (N+1);   Lv.nrhs = Lv.ld2 + (N+1);
        Lv.ldb = Lv.nrhs + (N+1);  Lv.inc = Lv.ldb + (N+1);
        o += up(7*(N+1)*sizeof(int));
        auto hptr = reinterpret_cast<scalar_t**>(host(o));
        Lv.F11 = reinterpret_cast<scalar_t**>(d + o);
        Lv.F12 = Lv.F11 + N;  Lv.F21 = Lv.F12 + N;
        Lv.rhs = Lv.F21 + N;  Lv.upd = Lv.rhs + N;
        o += up(5*N*sizeof(scalar_t*));
        auto hpiv = reinterpret_cast<int**>(host(o));
        Lv.ipiv = reinterpret_cast<int**>(d + o);
        o += up(N*sizeof(int*));
        auto hasm = reinterpret_cast<AD_t*>(host(o));
        Lv.dasm = reinterpret_cast<AD_t*>(d + o);
        Lv.hasm.reserve(N);
#if defined(STRUMPACK_USE_BITCOMP)
        // the chunks' device addresses, and the outputs and products in
        // the scratch (as offsets: set_scratch)
        o += up(N*sizeof(AD_t));
        const void** hcin[2];
        for (int s=0; s<2; s++) {
          hcin[s] = reinterpret_cast<const void**>(host(o));
          Lv.cin[s] = reinterpret_cast<const void**>(d + o);
          o += up(Lv.nch[s]*sizeof(void*));
        }
        if (Lv.cmp) {
          for (int s=0; s<2; s++) {
            auto& img = dyn_img[s];
            Lv.cout[s] = reinterpret_cast<void**>(dyn[s]) + dyn_at[s];
            Lv.Fs[s] = reinterpret_cast<scalar_t**>(dyn[s]) + dyn_at[s] + Lv.nch[s];
            img.resize(dyn_at[s] + Lv.nch[s] + N, 0);
            std::size_t k = dyn_at[s];
            for (std::size_t i=0; i<N; i++) {
              auto G = fg[l][i];
              const auto& P = s ? G->cF12_ : G->cF21_;
              const char* base = s ? G->dF12c_ : G->dF21c_;
              const std::size_t rows = s ? G->dim_sep() : G->dim_upd(),
                cc = BitcompPanel<scalar_t>::chunk_columns(rows);
              for (std::size_t c=0; c<P.chunks(); c++, k++) {
                hcin[s][k - dyn_at[s]] = base + P.chunk_offset(c);
                img[k] = pan[l][i] + c*cc*rows*sizeof(scalar_t);
              }
              img[dyn_at[s] + Lv.nch[s] + i] = pan[l][i];
            }
            dyn_at[s] += Lv.nch[s] + N;
            if (Lv.nch[s]) {
              bitcomp_check(bitcompCreateBatchPlan
                            (&Lv.plan[s], Lv.nch[s],
                             bitcomp_dtype<typename RealType<scalar_t>::value_type>(),
                             BITCOMP_LOSSY_FP_TO_SIGNED, BITCOMP_DEFAULT_ALGO), "plan");
              bitcomp_check(bitcompSetStream(Lv.plan[s], gpu::get_cuda_stream(dstream)), "stream");
            }
          }
          gpu_check(cudaEventCreateWithFlags(&Lv.done, cudaEventDisableTiming));
        }
#endif
        for (std::size_t i=0; i<N; i++) {
          auto G = fg[l][i];
          const int ds = G->dim_sep(), du = G->dim_upd();
          hint[i] = ds;                hint[i+  (N+1)] = du;
          hint[i+2*(N+1)] = std::max(1, ds);
          hint[i+3*(N+1)] = std::max(1, du);
          hint[i+4*(N+1)] = nrhs;      hint[i+5*(N+1)] = int(n);
          hint[i+6*(N+1)] = 1;
          auto F11 = G->dfac_, F12 = F11 + std::size_t(ds)*ds,
            F21 = F12 + std::size_t(ds)*du;
          auto r = b + (std::size_t(G->sep_begin()) - lo);
          auto u = upd_of[G];
          hptr[i] = F11;  hptr[i+N] = F12;  hptr[i+2*N] = F21;
          hptr[i+3*N] = r;  hptr[i+4*N] = u;
          hpiv[i] = G->dpiv_;
          AD_t a(ds, du, r, u);
          if (G->lchild_) {
            const auto cu = G->lchild_->dim_upd();
            G->lchild_->upd_to_parent(G, hI);
            a.set_ext_add_left(cu, upd_of[G->lchild_.get()], dI);
            hI += cu;  dI += cu;
          }
          if (G->rchild_) {
            const auto cu = G->rchild_->dim_upd();
            G->rchild_->upd_to_parent(G, hI);
            a.set_ext_add_right(cu, upd_of[G->rchild_.get()], dI);
            hI += cu;  dI += cu;
          }
          Lv.hasm.push_back(a);
          hasm[i] = a;
        }
      }
      gpu::copy_host_to_device<char>(d + meta, h.data(), h.size());
    }
  };

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::device_solve
  (bool forward, DenseM_t& b, DenseM_t* work) const {
    gpu::activate();
    const int nrhs = b.cols();
    if (!dsolve_ || dsolve_->nrhs != nrhs) {
      dsolve_.reset();
      dsolve_.reset(new DeviceSolve(*this, b.rows(), nrhs));
    }
    auto& S = *dsolve_;
    auto& h = S.handle;
    const int lvls = S.L.size();
#if defined(STRUMPACK_USE_BITCOMP)
    // the scratch of the compressed panels, taken before b is touched
    // (a failure here sends the subtree to the host solve)
    gpu::DeviceMemory<char> scratch;
    if (S.scratch_bytes) {
      scratch = solve_scratch().take(S.scratch_bytes);
      S.set_scratch(scratch, forward ? 0 : 1);
    }
    struct Give {
      gpu::DeviceMemory<char>& d;
      gpu::Stream &s, &ds;
      ~Give() {
        if (d.size()) {
          ds.synchronize();
          s.synchronize();
          solve_scratch().give(std::move(d));
        }
      }
    } give{scratch, S.stream, S.dstream};
#endif
    const std::size_t dupd = dim_upd(), sz = sizeof(scalar_t);
    // this front's update part, as Front keeps it (work[0])
    DenseMW_t bupd(dupd, nrhs, work[0], 0, 0);
    gpu_check(cudaMemcpy2D(S.b, S.n*sz, b.ptr(S.lo, 0), b.ld()*sz,
                           S.n*sz, nrhs, cudaMemcpyHostToDevice));
    if (forward) {
#if defined(STRUMPACK_USE_BITCOMP)
      if (S.scratch_bytes) S.decompress(lvls-1, 0);
#endif
      for (int l=lvls-1; l>=0; l--) {
        auto& Lv = S.L[l];
        S.stream.synchronize();
        scalar_t** F21 = Lv.F21;
#if defined(STRUMPACK_USE_BITCOMP)
        // the next level's F21 into the other half (level l+1's products,
        // which read it, are done), this level's awaited before its own
        if (S.scratch_bytes) {
          if (l) S.decompress(l-1, 0);
          if (Lv.cmp) { S.await(l); F21 = Lv.Fs[0]; }
        }
#endif
        gpu::memset<scalar_t>(S.upd[l % 2], 0, Lv.upd_size*nrhs);
        if (l != lvls-1)
          gpu::extend_add_rhs(int(S.n), nrhs, Lv.N, Lv.hasm.data(), Lv.dasm);
        gpu::synchronize_default_stream();
        if (Lv.max_d1) {
          gpu::laswp_fwd_vbatched
            (h, Lv.nrhs, nrhs, Lv.rhs, Lv.ldb, Lv.ipiv, Lv.d1, Lv.N);
          gpu::magma::trsm_vbatched_max_nocheck
            (MagmaLeft, MagmaLower, MagmaNoTrans, MagmaUnit,
             Lv.max_d1, nrhs, Lv.d1, Lv.nrhs, scalar_t(1.),
             Lv.F11, Lv.ld1, Lv.rhs, Lv.ldb, Lv.N, h);
          gpu::magma::trsm_vbatched_max_nocheck
            (MagmaLeft, MagmaUpper, MagmaNoTrans, MagmaNonUnit,
             Lv.max_d1, nrhs, Lv.d1, Lv.nrhs, scalar_t(1.),
             Lv.F11, Lv.ld1, Lv.rhs, Lv.ldb, Lv.N, h);
        }
        if (Lv.max_d1 && Lv.max_d2) {
          if (nrhs == 1)
            gpu::magma::gemv_vbatched_max_nocheck
              (MagmaNoTrans, Lv.d2, Lv.d1, scalar_t(-1.), F21, Lv.ld2,
               Lv.rhs, Lv.inc, scalar_t(1.), Lv.upd, Lv.inc, Lv.N,
               Lv.max_d2, Lv.max_d1, h);
          else
            gpu::magma::gemm_vbatched_max_nocheck
              (MagmaNoTrans, MagmaNoTrans, Lv.d2, Lv.nrhs, Lv.d1,
               scalar_t(-1.), F21, Lv.ld2, Lv.rhs, Lv.ldb, scalar_t(1.),
               Lv.upd, Lv.ld2, Lv.N, Lv.max_d2, nrhs, Lv.max_d1, h);
        }
      }
      S.stream.synchronize();
      if (dupd)
        gpu_check(cudaMemcpy2D(bupd.data(), bupd.ld()*sz, S.upd[0], dupd*sz,
                               dupd*sz, nrhs, cudaMemcpyDeviceToHost));
    } else {
      if (dupd)
        gpu_check(cudaMemcpy2D(S.upd[0], dupd*sz, bupd.data(), bupd.ld()*sz,
                               dupd*sz, nrhs, cudaMemcpyHostToDevice));
#if defined(STRUMPACK_USE_BITCOMP)
      if (S.scratch_bytes) S.decompress(0, 1);
#endif
      for (int l=0; l<lvls; l++) {
        auto& Lv = S.L[l];
        scalar_t** F12 = Lv.F12;
#if defined(STRUMPACK_USE_BITCOMP)
        // as the forward sweep: the next level's F12 ahead (level l-1's
        // products are done, the loop synchronizes after each level)
        if (S.scratch_bytes) {
          if (l+1 < lvls) S.decompress(l+1, 1);
          if (Lv.cmp) { S.await(l); F12 = Lv.Fs[1]; }
        }
#endif
        if (Lv.max_d1 && Lv.max_d2) {
          if (nrhs == 1)
            gpu::magma::gemv_vbatched_max_nocheck
              (MagmaNoTrans, Lv.d1, Lv.d2, scalar_t(-1.), F12, Lv.ld1,
               Lv.upd, Lv.inc, scalar_t(1.), Lv.rhs, Lv.inc, Lv.N,
               Lv.max_d1, Lv.max_d2, h);
          else
            gpu::magma::gemm_vbatched_max_nocheck
              (MagmaNoTrans, MagmaNoTrans, Lv.d1, Lv.nrhs, Lv.d2,
               scalar_t(-1.), F12, Lv.ld1, Lv.upd, Lv.ld2, scalar_t(1.),
               Lv.rhs, Lv.ldb, Lv.N, Lv.max_d1, nrhs, Lv.max_d2, h);
        }
        S.stream.synchronize();
        if (l != lvls-1)
          gpu::extract_rhs(int(S.n), nrhs, Lv.N, Lv.hasm.data(), Lv.dasm);
        gpu::synchronize_default_stream();
      }
    }
    S.stream.synchronize();
    gpu_check(cudaMemcpy2D(b.ptr(S.lo, 0), b.ld()*sz, S.b, S.n*sz,
                           S.n*sz, nrhs, cudaMemcpyDeviceToHost));
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::forward_multifrontal_solve
  (DenseM_t& b, DenseM_t* work, int etree_level, int task_depth) const {
    if (device_kept() && !dsolve_failed_) {
      // (only making the batches can fail, before b is touched)
      try { device_solve(true, b, work); return; }
      catch (const std::exception&) { dsolve_failed_ = true; dsolve_.reset(); }
    }
    F_t::forward_multifrontal_solve(b, work, etree_level, task_depth);
  }

  template<typename scalar_t,typename integer_t> void
  FrontGPU<scalar_t,integer_t>::backward_multifrontal_solve
  (DenseM_t& y, DenseM_t* work, int etree_level, int task_depth) const {
    if (device_kept() && !dsolve_failed_) {
      try { device_solve(false, y, work); return; }
      catch (const std::exception&) { dsolve_failed_ = true; dsolve_.reset(); }
    }
    F_t::backward_multifrontal_solve(y, work, etree_level, task_depth);
  }
#endif

  template<typename scalar_t,typename integer_t> ReturnCode
  FrontGPU<scalar_t,integer_t>::node_inertia
  (integer_t& neg, integer_t& zero, integer_t& pos) const {
    using real_t = typename RealType<scalar_t>::value_type;
    for (std::size_t i=0; i<F11_.rows(); i++) {
      if (piv_[i] != int(i+1)) return ReturnCode::INACCURATE_INERTIA;
      auto absFii = std::abs(F11_(i, i));
      if (absFii > real_t(0.)) pos++;
      else if (absFii < real_t(0.)) neg++;
      else if (absFii == real_t(0.)) zero++;
      else std::cerr << "F(" << i << "," << i << ")=" << F11_(i,i) << std::endl;
    }
    return ReturnCode::SUCCESS;
  }

  // explicit template instantiations
  template class FrontGPU<float,int>;
  template class FrontGPU<double,int>;
  template class FrontGPU<std::complex<float>,int>;
  template class FrontGPU<std::complex<double>,int>;

  template class FrontGPU<float,long int>;
  template class FrontGPU<double,long int>;
  template class FrontGPU<std::complex<float>,long int>;
  template class FrontGPU<std::complex<double>,long int>;

  template class FrontGPU<float,long long int>;
  template class FrontGPU<double,long long int>;
  template class FrontGPU<std::complex<float>,long long int>;
  template class FrontGPU<std::complex<double>,long long int>;

} // end namespace strumpack
