// Fused MoE finalize + shared-expert add + equal-shard CP/TP ReduceScatter on Blackwell (SM100/SM103).
//
// Eliminates the full [T, H] BF16 HBM round-trip between `moe_finalize_fuse_shared` and the
// subsequent `attn_cp_interleave_reduce_scatter` collective by streaming each rank's finalized
// rows directly into peer symmetric-memory slots over NVLink/NVSwitch, then reducing in canonical
// rank order (0..kWorld-1) in FP32 directly into each rank's [T / kWorld, H] output slice.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace sglang {

namespace device::moe_finalize_cp_rs {

inline constexpr uint32_t kBlockSize = 128;
inline constexpr uint32_t kVec = 8;
inline constexpr uint32_t kPairs = kVec / 2;
inline constexpr uint32_t kMaxWorld = 8;
inline constexpr uint32_t kFlagPhases = 2;
inline constexpr uint32_t kMaxRpt = 64;

struct alignas(16) PeerSignal {
  uint64_t nz_mask;
  uint64_t sig;
};

using Pairs = AlignedVector<bf16x2_t, kPairs>;

namespace ptx {

// Stream routed rows with evict-first priority to keep peer workspace rows in L2.
SGL_DEVICE void ld_global_ef(void* dst, const void* ptr) {
  auto* r = static_cast<uint32_t*>(dst);
  asm volatile(
      "{\n\t.reg .b64 pol;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\t"
      "ld.global.L1::evict_first.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], pol;\n\t}"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "l"(ptr));
}

SGL_DEVICE void st_peer_16B(const void* src, void* dst) {
  const auto* r = static_cast<const uint32_t*>(src);
  asm volatile("st.relaxed.sys.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst),
               "r"(r[0]),
               "r"(r[1]),
               "r"(r[2]),
               "r"(r[3])
               : "memory");
}

SGL_DEVICE void ld_peer_16B(void* dst, const void* src) {
  auto* r = static_cast<uint32_t*>(dst);
  asm volatile("ld.relaxed.sys.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "l"(src)
               : "memory");
}

SGL_DEVICE void st_release_sys_u64(uint64_t* dst, uint64_t val) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(dst), "l"(val) : "memory");
}

SGL_DEVICE uint64_t ld_acquire_sys_u64(const uint64_t* src) {
  uint64_t val;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(src) : "memory");
  return val;
}

SGL_DEVICE void st_relaxed_sys_u64(uint64_t* dst, uint64_t val) {
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(dst), "l"(val) : "memory");
}

SGL_DEVICE uint64_t ld_relaxed_sys_u64(const uint64_t* src) {
  uint64_t val;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(src) : "memory");
  return val;
}

}  // namespace ptx

struct Params {
  const bf16_t* __restrict__ gemm2_out;
  const int32_t* __restrict__ permuted_idx;
  const void* __restrict__ expert_weights;
  const bf16_t* __restrict__ shared;  // kHasShared: full partials. Otherwise: optional local epilogue.
  bf16_t* __restrict__ out;
  uint8_t* peer_ws[kMaxWorld];
  PeerSignal* peer_flags[kMaxWorld];
  uint32_t* epoch_state;  // Rank-local [round, completed CTAs].
  size_t phase_ws_bytes;
  int64_t out_stride;
  int64_t shared_stride;
  uint64_t gemm2_stride;
  uint32_t local_tokens;
  uint32_t num_chunks;
  uint32_t col_blocks;
  uint32_t row_blocks;
  uint32_t rows_per_tile;
  uint32_t rank;
  uint32_t flag_stride;
  bool round_routed;
};

template <typename TW, uint32_t K>
struct Route {
  using wbits_t = std::conditional_t<sizeof(TW) == 2, uint16_t, uint32_t>;

  int32_t row;
  uint32_t weight;

  SGL_DEVICE void load(const Params& p, uint32_t token, uint32_t lane_id) {
    row = -1;
    weight = 0;
    if (lane_id < K) {
      row = p.permuted_idx[static_cast<size_t>(token) * K + lane_id];
      weight = static_cast<const wbits_t*>(p.expert_weights)[static_cast<size_t>(token) * K + lane_id];
    }
  }
};

// Issue the next load before consuming the current one, preserving left-to-right order.
template <typename Load, typename Consume>
SGL_DEVICE void pipeline(uint32_t mask, Load load, Consume consume) {
  if (!mask) return;
  auto current = load(__ffs(mask) - 1u);
  for (mask &= mask - 1u; mask; mask &= mask - 1u) {
    auto next = load(__ffs(mask) - 1u);
    consume(current);
    current = next;
  }
  consume(current);
}

template <bool kHasShared, typename TW, uint32_t K>
SGL_DEVICE Pairs finalize(const Params& p, const Route<TW, K>& cur, uint32_t mask, uint32_t token, uint32_t chunk) {
  Pairs shared;
  if constexpr (kHasShared) shared.load(p.shared + static_cast<int64_t>(token) * p.shared_stride, chunk);
  const uint32_t col = chunk * kVec;
  fp32x2_t acc[kPairs]{};
  struct Expert {
    Pairs values;
    uint32_t weight;
  };
  auto load = [&](uint32_t k) {
    const int32_t row = __shfl_sync(0xffffffffu, cur.row, k);
    Expert expert;
    ptx::ld_global_ef(&expert.values, p.gemm2_out + static_cast<size_t>(row) * p.gemm2_stride + col);
    expert.weight = __shfl_sync(0xffffffffu, cur.weight, k);
    return expert;
  };
  pipeline(mask, load, [&](const Expert& expert) {
    const auto& in = expert.values;
    const uint32_t w_bits = expert.weight;
    if constexpr (std::is_same_v<TW, bf16_t>) {
      const auto w = __ushort_as_bfloat16(static_cast<uint16_t>(w_bits));
#pragma unroll
      for (uint32_t e = 0; e < kPairs; ++e) {
        acc[e].x = math::fma_f32_bf16(in[e].x, w, acc[e].x);
        acc[e].y = math::fma_f32_bf16(in[e].y, w, acc[e].y);
      }
    } else {
      const auto w = __uint_as_float(w_bits);
#pragma unroll
      for (uint32_t e = 0; e < kPairs; ++e) {
        acc[e] = math::fma_f32x2({w, w}, cast<fp32x2_t>(in[e]), acc[e]);
      }
    }
  });
  Pairs out;
#pragma unroll
  for (uint32_t e = 0; e < kPairs; ++e) {
    if constexpr (kHasShared) {
      // Native TRT-LLM finalize materializes BF16 before the separate shared add.
      if (p.round_routed) {
        out[e] = __hadd2(cast<bf16x2_t>(acc[e]), shared[e]);
        continue;
      }
      const auto sh = cast<fp32x2_t>(shared[e]);
      acc[e].x += sh.x;
      acc[e].y += sh.y;
    }
    out[e] = cast<bf16x2_t>(acc[e]);
  }
  return out;
}

template <typename TW, uint32_t K, uint32_t kWorld, bool kHasShared>
__global__ __launch_bounds__(kBlockSize, 8) void finalize_cp_rs_v2_kernel(const __grid_constant__ Params p) {
  static_assert(K >= 1 && K <= 32);
  static_assert(kWorld == 2 || kWorld == 4 || kWorld == 8);
  __shared__ uint64_t send_masks[kWorld];
  __shared__ uint64_t recv_masks[kWorld];

  const uint32_t cta_id = blockIdx.x;
  const uint32_t col_blk = cta_id % p.col_blocks;
  const uint32_t row_blk = cta_id / p.col_blocks;
  const uint32_t lane_id = threadIdx.x & 31u;
  const uint32_t chunk = col_blk * kBlockSize + threadIdx.x;
  const uint32_t safe_chunk = min(chunk, p.num_chunks - 1u);
  const bool active_col = chunk < p.num_chunks;

  const uint32_t rpt = p.rows_per_tile;
  const uint32_t tile_stride = p.row_blocks * rpt;
  const uint32_t num_tiles = (p.local_tokens + tile_stride - 1u) / tile_stride;
  const uint32_t my_rank = p.rank;
  const uint32_t base_round = __nv_atomic_load_n(p.epoch_state, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);

  auto peer_slot = [](uint32_t src, uint32_t dst) -> uint32_t { return src < dst ? src : (src - 1u); };

  const size_t cta_slot_bytes = size_t{rpt} * kBlockSize * sizeof(Pairs);
  const size_t rank_slot_bytes = size_t{gridDim.x} * cta_slot_bytes;
  for (uint32_t tile = 0; tile < num_tiles; ++tile) {
    // Fixed halves remain disjoint even when the next launch changes the grid or rpt.
    const uint32_t round = base_round + tile;
    const uint32_t phase = round & 1u;
    const uint64_t sig = uint64_t{round} + 1u;
    const uint32_t r_start = tile * tile_stride + row_blk * rpt;
    const uint32_t rows = r_start < p.local_tokens ? min(rpt, p.local_tokens - r_start) : 0u;
    const size_t phase_base = phase * p.phase_ws_bytes + cta_id * cta_slot_bytes;
    auto signal = [&](uint32_t src, uint32_t dst) {
      return p.peer_flags[dst] + (phase * kWorld + src) * p.flag_stride + cta_id;
    };
    auto slot = [&](uint32_t src, uint32_t dst, uint32_t j) {
      return p.peer_ws[dst] + phase_base + peer_slot(src, dst) * rank_slot_bytes +
             (size_t{j} * kBlockSize + threadIdx.x) * sizeof(Pairs);
    };
    auto push = [&](uint32_t dst, auto store) {
      uint64_t nz_mask = 0;
      const uint32_t token = dst * p.local_tokens + r_start;
      Route<TW, K> cur;
      if (rows) cur.load(p, token, lane_id);
      for (uint32_t j = 0; j < rows; ++j) {
        Route<TW, K> next;
        if (j + 1u < rows) next.load(p, token + j + 1u, lane_id);
        // All warps see the same routes, including the partial column block.
        const uint32_t emask = __ballot_sync(0xffffffffu, cur.row != -1);
        if (kHasShared || emask) {
          nz_mask |= uint64_t{1} << j;
          const Pairs value = finalize<kHasShared>(p, cur, emask, token + j, safe_chunk);
          if (active_col) store(j, value);
        }
        if (j + 1u < rows) cur = next;
      }
      return kHasShared ? ~uint64_t{0} : nz_mask;
    };
    for (uint32_t step = 1; step < kWorld; ++step) {
      const uint32_t dst = (my_rank + step) % kWorld;
      const uint64_t mask =
          push(dst, [&](uint32_t j, const Pairs& value) { ptx::st_peer_16B(&value, slot(my_rank, dst, j)); });
      if (threadIdx.x == 0) send_masks[dst] = mask;
    }
    __syncthreads();
    const uint32_t peer = threadIdx.x;
    if (peer < kWorld && peer != my_rank) {
      auto* f = signal(my_rank, peer);
      ptx::st_relaxed_sys_u64(&f->nz_mask, send_masks[peer]);
      ptx::st_release_sys_u64(&f->sig, sig);
    }

    // Overlap local finalize with the remote stores.
    const uint64_t local_mask = push(my_rank, [&](uint32_t j, const Pairs& value) {
      value.store(p.out + static_cast<int64_t>(r_start + j) * p.out_stride, chunk);
    });
    if (peer < kWorld && peer != my_rank) {
      auto* f = signal(peer, my_rank);
      while (ptx::ld_acquire_sys_u64(&f->sig) != sig) {
      }
      recv_masks[peer] = ptx::ld_relaxed_sys_u64(&f->nz_mask);
      // A CTA may be absent for an entire counter wrap. Zero is never a live signal.
      ptx::st_relaxed_sys_u64(&f->sig, 0);
    }
    __syncthreads();

    if (active_col) {
      for (uint32_t j = 0; j < rows; ++j) {
        const uint32_t u = r_start + j;
        uint32_t active_ranks = 0;
#pragma unroll
        for (uint32_t src = 0; src < kWorld; ++src) {
          const uint64_t mask = src == my_rank ? local_mask : recv_masks[src];
          if ((mask >> j) & 1u) active_ranks |= 1u << src;
        }
        // Starting at +0, omitted +0 partials leave the canonical FP32 sum unchanged.
        fp32x2_t acc[kPairs]{};
        auto load = [&](uint32_t src) {
          Pairs v;
          if (src == my_rank) {
            v.load(p.out + static_cast<int64_t>(u) * p.out_stride, chunk);
          } else {
            ptx::ld_peer_16B(&v, slot(src, my_rank, j));
          }
          return v;
        };
        pipeline(active_ranks, load, [&](const Pairs& v) {
#pragma unroll
          for (uint32_t e = 0; e < kPairs; ++e) {
            const auto vf = cast<fp32x2_t>(v[e]);
            acc[e].x += vf.x;
            acc[e].y += vf.y;
          }
        });
        Pairs out_v;
#pragma unroll
        for (uint32_t e = 0; e < kPairs; ++e) {
          out_v[e] = cast<bf16x2_t>(acc[e]);
        }
        if constexpr (!kHasShared) {
          // Replicated shared MLP, evaluated on the destination's rows only.
          if (p.shared != nullptr) {
            Pairs shared;
            shared.load(p.shared + static_cast<int64_t>(u) * p.shared_stride, chunk);
#pragma unroll
            for (uint32_t e = 0; e < kPairs; ++e) {
              out_v[e] = __hadd2(out_v[e], shared[e]);
            }
          }
        }
        out_v.store(p.out + static_cast<int64_t>(u) * p.out_stride, chunk);
      }
    }
    __syncthreads();
  }

  // All CTAs have read the round before the last arrival. Only the next
  // stream-ordered launch consumes the new state, so no publication fence.
  if (threadIdx.x == 0 && atomicAdd(&p.epoch_state[1], 1u) + 1u == gridDim.x) {
    __nv_atomic_store_n(p.epoch_state + 1, 0u, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    __nv_atomic_store_n(p.epoch_state, base_round + num_tiles, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
  }
}

}  // namespace device::moe_finalize_cp_rs

template <typename TW, uint32_t K, uint32_t kWorld, bool kHasShared>
struct MoeFinalizeCpReduceScatterKernel {
  static void
  run(const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView gemm2_out,
      const tvm::ffi::TensorView permuted_idx,
      const tvm::ffi::TensorView expert_weights,
      const tvm::ffi::Optional<tvm::ffi::TensorView> shared,
      const tvm::ffi::TensorView peer_ws_ptrs,
      const tvm::ffi::TensorView peer_flag_ptrs,
      const tvm::ffi::TensorView epoch_state,
      int64_t rank,
      int64_t ws_bytes,
      int64_t flag_stride,
      bool round_routed) {
    using namespace host;
    namespace d = device::moe_finalize_cp_rs;

    RuntimeCheck(rank >= 0 && rank < static_cast<int64_t>(kWorld), "rank out of range: ", rank);
    RuntimeCheck(out.dim() == 2 && gemm2_out.dim() == 2, "out and gemm2_out must be 2D");
    const int64_t local_tokens = out.size(0);
    const int64_t hidden_size = out.size(1);
    const int64_t total_tokens = local_tokens * static_cast<int64_t>(kWorld);
    if (local_tokens == 0) return;

    RuntimeCheck(hidden_size > 0 && (hidden_size % d::kVec) == 0, "hidden_size must be a positive multiple of 8");
    RuntimeCheck(
        out.stride(1) == 1 && out.stride(0) >= hidden_size && (out.stride(0) % d::kVec) == 0,
        "out must have non-overlapping 16B-aligned rows");
    RuntimeCheck(
        gemm2_out.size(1) >= hidden_size && gemm2_out.stride(1) == 1 && gemm2_out.stride(0) >= hidden_size &&
            (gemm2_out.stride(0) % d::kVec) == 0,
        "gemm2_out must have non-overlapping 16B-aligned rows with width >= hidden_size");
    const auto out_begin = reinterpret_cast<uintptr_t>(out.data_ptr());
    const auto gemm2_begin = reinterpret_cast<uintptr_t>(gemm2_out.data_ptr());
    RuntimeCheck(out_begin % 16 == 0 && gemm2_begin % 16 == 0, "out and gemm2_out must be 16-byte aligned");
    auto span_bytes = [](int64_t rows, int64_t row_stride, int64_t cols, size_t elem_bytes) -> size_t {
      if (rows <= 0 || cols <= 0) return 0;
      return (static_cast<size_t>(rows - 1) * static_cast<size_t>(row_stride) + static_cast<size_t>(cols)) * elem_bytes;
    };
    auto ranges_disjoint = [](uintptr_t a0, size_t alen, uintptr_t b0, size_t blen) -> bool {
      if (alen == 0 || blen == 0) return true;
      return (a0 + alen <= b0) || (b0 + blen <= a0);
    };
    const size_t out_bytes = span_bytes(local_tokens, out.stride(0), hidden_size, sizeof(bf16_t));
    const size_t gemm2_bytes = span_bytes(gemm2_out.size(0), gemm2_out.stride(0), gemm2_out.size(1), sizeof(bf16_t));
    RuntimeCheck(ranges_disjoint(out_begin, out_bytes, gemm2_begin, gemm2_bytes), "out must not overlap gemm2_out");

    auto dev = out.device();
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLGPU>();
    auto local_tokens_sym = SymbolicSize{"local_tokens"};
    auto hidden_sym = SymbolicSize{"hidden"};
    auto perm_rows_sym = SymbolicSize{"perm_rows"};
    auto padded_hidden_sym = SymbolicSize{"padded_hidden"};
    TensorMatcher({local_tokens_sym, hidden_sym})
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device_sym)
        .verify(out);
    TensorMatcher({perm_rows_sym, padded_hidden_sym})
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device_sym)
        .verify(gemm2_out);
    RuntimeCheck(
        permuted_idx.dim() == 1 && permuted_idx.size(0) >= total_tokens * K && permuted_idx.is_contiguous() &&
            permuted_idx.dtype().code == kDLInt && permuted_idx.dtype().bits == 32 &&
            permuted_idx.device().device_type == kDLGPU && permuted_idx.device().device_id == dev.device_id,
        "permuted_idx must be contiguous int32 on same GPU with len >= T * K");
    const auto idx_begin = reinterpret_cast<uintptr_t>(permuted_idx.data_ptr());
    const size_t idx_bytes = static_cast<size_t>(total_tokens) * K * sizeof(int32_t);
    RuntimeCheck(ranges_disjoint(out_begin, out_bytes, idx_begin, idx_bytes), "out must not overlap permuted_idx");
    RuntimeCheck(
        expert_weights.dim() == 2 && expert_weights.size(0) >= total_tokens && expert_weights.size(1) == K &&
            expert_weights.is_contiguous() && expert_weights.device().device_type == kDLGPU &&
            expert_weights.device().device_id == dev.device_id,
        "expert_weights must be contiguous [>=T, K] on same GPU");
    if constexpr (std::is_same_v<TW, bf16_t>) {
      RuntimeCheck(
          expert_weights.dtype().code == kDLBfloat && expert_weights.dtype().bits == 16,
          "expert_weights dtype mismatch (expected bf16)");
    } else {
      RuntimeCheck(
          expert_weights.dtype().code == kDLFloat && expert_weights.dtype().bits == 32,
          "expert_weights dtype mismatch (expected fp32)");
    }
    const auto weights_begin = reinterpret_cast<uintptr_t>(expert_weights.data_ptr());
    const size_t weights_bytes = static_cast<size_t>(total_tokens) * K * sizeof(TW);
    RuntimeCheck(
        ranges_disjoint(out_begin, out_bytes, weights_begin, weights_bytes), "out must not overlap expert_weights");

    const bf16_t* shared_ptr = nullptr;
    int64_t shared_stride = 0;
    RuntimeCheck(!kHasShared || shared.has_value(), "missing full shared output");
    if (shared.has_value()) {
      const int64_t shared_rows = kHasShared ? total_tokens : local_tokens;
      const auto& sh = shared.value();
      const auto sh_begin = reinterpret_cast<uintptr_t>(sh.data_ptr());
      const size_t sh_bytes = (sh.dim() == 2 && sh.stride(0) >= hidden_size)
                                  ? span_bytes(shared_rows, sh.stride(0), hidden_size, sizeof(bf16_t))
                                  : 0;
      RuntimeCheck(
          sh.dim() == 2 && sh.size(0) >= shared_rows && sh.size(1) == hidden_size && sh.stride(1) == 1 &&
              sh.stride(0) >= hidden_size && (sh.stride(0) % d::kVec) == 0 && sh_begin % 16 == 0 &&
              sh.dtype().code == kDLBfloat && sh.dtype().bits == 16 && sh.device().device_type == kDLGPU &&
              sh.device().device_id == dev.device_id && ranges_disjoint(out_begin, out_bytes, sh_begin, sh_bytes),
          "shared must cover the selected rows with aligned non-overlapping bf16 storage on the same GPU");
      shared_ptr = static_cast<const bf16_t*>(sh.data_ptr());
      shared_stride = sh.stride(0);
    }

    RuntimeCheck(
        peer_ws_ptrs.dim() == 1 && peer_ws_ptrs.size(0) == kWorld && peer_ws_ptrs.is_contiguous() &&
            peer_ws_ptrs.dtype().code == kDLInt && peer_ws_ptrs.dtype().bits == 64 &&
            peer_ws_ptrs.device().device_type == kDLCPU,
        "peer_ws_ptrs must be contiguous CPU int64[kWorld]");
    RuntimeCheck(
        peer_flag_ptrs.dim() == 1 && peer_flag_ptrs.size(0) == kWorld && peer_flag_ptrs.is_contiguous() &&
            peer_flag_ptrs.dtype().code == kDLInt && peer_flag_ptrs.dtype().bits == 64 &&
            peer_flag_ptrs.device().device_type == kDLCPU,
        "peer_flag_ptrs must be contiguous CPU int64[kWorld]");
    TensorMatcher({2})  //
        .with_dtype<int32_t>()
        .with_device(device_sym)
        .verify(epoch_state);

    const uint32_t num_chunks = static_cast<uint32_t>(hidden_size / d::kVec);
    const uint32_t col_blocks = (num_chunks + d::kBlockSize - 1u) / d::kBlockSize;

    auto kernel = d::finalize_cp_rs_v2_kernel<TW, K, kWorld, kHasShared>;
    int max_blocks_per_sm = 0;
    int num_sms = 0;
    RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel, d::kBlockSize, 0));
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev.device_id));
    const uint32_t max_resident = static_cast<uint32_t>(max_blocks_per_sm * num_sms);
    RuntimeCheck(
        flag_stride > 0 && flag_stride <= max_resident,
        "Device resident CTA capacity (",
        max_resident,
        ") below negotiated flag_stride (",
        flag_stride,
        ")");
    const uint32_t max_ctas = static_cast<uint32_t>(flag_stride);
    const uint32_t max_rb = max_ctas / col_blocks;
    RuntimeCheck(max_rb >= 1u, "Insufficient resident CTA capacity for col_blocks=", col_blocks);

    RuntimeCheck(ws_bytes > 0, "ws_bytes must be positive");
    const size_t phase_ws_bytes = (static_cast<size_t>(ws_bytes) / d::kFlagPhases) & ~size_t{255};
    const size_t row_bytes = size_t{kWorld - 1u} * col_blocks * d::kBlockSize * sizeof(d::Pairs);
    const size_t phase_cap = phase_ws_bytes / row_bytes;
    RuntimeCheck(phase_cap > 0, "Symmetric workspace too small for two phases");
    const uint32_t rows = static_cast<uint32_t>(local_tokens);
    // Trim unused blocks first: rounding up to max_rb * rpt may miss a single-tile fit.
    uint32_t rpt = std::min(d::kMaxRpt, (rows + max_rb - 1u) / max_rb);
    uint32_t rb = std::min(max_rb, (rows + rpt - 1u) / rpt);
    if (size_t{rb} * rpt > phase_cap) {
      rb = static_cast<uint32_t>(std::min<size_t>(max_rb, phase_cap));
      rpt = static_cast<uint32_t>(std::min<size_t>(d::kMaxRpt, phase_cap / rb));
    }
    const uint32_t num_ctas = col_blocks * rb;

    d::Params p{};
    p.gemm2_out = static_cast<const bf16_t*>(gemm2_out.data_ptr());
    p.permuted_idx = static_cast<const int32_t*>(permuted_idx.data_ptr());
    p.expert_weights = expert_weights.data_ptr();
    p.shared = shared_ptr;
    p.out = static_cast<bf16_t*>(out.data_ptr());
    const auto* ws_ptrs = static_cast<const int64_t*>(peer_ws_ptrs.data_ptr());
    const auto* fl_ptrs = static_cast<const int64_t*>(peer_flag_ptrs.data_ptr());
    for (uint32_t r = 0; r < kWorld; ++r) {
      RuntimeCheck(ws_ptrs[r] != 0 && fl_ptrs[r] != 0, "Null symmetric peer pointer for rank ", r);
      p.peer_ws[r] = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(ws_ptrs[r]));
      p.peer_flags[r] = reinterpret_cast<d::PeerSignal*>(static_cast<uintptr_t>(fl_ptrs[r]));
    }
    const auto epochs_begin = reinterpret_cast<uintptr_t>(epoch_state.data_ptr());
    const size_t epochs_bytes = 2 * sizeof(uint32_t);
    const auto local_ws_begin = reinterpret_cast<uintptr_t>(p.peer_ws[rank]);
    const auto local_fl_begin = reinterpret_cast<uintptr_t>(p.peer_flags[rank]);
    const size_t local_fl_bytes =
        static_cast<size_t>(d::kFlagPhases) * kWorld * static_cast<size_t>(flag_stride) * sizeof(d::PeerSignal);
    RuntimeCheck(
        ranges_disjoint(out_begin, out_bytes, epochs_begin, epochs_bytes) &&
            ranges_disjoint(out_begin, out_bytes, local_ws_begin, static_cast<size_t>(ws_bytes)) &&
            ranges_disjoint(out_begin, out_bytes, local_fl_begin, local_fl_bytes),
        "out must not overlap workspace-owned buffers");
    p.epoch_state = static_cast<uint32_t*>(epoch_state.data_ptr());
    p.phase_ws_bytes = phase_ws_bytes;
    p.out_stride = out.stride(0);
    p.shared_stride = shared_stride;
    p.gemm2_stride = static_cast<uint64_t>(gemm2_out.stride(0));
    p.local_tokens = static_cast<uint32_t>(local_tokens);
    p.num_chunks = num_chunks;
    p.col_blocks = col_blocks;
    p.row_blocks = rb;
    p.rows_per_tile = rpt;
    p.rank = static_cast<uint32_t>(rank);
    p.flag_stride = static_cast<uint32_t>(flag_stride);
    p.round_routed = round_routed;

    LaunchKernel(num_ctas, d::kBlockSize, dev)(kernel, p);
  }
};

}  // namespace sglang
