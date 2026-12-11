// Copyright © 2025-2026 Apple Inc.

#include <metal_simdgroup>
#include <metal_stdlib>
#if __METAL_VERSION__ >= 410
#include <metal_packed_numeric>
#endif

#include "mlx/backend/metal/kernels/fp4.h"
#include "mlx/backend/metal/kernels/fp8.h"

constant bool align_M [[function_constant(200)]];
constant bool align_N [[function_constant(201)]];
constant bool align_K [[function_constant(202)]];

using namespace metal;

#define MLX_MTL_CONST static constant constexpr const

MLX_MTL_CONST int SIMD_SIZE = 32;
MLX_MTL_CONST int QUAD_SIZE = 4;

template <int wsize = 8, int bits>
inline constexpr short get_pack_factor() {
  return wsize / bits;
}

template <int wsize = 8>
inline constexpr short get_bytes_per_pack() {
  return wsize / 8;
}

template <typename T, int group_size>
static inline T dequantize_scale(uint8_t s) {
  if constexpr (group_size == 16) {
    // Use nv scale
    return T(*(thread fp8_e4m3*)(&s));
  } else {
    return T(*(thread fp8_e8m0*)(&s));
  }
}

template <int bits>
struct Quantize {
  uint8_t operator()(float x) thread {
    if (bits == 8) {
      return fp8_e4m3(x).bits;
    } else {
      return fp4_e2m1(x).bits;
    }
  }
};

template <int bits, typename U = float>
struct Dequantize {
  U operator()(uint8_t x) thread {
    if constexpr (bits == 8) {
      return U(*(thread fp8_e4m3*)(&x));
    } else {
      return U(*(thread fp4_e2m1*)(&x));
    }
  }
};

template <typename U, int bits>
inline void dequantize(uint8_t w, float scale, threadgroup U* w_local) {
  if constexpr (bits == 4) {
    w_local[0] = static_cast<U>(scale * Dequantize<4, float>{}(w));
    w_local[1] = static_cast<U>(scale * Dequantize<4, float>{}(w >> 4));
  } else {
    w_local[0] = static_cast<U>(scale * Dequantize<8, float>{}(w));
  }
}

METAL_FUNC float2 unpack_mxfp8_pair(uint q) {
  const uint magnitude = q & 0x007f007f;
  const uint nan = ((magnitude + 0x00010001) & 0x00800080) << 7;
  const uint sign = (q & 0x00800080) << 8;
  return float2(as_type<half2>((magnitude << 7) | nan | sign)) * 256.0f;
}

METAL_FUNC float4 unpack_mxfp8(uint word) {
#if __METAL_VERSION__ >= 410
  using Packed = packed_metal_fp8_e4m3<4>;
  return unpack<float>(Packed(as_type<Packed::storage_type>(word)));
#else
  const float2 lo = unpack_mxfp8_pair(word & 0x00ff00ff);
  const float2 hi = unpack_mxfp8_pair((word >> 8) & 0x00ff00ff);
  return float4(lo.x, hi.x, lo.y, hi.y);
#endif
}

METAL_FUNC vec<float, 8> unpack_mxfp8(uint2 words) {
#if __METAL_VERSION__ >= 410
  using Packed = packed_metal_fp8_e4m3<8>;
  return unpack<float>(Packed(as_type<Packed::storage_type>(words)));
#else
  return vec<float, 8>(unpack_mxfp8(words.x), unpack_mxfp8(words.y));
#endif
}

METAL_FUNC uint4 mxfp8_qmv_transpose_packs(uint4 words, uint lane) {
  // Exchange the two high lane bits with the two packed-word bits.
  const bool swap8 = (lane & 8) != 0;
  const uint2 from8 = simd_shuffle_xor(swap8 ? words.xz : words.yw, ushort(8));
  const uint2 even = swap8 ? from8 : words.xz;
  const uint2 odd = swap8 ? words.yw : from8;
  const uint2 lo = uint2(even.x, odd.x);
  const uint2 hi = uint2(even.y, odd.y);
  const bool swap16 = (lane & 16) != 0;
  const uint2 from16 = simd_shuffle_xor(swap16 ? lo : hi, ushort(16));
  return uint4(swap16 ? from16 : lo, swap16 ? hi : from16);
}

template <typename T, int Step = 0>
METAL_FUNC float mxfp8_qmv_wide_accumulate(
    uint4 words,
    const thread float4 (&x)[4],
    const device uint8_t* scales,
    uint group,
    float sum) {
  const float4 a = x[Step];
  const float4 decoded = unpack_mxfp8(words[Step]);
  const float scale = dequantize_scale<float, 32>(scales[4 * Step + group]);
  const float product = dot(decoded, a);
  if constexpr (!metal::is_same_v<T, half>) {
    if (scale < 1.0f && !isfinite(product)) {
      sum += dot(decoded, a * scale);
    } else {
      sum += scale * product;
    }
  } else {
    sum += scale * product;
  }
  if constexpr (Step + 1 < 4) {
    return mxfp8_qmv_wide_accumulate<T, Step + 1>(words, x, scales, group, sum);
  }
  return sum;
}

template <typename T, int RN, int Row = 0>
METAL_FUNC void mxfp8_qmv_wide_block(
    const device uint4* w,
    const device uint8_t* scales,
    const thread float4 (&x)[4],
    thread float (&sums)[RN],
    int K,
    uint lane,
    uint group) {
  const uint4 words = mxfp8_qmv_transpose_packs(w[size_t(Row) * (K / 16)], lane);
  sums[Row] = mxfp8_qmv_wide_accumulate<T>(
      words, x, scales + size_t(Row) * (K / 32), group, sums[Row]);
  if constexpr (Row + 1 < RN) {
    mxfp8_qmv_wide_block<T, RN, Row + 1>(w, scales, x, sums, K, lane, group);
  }
}

template <typename T, int RN, int Row = 0>
METAL_FUNC void mxfp8_qmv_wide_store(
    device T* y,
    const thread float (&sums)[RN],
    uint lane) {
  // Restore the original lane order before reducing each row.
  const ushort source = lane / 4 + 8 * (lane % 4);
  const float sum = simd_sum(simd_shuffle(sums[Row], source));
  if (lane == 0) {
    y[Row] = static_cast<T>(sum);
  }
  if constexpr (Row + 1 < RN) {
    mxfp8_qmv_wide_store<T, RN, Row + 1>(y, sums, lane);
  }
}

template <typename T, int RN>
METAL_FUNC void mxfp8_gather_qmv_wide_rows(
    const device uint4* w,
    const device uint8_t* scales,
    const device vec<T, 4>* x,
    device T* y,
    int K,
    uint lane) {
  constexpr int block_k = SIMD_SIZE * 16;
  const uint k_lane = 4 * (lane % 8) + lane / 8;
  float sums[RN] = {};
  for (int k = 0; k < K; k += block_k) {
    const auto a = x + k / 4 + k_lane;
    const float4 inputs[4] = {float4(a[0]),
                             float4(a[SIMD_SIZE]),
                             float4(a[2 * SIMD_SIZE]),
                             float4(a[3 * SIMD_SIZE])};
    mxfp8_qmv_wide_block<T, RN>(
        w + k / 16 + lane, scales + k / 32, inputs, sums, K, lane, k_lane / 8);
  }
  mxfp8_qmv_wide_store<T, RN>(y, sums, lane);
}

template <typename T>
[[kernel]] void mxfp8_gather_qmv_wide(
    const device uint4* weights [[buffer(0)]],
    const device uint8_t* scales [[buffer(1)]],
    const device vec<T, 4>* x [[buffer(2)]],
    const device uint32_t* lhs [[buffer(3)]],
    const device uint32_t* rhs [[buffer(4)]],
    device T* y [[buffer(5)]],
    constant int& K [[buffer(6)]],
    constant int& N [[buffer(7)]],
    constant int& batch_ndims [[buffer(8)]],
    const constant int* batch_shape [[buffer(9)]],
    const constant int64_t* lhs_strides [[buffer(10)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint RN = 4;
  constexpr uint simds = 4;
  const uint first_n = (tid.x * simds + simd_group) * RN;
  if (first_n >= uint(N)) {
    return;
  }
  const uint route = tid.z;
  const int64_t loc = batch_ndims == 1
      ? int64_t(route) * lhs_strides[0]
      : elem_to_loc<int64_t>(route, batch_shape, lhs_strides, batch_ndims);
  const size_t weight_row = size_t(rhs[route]) * N + first_n;
  const auto w = weights + weight_row * (K / 16);
  const auto s = scales + weight_row * (K / 32);
  const auto a = x + size_t(lhs[loc]) * (K / 4);
  const auto out = y + size_t(route) * N + first_n;
  if (first_n + RN <= uint(N)) {
    mxfp8_gather_qmv_wide_rows<T, RN>(w, s, a, out, K, lane);
  } else {
    for (uint n = 0; n < uint(N) - first_n; ++n) {
      mxfp8_gather_qmv_wide_rows<T, 1>(
          w + n * (K / 16), s + n * (K / 32), a, out + n, K, lane);
    }
  }
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size,
    short group_size,
    short bits,
    bool has_global_scale = false>
struct QuantizedBlockLoader {
  MLX_MTL_CONST short pack_factor = get_pack_factor<8, bits>();
  MLX_MTL_CONST short bytes_per_pack = get_bytes_per_pack();
  MLX_MTL_CONST short BCOLS_PACKED = BCOLS / pack_factor;
  MLX_MTL_CONST short n_reads =
      (BCOLS_PACKED * BROWS < tgp_size) ? 1 : (BCOLS_PACKED * BROWS) / tgp_size;

  MLX_MTL_CONST short n_reads_per_scale = (n_reads * pack_factor) <= group_size
      ? n_reads
      : (group_size / pack_factor);
  MLX_MTL_CONST short n_steps_per_read = n_reads / n_reads_per_scale;

  MLX_MTL_CONST short n_groups = BCOLS / group_size;

  const int src_ld;
  const int tile_stride;
  const int group_stride;

  const short thread_idx;
  const short bi;
  const short bj;

  const short group_id;

  threadgroup T* dst;
  const device uint8_t* src;
  const device uint8_t* scales;
  // nvfp4 tensor scale, folded into the group scale as fp_dequantize does.
  // Kept in float: it is ~1e-5, so in fp16 small scales lose most bits.
  float inv_scale_enc = 1.0f;

  QuantizedBlockLoader(
      const device uint8_t* src_,
      const device uint8_t* scales_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      const device float* global_scale = nullptr) thread
      : src_ld(src_ld_),
        tile_stride(
            reduction_dim ? BCOLS_PACKED* bytes_per_pack
                          : BROWS * src_ld * bytes_per_pack / pack_factor),
        group_stride(BROWS* src_ld / group_size),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(n_reads* thread_idx / BCOLS_PACKED),
        bj((n_reads * thread_idx) % BCOLS_PACKED),
        group_id((bj * pack_factor) / group_size),
        dst(dst_ + bi * dst_ld + bj * pack_factor),
        src(src_ + bi * src_ld * bytes_per_pack / pack_factor +
            bj * bytes_per_pack),
        scales(scales_ + bi * src_ld / group_size + group_id) {
    if constexpr (has_global_scale) {
      inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX);
    }
  }

  void load_unsafe() const thread {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) {
      return;
    }

    int k = 0;
    for (int i = 0; i < n_steps_per_read; i++) {
      float scale =
          float(dequantize_scale<T, group_size>(scales[i])) * inv_scale_enc;
      for (int j = 0; j < n_reads_per_scale; j++) {
        dequantize<T, bits>(
            src[k * bytes_per_pack], scale, dst + k * pack_factor);
        k++;
      }
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) {
      return;
    }

    if (bi >= src_tile_dim.y || bj * pack_factor >= src_tile_dim.x) {
      for (int i = 0; i < n_reads * pack_factor; i++) {
        dst[i] = T(0);
      }
      return;
    }

    int k = 0;
    for (int i = 0; i < n_steps_per_read; i++) {
      if ((bj + k) * pack_factor < src_tile_dim.x) {
        float scale =
            float(dequantize_scale<T, group_size>(scales[i])) * inv_scale_enc;
        for (int j = 0; j < n_reads_per_scale; j++, k++) {
          dequantize<T, bits>(
              src[k * bytes_per_pack], scale, dst + k * pack_factor);
        }
      } else {
        for (int j = 0; j < n_reads_per_scale * pack_factor; j++) {
          dst[k * pack_factor + j] = T(0);
        }
        k += n_reads_per_scale;
      }
    }
  }

  void load_mxfp8(int dst_offset = 0) const thread {
    static_assert(
        bits == 8 && group_size == 32 && n_reads == group_size,
        "Each thread loads one MXFP8 group");
    const float scale = float(dequantize_scale<T, group_size>(*scales));
    const auto words = (const device packed_uint2*)src;
    auto vals = (threadgroup vec<T, 8>*)(dst + dst_offset);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_reads / 8; i++) {
      vals[i] = vec<T, 8>(unpack_mxfp8(uint2(words[i])) * scale);
    }
  }

  void load_mxfp8_safe(short2 src_tile_dim) const thread {
    if (bi < src_tile_dim.y && bj < src_tile_dim.x) {
      load_mxfp8();
    } else {
      auto vals = (threadgroup vec<T, 4>*)dst;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < n_reads / 4; i++) {
        vals[i] = vec<T, 4>(T(0));
      }
    }
  }

  void next() thread {
    src += tile_stride;
    if (reduction_dim == 1) {
      scales += n_groups;
    } else {
      scales += group_stride;
    }
  }
};

using namespace mlx::steel;

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool aligned_N,
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2,
    typename Wtype = bfloat,
    typename U = T>
METAL_FUNC void fp_qmm_t_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device T* x,
    device U* y,
    threadgroup Wtype* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& K_eff,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  (void)lid;

  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack();

  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));

  // Instantiate Loader
  using loader_w_t = QuantizedBlockLoader<
      Wtype,
      BN,
      BK,
      BK_padded,
      1,
      WM * WN * SIMD_SIZE,
      group_size,
      bits,
      has_global_scale>;

  // Set the block
  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;

  auto wl = (const device uint8_t*)w;

  x += y_row * static_cast<int64_t>(K);
  wl += y_col * K_w;
  scales += y_col * K_g;
  y += y_row * static_cast<int64_t>(N) + y_col;

  // Make the weight loader
  loader_w_t loader_w(wl, scales, K, Ws, simd_gid, simd_lid, global_scale);

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  const short tm = SM * (simd_gid / WN);
  const short tn = SN * (simd_gid % WN);

  constexpr bool transpose_a = false;
  constexpr bool transpose_b = true;

  const short sgp_sm = min(int(SM), M - (y_row + tm));
  const bool is_unaligned_sm = (sgp_sm != SM);

  const short sgp_sn = aligned_N ? SN : min(int(SN), N - (y_col + tn));

  const short tgp_bn = aligned_N ? BN : min(BN, int(N - (y_col)));
  const bool is_unaligned_bn = aligned_N ? false : (tgp_bn != BN);

  using AccumType = float;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  x += tm * K;

  dispatch_bool(!is_unaligned_sm, [&](auto kAlignedM) {
    dispatch_bool(aligned_N || !is_unaligned_bn, [&](auto kAlignedN) {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (kAlignedN.value) {
          loader_w.load_unsafe();
        } else {
          loader_w.load_safe(short2(BK, tgp_bn));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < BK; kk1 += SK) {
          NAXTile<T, TM, TK> Atile;
          NAXTile<Wtype, TN, TK> Btile;

          volatile int compiler_barrier;

          if constexpr (kAlignedM.value) {
            Atile.load(x + kk1, K);
          } else {
            Atile.load_safe(x + kk1, K, short2(SK, sgp_sm));
          }

          Btile.template load<Wtype, BK_padded, 1>(Ws + tn * BK_padded + kk1);

          tile_matmad_nax(
              Dtile,
              Atile,
              metal::bool_constant<transpose_a>{},
              Btile,
              metal::bool_constant<transpose_b>{});

          (void)compiler_barrier;
        }

        x += BK;
        loader_w.next();
      }

      // Store results to device memory
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if constexpr (kAlignedM.value && kAlignedN.value) {
        Dtile.store(y + tm * N + tn, N);
      } else if (kAlignedM.value && sgp_sn == SN) {
        Dtile.store(y + tm * N + tn, N);
      } else {
        Dtile.store_safe(y + tm * N + tn, N, short2(sgp_sn, sgp_sm));
      }
    });
  });
}

template <typename Wtype, int group_size, int bits>
METAL_FUNC vec<Wtype, 4> dequantize_fp_x4(uint q, uint8_t s) {
  half2 a;
  half2 b;
  if constexpr (bits == 4) {
    const uint lo = (q & 0x000f) | ((q & 0x00f0) << 12);
    const uint hi = ((q >> 8) & 0x000f) | ((q & 0xf000) << 4);
    a = as_type<half2>(((lo & 0x00070007) << 9) | ((lo & 0x00080008) << 12));
    b = as_type<half2>(((hi & 0x00070007) << 9) | ((hi & 0x00080008) << 12));
  } else {
    const uint lo = (q & 0x000000ff) | ((q & 0x0000ff00) << 8);
    const uint hi = ((q >> 16) & 0x000000ff) | ((q >> 8) & 0x00ff0000);
    a = as_type<half2>(((lo & 0x00800080) << 8) | ((lo & 0x007f007f) << 7));
    b = as_type<half2>(((hi & 0x00800080) << 8) | ((hi & 0x007f007f) << 7));
  }
  if constexpr (group_size == 16) {
    const half scale = dequantize_scale<half, group_size>(s);
    a = (a * half2(16384.0h)) * scale;
    b = (b * half2(16384.0h)) * scale;
    return vec<Wtype, 4>(Wtype(a.x), Wtype(a.y), Wtype(b.x), Wtype(b.y));
  } else {
    const float scale = dequantize_scale<float, group_size>(s) *
        (bits == 4 ? 16384.0f : 256.0f);
    return vec<Wtype, 4>(
        Wtype(float(a.x) * scale),
        Wtype(float(a.y) * scale),
        Wtype(float(b.x) * scale),
        Wtype(float(b.y) * scale));
  }
}

// QuantizedBlockLoader's thread mapping split into two steps: fetch() reads the
// packed words and scales for one BK step into registers, store() dequantizes
// them into threadgroup memory.
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short tgp_size,
    short group_size,
    short bits>
struct FpQuantizedBlockLoaderStaged {
  MLX_MTL_CONST short pack_factor = get_pack_factor<8, bits>();
  MLX_MTL_CONST short BCOLS_PACKED = BCOLS / pack_factor;
  MLX_MTL_CONST short n_reads = (BCOLS_PACKED * BROWS) / tgp_size;
  MLX_MTL_CONST short n_words = n_reads / 4;
  MLX_MTL_CONST short n_vals = n_reads * pack_factor;
  MLX_MTL_CONST short n_scales = (n_vals + group_size - 1) / group_size;

  static_assert(
      BCOLS_PACKED * BROWS >= tgp_size && n_words * 4 == n_reads,
      "Every thread loads whole words");
  static_assert(
      n_vals <= BCOLS && n_vals % 8 == 0 &&
          (n_vals % group_size == 0 || group_size % n_vals == 0),
      "A thread's values must lie in one row and whole groups");

  const short thread_idx;
  const short bi;
  const short bj;
  const device uint8_t* src;
  const device uint8_t* scales;
  uint32_t raw[n_words];
  uint8_t s[n_scales];

  FpQuantizedBlockLoaderStaged(
      const device uint8_t* src_,
      const device uint8_t* scales_,
      const int src_ld,
      ushort simd_group_id,
      ushort simd_lane_id) thread
      : thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(n_reads* thread_idx / BCOLS_PACKED),
        bj((n_reads * thread_idx) % BCOLS_PACKED),
        src(src_ + bi * src_ld / pack_factor + bj),
        scales(scales_ + bi * src_ld / group_size) {}

  // k: first column of the step
  void fetch(const int k) thread {
    auto p = (const device uint32_t*)(src + k / pack_factor);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_words; i++) {
      raw[i] = p[i];
    }
    const int g = (k + bj * pack_factor) / group_size;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_scales; i++) {
      s[i] = scales[g + i];
    }
  }

  // Dequantize 4 values at a time, then write 8 values per store
  void store(threadgroup T* dst) const thread {
    if constexpr (group_size == 32 && bits == 8) {
      auto vals = (threadgroup vec<T, 8>*)(dst + bi * dst_ld + bj);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < n_vals; i += 8) {
        const uint2 words = uint2(raw[i / 4], raw[i / 4 + 1]);
        const float scale =
            dequantize_scale<float, group_size>(s[i / group_size]);
        vals[i / 8] = vec<T, 8>(unpack_mxfp8(words) * scale);
      }
      return;
    }
    constexpr short vals_per_word = 4 * pack_factor;
    T v[n_vals];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_vals; i += 4) {
      const uint q = raw[i / vals_per_word] >> (bits * (i % vals_per_word));
      const vec<T, 4> d =
          dequantize_fp_x4<T, group_size, bits>(q, s[i / group_size]);
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 4; j++) {
        v[i + j] = d[j];
      }
    }
    dst += bi * dst_ld + bj * pack_factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_vals; i += 8) {
      *(threadgroup vec<T, 8>*)(dst + i) = *(thread vec<T, 8>*)(v + i);
    }
  }
};

// Each simdgroup computes SM rows and prefetches the next activation tile.
// Weights use two threadgroup buffers with one barrier between K steps.
template <
    typename T,
    int group_size,
    int bits,
    typename Wtype,
    typename U = T,
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int SM = 16>
METAL_FUNC void fp_qmm_t_nax_staged_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device T* x,
    device U* y,
    threadgroup Wtype* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const int k_end,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(BK == 64 && (BN == 32 || BN == 64), "Whole K and column tiles");
  static_assert(SM > 0 && SM % 16 == 0 && BM % SM == 0, "Whole row fragments");
  static_assert(
      sizeof(T) == 2 && sizeof(Wtype) == 2,
      "Two tiles fit threadgroup memory for 16-bit types");

  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));
  constexpr int tile_size = BN * BK_padded;

  using loader_w_t = FpQuantizedBlockLoaderStaged<
      Wtype,
      BN,
      BK,
      BK_padded,
      (BM / SM) * SIMD_SIZE,
      group_size,
      bits>;
  using a_frag_t = typename BaseNAXFrag::template dtype_frag_t<T>;
  using b_frag_t = typename BaseNAXFrag::template dtype_frag_t<Wtype>;

  const int K_w = K / pack_factor;
  const int K_g = K / group_size;
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;

  loader_w_t loader_w(
      (const device uint8_t*)w + y_col * K_w,
      scales + y_col * K_g,
      K,
      simd_gid,
      simd_lid);

  // This simdgroup's rows and the two rows each thread holds in a fragment
  const int tile_rows = min(BM, M - y_row);
  constexpr int TM = SM / 16;
  const int sm = SM * int(simd_gid);
  const int rows = min(SM, tile_rows - sm);
  const short2 sc = BaseNAXFrag::get_coord();
  const device T* x0[TM];
  const device T* x1[TM];
  STEEL_PRAGMA_UNROLL
  for (short m = 0; m < TM; m++) {
    const int r0 = min(sm + m * 16 + int(sc.y), tile_rows - 1);
    const int r1 = min(sm + m * 16 + int(sc.y) + 8, tile_rows - 1);
    x0[m] = x + (y_row + r0) * static_cast<int64_t>(K) + sc.x;
    x1[m] = x + (y_row + r1) * static_cast<int64_t>(K) + sc.x;
  }

  NAXTile<float, TM, BN / 16> Dtile;
  Dtile.clear();
  vec<T, 4> a_cur[BK / 16][TM][2];
  vec<T, 4> a_next[BK / 16][TM][2];

  loader_w.fetch(0);
  loader_w.store(Ws);
  if (rows > 0) {
    STEEL_PRAGMA_UNROLL
    for (short s = 0; s < BK / 16; s++) {
      STEEL_PRAGMA_UNROLL
      for (short m = 0; m < TM; m++) {
        a_cur[s][m][0] = *(const device vec<T, 4>*)(x0[m] + s * 16);
        a_cur[s][m][1] = *(const device vec<T, 4>*)(x1[m] + s * 16);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0, it = 0; k < k_end; k += BK, it++) {
    const bool more = k + BK < k_end;
    if (more) {
      loader_w.fetch(k + BK);
    }
    if (rows > 0) {
      const int kn = more ? k + BK : k;
      STEEL_PRAGMA_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        STEEL_PRAGMA_UNROLL
        for (short m = 0; m < TM; m++) {
          a_next[s][m][0] = *(const device vec<T, 4>*)(x0[m] + kn + s * 16);
          a_next[s][m][1] = *(const device vec<T, 4>*)(x1[m] + kn + s * 16);
        }
      }
      const threadgroup Wtype* ws =
          Ws + (it & 1) * tile_size + sc.y * BK_padded + sc.x;
      STEEL_PRAGMA_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < BN / 16; j += 2) {
          const threadgroup Wtype* p0 = ws + (j * 16) * BK_padded + s * 16;
          const threadgroup Wtype* p1 = p0 + 16 * BK_padded;
          b_frag_t b0;
          b_frag_t b1;
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const vec<Wtype, 4> u0 =
                *(const threadgroup vec<Wtype, 4>*)(p0 + h * 8 * BK_padded);
            const vec<Wtype, 4> u1 =
                *(const threadgroup vec<Wtype, 4>*)(p1 + h * 8 * BK_padded);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              b0[h * 4 + c] = u0[c];
              b1[h * 4 + c] = u1[c];
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short m = 0; m < TM; m++) {
            a_frag_t a;
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              a[c] = a_cur[s][m][0][c];
              a[4 + c] = a_cur[s][m][1][c];
            }
            BaseNAXFrag::mma(
                Dtile.frag_at(m, j),
                Dtile.frag_at(m, j + 1),
                a,
                metal::bool_constant<false>{},
                b0,
                b1,
                metal::bool_constant<true>{});
          }
        }
      }
      STEEL_PRAGMA_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        STEEL_PRAGMA_UNROLL
        for (short m = 0; m < TM; m++) {
          a_cur[s][m][0] = a_next[s][m][0];
          a_cur[s][m][1] = a_next[s][m][1];
        }
      }
    }
    if (more) {
      loader_w.store(Ws + ((it + 1) & 1) * tile_size);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (rows <= 0) {
    return;
  }
  y += (y_row + sm) * static_cast<int64_t>(N) + y_col;
  if (rows == SM) {
    Dtile.store(y, N);
  } else {
    Dtile.store_safe(y, N, short2(BN, rows));
  }
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale = false,
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2,
    typename Wtype = bfloat>
METAL_FUNC void fp_qmm_n_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  (void)lid;
  (void)M;

  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack();

  constexpr int BN_padded = (BN + 16 / sizeof(T));

  using loader_w_t = QuantizedBlockLoader<
      T,
      BK,
      BN,
      BN_padded,
      0,
      WM * WN * SIMD_SIZE,
      group_size,
      bits,
      has_global_scale>;

  // Set the block
  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;

  auto wl = (const device uint8_t*)w;

  x += y_row * static_cast<int64_t>(K);
  wl += y_col * K_w;
  scales += y_col * K_g;
  y += y_row * static_cast<int64_t>(N) + y_col;

  // Make the x loader and mma operation
  // const short num_els = min(BM, M - y_row);
  // const short num_outs = min(BN, N - y_col);
  loader_w_t loader_w(wl, scales, K, Ws, simd_gid, simd_lid, global_scale);

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  const short tm = SM * (simd_gid / WN);
  const short tn = SN * (simd_gid % WN);

  const short ldb_tgp = BN_padded;

  constexpr bool transpose_a = false;
  constexpr bool transpose_b = false;

  using AccumType = float;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  x += tm * K;

  for (int k = 0; k < K; k += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    loader_w.load_unsafe();
    threadgroup_barrier(mem_flags::mem_threadgroup);

    STEEL_PRAGMA_NO_UNROLL
    for (int kk1 = 0; kk1 < BK; kk1 += SK) {
      NAXTile<T, TM, TK> Atile;
      NAXTile<Wtype, TK, TN> Btile;

      volatile int compiler_barrier;

      Atile.load(x + kk1, K);
      Btile.template load<T, BN_padded, 1>(Ws + tn + kk1 * ldb_tgp);

      tile_matmad_nax(
          Dtile,
          Atile,
          metal::bool_constant<transpose_a>{},
          Btile,
          metal::bool_constant<transpose_b>{});

      (void)compiler_barrier;
    }

    x += BK;
    loader_w.next();
  }

  // Store results to device memory
  threadgroup_barrier(mem_flags::mem_threadgroup);

  Dtile.store(y + tm * N + tn, N);
}

template <typename T, typename S>
METAL_FUNC void adjust_matrix_offsets(
    const device T*& x,
    const device uint32_t*& w,
    const device S*& scales,
    device T*& y,
    int output_stride,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]]) {
  // Set the input/output matrices
  uint32_t x_idx = tid.z;
  uint32_t w_idx = tid.z;
  if (x_batch_ndims == 1) {
    x += x_idx * x_strides[0];
  } else {
    x += elem_to_loc(x_idx, x_shape, x_strides, x_batch_ndims);
  }
  if (w_batch_ndims == 1) {
    w += w_idx * w_strides[0];
    scales += w_idx * s_strides[0];
  } else {
    ulong2 idx = elem_to_loc_broadcast(
        w_idx, w_shape, w_strides, s_strides, w_batch_ndims);
    w += idx.x;
    scales += idx.y;
  }
  y += tid.z * output_stride;
}

template <bool has_global_scale, typename T, typename S>
METAL_FUNC void adjust_matrix_offsets(
    const device T*& x,
    const device uint32_t*& w,
    const device S*& scales,
    const device float*& global_scale,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T*& y,
    int output_stride,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]]) {
  // Set the input/output matrices
  uint32_t x_idx;
  uint32_t w_idx;
  if (batch_ndims == 1) {
    x_idx = lhs_indices[tid.z * lhs_strides[0]];
    w_idx = rhs_indices[tid.z * rhs_strides[0]];
  } else {
    ulong2 idx = elem_to_loc_broadcast(
        tid.z, batch_shape, lhs_strides, rhs_strides, batch_ndims);
    x_idx = lhs_indices[idx.x];
    w_idx = rhs_indices[idx.y];
  }
  if (x_batch_ndims == 1) {
    x += x_idx * x_strides[0];
  } else {
    x += elem_to_loc(x_idx, x_shape, x_strides, x_batch_ndims);
  }
  if (w_batch_ndims == 1) {
    w += w_idx * w_strides[0];
    scales += w_idx * s_strides[0];
  } else {
    ulong2 idx = elem_to_loc_broadcast(
        w_idx, w_shape, w_strides, s_strides, w_batch_ndims);
    w += idx.x;
    scales += idx.y;
  }
  // One global scale per expert, contiguous over the batch dims of w.
  if constexpr (has_global_scale) {
    global_scale += w_idx;
  }
  y += tid.z * output_stride;
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool aligned_N,
    bool batched,
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2,
    typename Wtype = bfloat>
[[kernel]] void fp_qmm_t_nax(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));

  // WN == 1 selects the staged impl
  threadgroup Wtype Ws[(WN == 1 ? 2 : 1) * BN * BK_padded];

  if (batched) {
    adjust_matrix_offsets(
        x,
        w,
        scales,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        tid);
  }
  if constexpr (WN == 1) {
    static_assert(aligned_N && !has_global_scale, "Staged impl");
    fp_qmm_t_nax_staged_impl<
        T,
        group_size,
        bits,
        Wtype,
        T,
        BM,
        BK,
        BN,
        BM / WM>(w, scales, x, y, Ws, K, N, M, K, tid, simd_gid, simd_lid);
  } else {
    fp_qmm_t_impl<
        T,
        group_size,
        bits,
        has_global_scale,
        aligned_N,
        BM,
        BK,
        BN,
        WM,
        WN,
        Wtype>(
        w,
        scales,
        global_scale,
        x,
        y,
        Ws,
        K,
        N,
        M,
        K,
        tid,
        lid,
        simd_gid,
        simd_lid);
  }
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale, // unimplemented
    bool aligned_N,
    bool batched, // unused
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2,
    typename Wtype = bfloat>
[[kernel]] void fp_qmm_t_nax_splitk(
    const device uint32_t* w [[buffer(0)]],
    const device uint8_t* scales [[buffer(1)]],
    const device T* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    const constant int& k_partition_size [[buffer(8)]],
    const constant int& split_k_partition_stride [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));
  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack();

  threadgroup Wtype Ws[(WN == 1 ? 2 : 1) * BN * BK_padded];

  const int k_start = tid.z * k_partition_size;
  x += k_start;
  auto wl = (const device uint8_t*)w;
  wl += k_start * bytes_per_pack / pack_factor;
  scales += k_start / group_size;
  y += tid.z * static_cast<int64_t>(split_k_partition_stride);

  if constexpr (WN == 1) {
    static_assert(aligned_N, "Staged impl");
    fp_qmm_t_nax_staged_impl<
        T,
        group_size,
        bits,
        Wtype,
        float,
        BM,
        BK,
        BN,
        BM / WM>(
        (const device uint32_t*)wl,
        scales,
        x,
        y,
        Ws,
        K,
        N,
        M,
        k_partition_size,
        tid,
        simd_gid,
        simd_lid);
  } else {
    fp_qmm_t_impl<
        T,
        group_size,
        bits,
        false,
        aligned_N,
        BM,
        BK,
        BN,
        WM,
        WN,
        Wtype,
        float>(
        (const device uint32_t*)wl,
        scales,
        nullptr,
        x,
        y,
        Ws,
        K,
        N,
        M,
        k_partition_size,
        tid,
        lid,
        simd_gid,
        simd_lid);
  }
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale, // unimplemented
    bool aligned_N, // unused
    bool batched,
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2,
    typename Wtype = bfloat>
[[kernel]] void fp_qmm_n_nax(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];

  if (batched) {
    adjust_matrix_offsets(
        x,
        w,
        scales,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        tid);
  }

  fp_qmm_n_impl<T, group_size, bits, false, BM, BK, BN, WM, WN, Wtype>(
      w, scales, nullptr, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool aligned_N,
    bool batched, // unused
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2,
    typename Wtype = bfloat>
[[kernel]] void fp_gather_qmm_t_nax(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device T* x,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));

  threadgroup Wtype Ws[BN * BK_padded];

  adjust_matrix_offsets<has_global_scale>(
      x,
      w,
      scales,
      global_scale,
      lhs_indices,
      rhs_indices,
      y,
      M * N,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      tid);
  fp_qmm_t_impl<
      T,
      group_size,
      bits,
      has_global_scale,
      aligned_N,
      BM,
      BK,
      BN,
      WM,
      WN,
      Wtype>(
      w,
      scales,
      global_scale,
      x,
      y,
      Ws,
      K,
      N,
      M,
      K,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale, // unimplemented
    bool aligned_N, // unused
    bool batched, // unused
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2,
    typename Wtype = bfloat>
[[kernel]] void fp_gather_qmm_n_nax(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device T* x,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];

  adjust_matrix_offsets<has_global_scale>(
      x,
      w,
      scales,
      global_scale,
      lhs_indices,
      rhs_indices,
      y,
      M * N,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      tid);
  fp_qmm_n_impl<T, group_size, bits, false, BM, BK, BN, WM, WN, Wtype>(
      w, scales, nullptr, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale, // unimplemented
    bool transpose,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    typename Wtype = bfloat>
[[kernel]] void fp_gather_qmm_rhs_nax(
    const device T* x,
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device int32_t* offsets,
    device T* y,
    const constant int& M,
    const constant int& N,
    const constant int& K,
    const constant int& num_groups,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]]) {
  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack();
  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));
  constexpr int BN_padded = (BN + 16 / sizeof(Wtype));

  using loader_w_t = QuantizedBlockLoader<
      Wtype,
      transpose ? BN : BK,
      transpose ? BK : BN,
      transpose ? BK_padded : BN_padded,
      transpose,
      WM * WN * SIMD_SIZE,
      group_size,
      bits,
      has_global_scale>;

  threadgroup Wtype Ws[transpose ? BN * BK_padded : BK * BN_padded];

  // Compute the block
  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int N_w = N * bytes_per_pack / pack_factor;
  const int N_g = N / group_size;
  const int K_it = K / BK;
  const size_t stride_w = transpose ? N * K_w : K * N_w;
  const size_t stride_s = transpose ? N * K_g : K * N_g;
  int y_row;
  int group;
  short tgp_bm;
  if (!schedule_row_tile<BM>(
          offsets, num_groups, M, tid.y, simd_lane_id, y_row, group, tgp_bm)) {
    return;
  }
  const int y_col = tid.x * BN;
  const size_t y_row_long = size_t(y_row);
  const size_t y_col_long = size_t(y_col);

  // Prepare threadgroup bounds
  const short tgp_bn = align_N ? BN : short(min(BN, N - y_col));

  // Calculate the final tiles in the case that K is not aligned
  const int k_remain = K - K_it * BK;
  const short2 tile_w =
      transpose ? short2(k_remain, tgp_bn) : short2(tgp_bn, k_remain);

  // Move x and output to the correct block
  auto wl = (const device uint8_t*)w;
  x += y_row_long * K;
  y += y_row_long * N + y_col_long;
  wl += transpose ? y_col_long * K_w : y_col * bytes_per_pack / pack_factor;
  scales += transpose ? y_col_long * K_g : y_col / group_size;

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  const short tm = SM * (simd_group_id / WN);
  const short tn = SN * (simd_group_id % WN);

  const short sgp_sm = short(clamp(int(tgp_bm) - tm, 0, int(SM)));
  const short sgp_sn = align_N ? SN : min(int(SN), max(0, (N - (y_col + tn))));

  const bool rows_in_bounds = y_row + tm + SM <= M;
  const bool is_unaligned_bn = align_N ? false : (tgp_bn != BN);

  constexpr short BR = transpose ? TN : TK;
  constexpr short BC = transpose ? TK : TN;

  using AccumType = float;

  const bool sg_active = sgp_sm > 0;
  constexpr bool mxfp8 =
      transpose && group_size == 32 && bits == 8 && !has_global_scale;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  const device T* xn = x + tm * K;

  // Prepare threadgroup loading operations
  thread loader_w_t loader_w(
      wl + group * stride_w,
      scales + group * stride_s,
      transpose ? K : N,
      Ws,
      simd_group_id,
      simd_lane_id,
      global_scale + group);

  dispatch_bool(rows_in_bounds, [&](auto kAlignedM) {
    dispatch_bool(align_N || !is_unaligned_bn, [&](auto kAlignedN) {
      for (int k = 0; k < K_it; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (mxfp8 && kAlignedN.value) {
          loader_w.load_mxfp8();
        } else if constexpr (mxfp8) {
          loader_w.load_mxfp8_safe(short2(BK, tgp_bn));
        } else if constexpr (kAlignedN.value) {
          loader_w.load_unsafe();
        } else {
          loader_w.load_safe(
              transpose ? short2(BK, tgp_bn) : short2(tgp_bn, BK));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
          STEEL_PRAGMA_NO_UNROLL
          for (int kk1 = 0; kk1 < BK; kk1 += SK) {
            NAXTile<T, TM, TK> Atile;
            NAXTile<Wtype, BR, BC> Btile;

            volatile int compiler_barrier;

            if constexpr (kAlignedM.value) {
              Atile.load(xn + kk1, K);
            } else {
              Atile.load_safe(xn + kk1, K, short2(SK, sgp_sm));
            }

            if constexpr (transpose) {
              Btile.template load<Wtype, BK_padded, 1>(
                  Ws + tn * BK_padded + kk1);
            } else {
              Btile.template load<Wtype, BN_padded, 1>(
                  Ws + tn + kk1 * BN_padded);
            }

            tile_matmad_nax(
                Dtile,
                Atile,
                metal::bool_constant<false>{},
                Btile,
                metal::bool_constant<transpose>{});

            (void)compiler_barrier;
          }
        }

        xn += BK;
        loader_w.next();
      }

      if (!align_K) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (mxfp8) {
          loader_w.load_mxfp8_safe(tile_w);
        } else {
          loader_w.load_safe(tile_w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < k_remain; kk1 += SK) {
          if (sg_active) {
            NAXTile<T, TM, TK> Atile;
            NAXTile<Wtype, BR, BC> Btile;

            volatile int compiler_barrier;

            const short psk = min(int(SK), max(0, (k_remain - kk1)));
            Atile.load_safe(xn + kk1, K, short2(psk, sgp_sm));

            if constexpr (transpose) {
              Btile.template load<Wtype, BK_padded, 1>(
                  Ws + tn * BK_padded + kk1);
            } else {
              Btile.template load<Wtype, BN_padded, 1>(
                  Ws + tn + kk1 * BN_padded);
            }

            tile_matmad_nax(
                Dtile,
                Atile,
                metal::bool_constant<false>{},
                Btile,
                metal::bool_constant<transpose>{});

            (void)compiler_barrier;
          }
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Store results to device memory
      if constexpr (kAlignedN.value) {
        if (sgp_sm == SM) {
          Dtile.store(y + tm * N + tn, N);
        } else {
          Dtile.store_slice(
              y + tm * N + tn, N, short2(0, 0), short2(SN, sgp_sm));
        }
      } else {
        Dtile.store_slice(
            y + tm * N + tn, N, short2(0, 0), short2(sgp_sn, sgp_sm));
      }
    });
  });
}

METAL_FUNC int fp_gather_qmm_rhs_start(
    const device uint32_t* indices, int M, uint expert) {
  int lo = 0;
  int hi = M;
  while (lo < hi) {
    const int mid = lo + (hi - lo) / 2;
    if (indices[mid] < expert) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

template <int BM>
[[kernel]] void fp_gather_qmm_rhs_tiles(
    const device uint32_t* indices [[buffer(0)]],
    device int4* tiles [[buffer(1)]],
    const constant int& M [[buffer(2)]],
    const constant int& E [[buffer(3)]],
    const constant int& grid_rows [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int threads = 256;
  constexpr int simdgroups = threads / SIMD_SIZE;
  threadgroup int starts[threads + 1];
  threadgroup int counts[simdgroups];

  int total = 0;
  for (uint base = 0; base < uint(E); base += threads) {
    const uint expert = base + lid;
    const int start = expert < uint(E)
        ? fp_gather_qmm_rhs_start(indices, M, expert)
        : M;
    starts[lid] = start;
    if (lid == threads - 1) {
      starts[threads] = expert + 1 < uint(E)
          ? fp_gather_qmm_rhs_start(indices, M, expert + 1)
          : M;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int end = starts[lid + 1];
    const int rows = end - start;
    const int n = rows == 0 ? 0 : 1 + (rows - 1) / BM;
    const int prefix = simd_prefix_inclusive_sum(n);
    if (simd_lid == SIMD_SIZE - 1) {
      counts[simd_gid] = prefix;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int first = total + prefix - n;
    STEEL_PRAGMA_UNROLL
    for (int sg = 0; sg < simdgroups; ++sg) {
      const int count = counts[sg];
      first += sg < int(simd_gid) ? count : 0;
      total += count;
    }
    for (int i = 0; i < n; ++i) {
      const int row = start + i * BM;
      tiles[first + i] = int4(row, min(BM, end - row), expert, 0);
    }
  }
  for (int i = total + int(lid); i < grid_rows; i += threads) {
    tiles[i] = int4(-1, 0, 0, 0);
  }
}

MLX_MTL_CONST int FP_GATHER_BK = 64;
MLX_MTL_CONST int FP_GATHER_STRIDE = FP_GATHER_BK + 8;
MLX_MTL_CONST int FP_GATHER_WEIGHT_TILE = 64 * FP_GATHER_STRIDE;

METAL_FUNC uint2 fp_gather_qmm_rhs_swizzle(uint2 tid, int swizzle_log) {
  const uint mask = (1u << swizzle_log) - 1;
  return uint2(tid.x >> swizzle_log, (tid.y << swizzle_log) + (tid.x & mask));
}

struct FpGatherActivation {
  uint4 k0;
  uint4 k1;
  uint4 k2;
  uint4 k3;
};

struct FpGatherPackedWeights {
  uint4 w0;
  uint4 w1;
  float scale;
};

template <bool AlignedN>
struct FpGatherRhs {
  const device uint8_t* data;
  const device uint8_t* scales;
  const int group_k;
  const int dst;
  const bool valid;

  FpGatherRhs(
      const device uint8_t* data,
      const device uint8_t* scales,
      int K,
      int lane,
      int cols,
      int write_col = 0) thread
      : data(
            data + int64_t(AlignedN ? lane / 2 : min(lane / 2, cols - 1)) * K +
            (lane % 2) * 32),
        scales(
            scales +
            int64_t(AlignedN ? lane / 2 : min(lane / 2, cols - 1)) * (K / 32) +
            lane % 2),
        group_k((lane % 2) * 32),
        dst((write_col + lane / 2) * FP_GATHER_STRIDE + group_k),
        valid(AlignedN || lane / 2 < cols) {}

  __attribute__((always_inline)) FpGatherPackedWeights
  fetch(int k, int remaining) const thread {
    if (!valid || group_k >= remaining) {
      return {uint4(0), uint4(0), 1.0f};
    }
    const auto p = (const device uint4*)(data + k);
    return {p[0], p[1], dequantize_scale<float, 32>(scales[k / 32])};
  }

  __attribute__((always_inline)) void store(
      threadgroup bfloat* ws,
      FpGatherPackedWeights w) const thread {
    auto out = (threadgroup vec<bfloat, 8>*)(ws + dst);
    out[0] = vec<bfloat, 8>(unpack_mxfp8(w.w0.xy) * w.scale);
    out[1] = vec<bfloat, 8>(unpack_mxfp8(w.w0.zw) * w.scale);
    out[2] = vec<bfloat, 8>(unpack_mxfp8(w.w1.xy) * w.scale);
    out[3] = vec<bfloat, 8>(unpack_mxfp8(w.w1.zw) * w.scale);
  }
};

struct FpGatherLhs {
  const device uint2* lo;
  const device uint2* hi;

  __attribute__((always_inline)) void
  fetch(thread FpGatherActivation& dst, int k, int remaining) const thread {
    // Every nonempty stage has at least one 32-value group.
    const int offset = k / 4;
    dst.k0 = uint4(lo[offset], hi[offset]);
    dst.k1 = uint4(lo[offset + 4], hi[offset + 4]);
    dst.k2 = remaining > 32 ? uint4(lo[offset + 8], hi[offset + 8]) : uint4(0);
    dst.k3 =
        remaining > 32 ? uint4(lo[offset + 12], hi[offset + 12]) : uint4(0);
  }
};

template <typename T, bool GatherLHS>
__attribute__((always_inline)) METAL_FUNC FpGatherLhs fp_gather_qmm_rhs_lhs(
    const device T* x,
    const device uint32_t* lhs_indices,
    int4 tile,
    int row,
    int K) {
  const short2 sc = BaseNAXFrag::get_coord();
  int64_t r0 = tile.x + min(row + int(sc.y), tile.y - 1);
  int64_t r1 = tile.x + min(row + int(sc.y) + 8, tile.y - 1);
  // Resolve these two lane rows once, before the K loop.
  if constexpr (GatherLHS) {
    r0 = lhs_indices[r0];
    r1 = lhs_indices[r1];
  }
  return {
      (const device uint2*)(x + r0 * K + sc.x),
      (const device uint2*)(x + r1 * K + sc.x)};
}

METAL_FUNC vec<bfloat, 8> fp_gather_qmm_rhs_frag(const threadgroup bfloat* ws) {
  const auto lo = *(const threadgroup uint2*)ws;
  const auto hi = *(const threadgroup uint2*)(ws + 8 * FP_GATHER_STRIDE);
  return as_type<vec<bfloat, 8>>(uint4(lo, hi));
}

template <int Stage, typename T, bool AlignedN, typename MMA>
__attribute__((always_inline)) METAL_FUNC void fp_gather_qmm_rhs_step(
    const thread FpGatherLhs& lhs,
    const thread FpGatherActivation& cur,
    thread FpGatherActivation& next,
    const thread FpGatherRhs<AlignedN>& weights,
    threadgroup bfloat* Ws,
    int read_offset,
    int k,
    int remaining,
    bool has_rows,
    const thread MMA& mma) {
  if (remaining <= 0) {
    return;
  }
  const bool more = remaining > FP_GATHER_BK;
  FpGatherPackedWeights w;
  if (more) {
    w = weights.fetch(k + FP_GATHER_BK, remaining - FP_GATHER_BK);
    if (has_rows) {
      lhs.fetch(next, k + FP_GATHER_BK, remaining - FP_GATHER_BK);
    }
  }
  if (has_rows) {
    const threadgroup bfloat* ws =
        Ws + Stage * FP_GATHER_WEIGHT_TILE + read_offset;
    mma(as_type<vec<T, 8>>(cur.k0), ws);
    mma(as_type<vec<T, 8>>(cur.k1), ws + 16);
    if (remaining > 32) {
      mma(as_type<vec<T, 8>>(cur.k2), ws + 32);
      mma(as_type<vec<T, 8>>(cur.k3), ws + 48);
    }
  }
  if (more) {
    weights.store(Ws + (1 - Stage) * FP_GATHER_WEIGHT_TILE, w);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <typename T, bool AlignedN, typename MMA>
__attribute__((always_inline)) METAL_FUNC void fp_gather_qmm_rhs_loop(
    const thread FpGatherLhs& lhs,
    const thread FpGatherRhs<AlignedN>& weights,
    threadgroup bfloat* Ws,
    int read_col,
    int K,
    bool has_rows,
    const thread MMA& mma) {
  // Keep both activation banks packed across the K loop.
  FpGatherActivation a0;
  FpGatherActivation a1;
  const short2 sc = BaseNAXFrag::get_coord();
  const int read_offset = (read_col + sc.y) * FP_GATHER_STRIDE + sc.x;

  weights.store(Ws, weights.fetch(0, K));
  if (has_rows) {
    lhs.fetch(a0, 0, K);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0; k < K; k += 2 * FP_GATHER_BK) {
    fp_gather_qmm_rhs_step<0, T>(
        lhs, a0, a1, weights, Ws, read_offset, k, K - k, has_rows, mma);
    fp_gather_qmm_rhs_step<1, T>(
        lhs,
        a1,
        a0,
        weights,
        Ws,
        read_offset,
        k + FP_GATHER_BK,
        K - k - FP_GATHER_BK,
        has_rows,
        mma);
  }
}

template <typename T>
__attribute__((always_inline)) METAL_FUNC void fp_gather_qmm_rhs_mma(
    thread vec<float, 8>& c0,
    thread vec<float, 8>& c1,
    vec<T, 8> a,
    const threadgroup bfloat* w0,
    const threadgroup bfloat* w1) {
  BaseNAXFrag::mma(
      c0,
      c1,
      a,
      metal::bool_constant<false>{},
      fp_gather_qmm_rhs_frag(w0),
      fp_gather_qmm_rhs_frag(w1),
      metal::bool_constant<true>{});
}

template <bool AlignedN, typename U, typename T>
__attribute__((always_inline)) METAL_FUNC void fp_gather_qmm_rhs_store_frag(
    vec<U, 8> c,
    device T* out,
    int col,
    int N,
    int rows) {
  if constexpr (AlignedN) {
    BaseNAXFrag::store_rows(c, out + col, N, Int<1>{}, rows);
  } else if (col < N) {
    BaseNAXFrag::store_safe(c, out + col, N, Int<1>{}, rows, N - col);
  }
}

template <typename T, int BM, bool AlignedN, bool GatherLHS>
__attribute__((always_inline)) METAL_FUNC void fp_gather_qmm_rhs_staged_impl(
    const device T* x,
    const device uint32_t* w,
    const device uint8_t* scales,
    const device uint32_t* lhs_indices,
    device T* y,
    int4 tile,
    int N,
    int K,
    uint col_tile,
    uint simd_gid,
    uint simd_lid,
    threadgroup bfloat* Ws) {
  constexpr int BN = 64;
  constexpr int WN = 64 / BM;
  constexpr int SN = BN / WN;
  const int tm = 16 * (simd_gid / WN);
  const int tn = SN * (simd_gid % WN);
  const int cols = N - col_tile * BN;
  const int rows = clamp(tile.y - tm, 0, 16);
  const bool has_output = rows > 0 && (AlignedN || tn < cols);
  const int64_t col = int64_t(tile.z) * N + col_tile * BN;
  const FpGatherRhs<AlignedN> weights(
      (const device uint8_t*)w + col * K,
      scales + col * (K / 32),
      K,
      simd_gid * SIMD_SIZE + simd_lid,
      cols);

  const auto lhs =
      fp_gather_qmm_rhs_lhs<T, GatherLHS>(x, lhs_indices, tile, tm, K);
  vec<float, 8> c0(0), c1(0), c2(0), c3(0);
  fp_gather_qmm_rhs_loop<T>(
      lhs,
      weights,
      Ws,
      tn,
      K,
      has_output,
      [&](auto a, auto ws) __attribute__((always_inline)) {
        fp_gather_qmm_rhs_mma(c0, c1, a, ws, ws + 16 * FP_GATHER_STRIDE);
        if constexpr (SN == 64) {
          fp_gather_qmm_rhs_mma(
              c2,
              c3,
              a,
              ws + 32 * FP_GATHER_STRIDE,
              ws + 48 * FP_GATHER_STRIDE);
        }
      });

  if (has_output) {
    y += int64_t(tile.x + tm) * N;
    const int n = col_tile * BN + tn;
    fp_gather_qmm_rhs_store_frag<AlignedN>(c0, y, n, N, rows);
    fp_gather_qmm_rhs_store_frag<AlignedN>(c1, y, n + 16, N, rows);
    if constexpr (SN == 64) {
      fp_gather_qmm_rhs_store_frag<AlignedN>(c2, y, n + 32, N, rows);
      fp_gather_qmm_rhs_store_frag<AlignedN>(c3, y, n + 48, N, rows);
    }
  }
}

template <typename T, int BM, bool AlignedN, bool GatherLHS>
[[kernel]] void fp_gather_qmm_rhs_staged(
    const device T* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device uint8_t* scales [[buffer(2)]],
    const device int4* tiles [[buffer(4)]],
    device T* y [[buffer(5)]],
    const constant int& N [[buffer(7)]],
    const constant int& K [[buffer(8)]],
    const device uint32_t* lhs_indices [[buffer(9)]],
    const constant int& swizzle_log [[buffer(10)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup bfloat Ws[2 * FP_GATHER_WEIGHT_TILE];
  const uint2 pos = fp_gather_qmm_rhs_swizzle(tid, swizzle_log);
  const int4 tile = tiles[pos.y];
  if (tile.x >= 0) {
    fp_gather_qmm_rhs_staged_impl<T, BM, AlignedN, GatherLHS>(
        x,
        w,
        scales,
        lhs_indices,
        y,
        tile,
        N,
        K,
        pos.x,
        simd_gid,
        simd_lid,
        Ws);
  }
}

METAL_FUNC bfloat fp_gather_qmm_swiglu(float gate, float up) {
  const bfloat g = bfloat(gate);
  const auto y = 1 / (1 + metal::precise::exp(metal::abs(g)));
  const bfloat sigmoid = g < 0 ? y : 1 - y;
  const bfloat activated = bfloat(float(g) * float(sigmoid));
  return bfloat(float(activated) * float(bfloat(up)));
}

METAL_FUNC vec<bfloat, 8> fp_gather_qmm_swiglu_frag(
    vec<float, 8> gate,
    vec<float, 8> up) {
  return vec<bfloat, 8>(
      fp_gather_qmm_swiglu(gate[0], up[0]),
      fp_gather_qmm_swiglu(gate[1], up[1]),
      fp_gather_qmm_swiglu(gate[2], up[2]),
      fp_gather_qmm_swiglu(gate[3], up[3]),
      fp_gather_qmm_swiglu(gate[4], up[4]),
      fp_gather_qmm_swiglu(gate[5], up[5]),
      fp_gather_qmm_swiglu(gate[6], up[6]),
      fp_gather_qmm_swiglu(gate[7], up[7]));
}

template <int BM, bool GatherLHS>
[[kernel]] void fp_gather_qmm_rhs_swiglu(
    const device bfloat* x [[buffer(0)]],
    const device uint8_t* w_gate [[buffer(1)]],
    const device uint8_t* scales_gate [[buffer(2)]],
    const device uint8_t* w_up [[buffer(3)]],
    const device int4* tiles [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    const device uint8_t* scales_up [[buffer(6)]],
    const constant int& N [[buffer(7)]],
    const constant int& K [[buffer(8)]],
    const device uint32_t* lhs_indices [[buffer(9)]],
    const constant int& swizzle_log [[buffer(10)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BN = 32;
  constexpr int WN = 64 / BM;
  constexpr int SN = BN / WN;
  alignas(16) threadgroup bfloat Ws[2 * FP_GATHER_WEIGHT_TILE];

  const uint2 pos = fp_gather_qmm_rhs_swizzle(tid, swizzle_log);
  const int4 tile = tiles[pos.y];
  if (tile.x < 0) {
    return;
  }
  const int tm = 16 * (simd_gid / WN);
  const int tn = SN * (simd_gid % WN);
  const int rows = clamp(tile.y - tm, 0, 16);
  const int64_t col = int64_t(tile.z) * N + pos.x * BN;
  const bool load_up = simd_gid >= 2;
  const FpGatherRhs<true> weights(
      (load_up ? w_up : w_gate) + col * K,
      (load_up ? scales_up : scales_gate) + col * (K / 32),
      K,
      (simd_gid % 2) * SIMD_SIZE + simd_lid,
      BN,
      load_up ? BN : 0);

  const auto lhs =
      fp_gather_qmm_rhs_lhs<bfloat, GatherLHS>(x, lhs_indices, tile, tm, K);
  vec<float, 8> g0(0), g1(0), u0(0), u1(0);
  fp_gather_qmm_rhs_loop<bfloat>(
      lhs,
      weights,
      Ws,
      tn,
      K,
      rows > 0,
      [&](auto a, auto ws) __attribute__((always_inline)) {
        const auto u = ws + BN * FP_GATHER_STRIDE;
        fp_gather_qmm_rhs_mma(g0, u0, a, ws, u);
        if constexpr (SN == 32) {
          fp_gather_qmm_rhs_mma(
              g1, u1, a, ws + 16 * FP_GATHER_STRIDE, u + 16 * FP_GATHER_STRIDE);
        }
      });

  if (rows > 0) {
    y += int64_t(tile.x + tm) * N;
    const int n = pos.x * BN + tn;
    fp_gather_qmm_rhs_store_frag<true>(
        fp_gather_qmm_swiglu_frag(g0, u0), y, n, N, rows);
    if constexpr (SN == 32) {
      fp_gather_qmm_rhs_store_frag<true>(
          fp_gather_qmm_swiglu_frag(g1, u1), y, n + 16, N, rows);
    }
  }
}

#if __METAL_VERSION__ >= 410 && defined(__HAVE_TENSOR_MULTIPLANE__)

METAL_FUNC bool fp_gather_qmm_rhs_prepare(
    const device bfloat* x,
    const device uint8_t* scales,
    threadgroup int* shifts,
    threadgroup bool* group_valid,
    int rows,
    int K,
    uint lid,
    uint simd_gid,
    uint lane) {
  bool valid = true;
  for (int row = simd_gid; row < rows; row += 4) {
    const auto src = (const device vec<bfloat, 8>*)(x + int64_t(row) * K);
    uint low = 255;
    uint high = 0;
    for (int i = lane; i < K / 8; i += SIMD_SIZE) {
      const auto values = src[i];
      STEEL_PRAGMA_UNROLL
      for (int j = 0; j < 8; ++j) {
        const uint magnitude = as_type<ushort>(values[j]) & 0x7fff;
        const uint exp = magnitude >> 7;
        low = min(low, magnitude == 0 ? 255u : exp);
        high = max(high, exp);
      }
    }
    low = simd_min(low);
    high = simd_max(high);
    // Preserve every BF16 mantissa by keeping nonzero values normal in FP16.
    const int shift = high == 0 && low == 255 ? 0 : 139 - int(high);
    valid &= high <= 175 && low >= 79 && int(low) + shift >= 113;
    if (lane == 0) {
      shifts[row] = shift;
    }
  }

  const auto words = (const device uchar4*)scales;
  for (int i = lid; i < 64 * (K / 32) / 4; i += 4 * SIMD_SIZE) {
    // This range keeps original and scaled products in the FP32 range.
    const uchar4 g = words[i];
    valid &= !any(g < 95) && !any(g > 159);
  }

  const bool simd_valid = simd_all(valid);
  if (lane == 0) {
    group_valid[simd_gid] = simd_valid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return group_valid[0] && group_valid[1] && group_valid[2] && group_valid[3];
}

template <int BM>
METAL_FUNC void fp_gather_qmm_rhs_mixed_matmul(
    const device bfloat* x,
    device uint8_t* w,
    device uint8_t* scales,
    threadgroup half* normalized,
    const threadgroup int* shifts,
    device bfloat* y,
    int rows,
    int N,
    int K,
    uint lid) {
  constexpr int BN = 64;
  constexpr int BK = 128;
  constexpr int vectors_per_row = BK / 8;
  using AShape = extents<int, BK, BM>;
  using BShape = extents<int, dynamic_extent, BN>;
  using Scales = tensor_blockwise<
      tensor_plane_scales,
      device metal_fp8_ue8m0_format,
      32,
      1>;
  using WeightTensor =
      tensor<device metal_fp8_e4m3_format, BShape, tensor_inline, Scales>;
  tensor<threadgroup half, AShape, tensor_inline> a(normalized, AShape());
  WeightTensor weights(w, BShape(K), Scales(scales));

  using namespace mpp::tensor_ops;
  constexpr auto desc = matmul2d_descriptor(
      BM,
      BN,
      BK,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  using Slice = decltype(weights.template slice<BK, BN>(0, 0));
  auto g = op.template get_destination_cooperative_tensor<
      decltype(a),
      Slice,
      float>();
  STEEL_PRAGMA_UNROLL
  for (uint i = 0; i < g.get_capacity(); ++i) {
    g[i] = 0.0f;
  }

  for (int k = 0; k < K; k += BK) {
    auto dst = (threadgroup vec<half, 8>*)normalized;
    for (int i = lid; i < BM * vectors_per_row; i += 4 * SIMD_SIZE) {
      const int row = i / vectors_per_row;
      vec<half, 8> v(0.0h);
      if (row < rows) {
        const auto src =
            (const device vec<bfloat, 8>*)(x + int64_t(row) * K + k +
                                           (i % vectors_per_row) * 8);
        const float scale = as_type<float>(uint(127 + shifts[row]) << 23);
        v = vec<half, 8>(vec<float, 8>(*src) * scale);
      }
      dst[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto weight_tile = weights.template slice<BK, BN>(k, 0);
    op.run(a, weight_tile, g);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  STEEL_PRAGMA_UNROLL
  for (uint i = 0; i < g.get_capacity(); ++i) {
    const auto coord = g.get_multidimensional_index(i);
    const int row = coord[1];
    if (row < rows) {
      const float scale = as_type<float>(uint(127 - shifts[row]) << 23);
      y[row * N + coord[0]] = bfloat(g[i] * scale);
    }
  }
}

template <int BM>
[[kernel]] void fp_gather_qmm_rhs_mixed(
    const device bfloat* x [[buffer(0)]],
    device uint8_t* w [[buffer(1)]],
    device uint8_t* scales [[buffer(2)]],
    const device int4* tiles [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    const constant int& N [[buffer(7)]],
    const constant int& K [[buffer(8)]],
    uint2 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  // Scratch for normalized LHS or the staged fallback weights.
  alignas(128) threadgroup half scratch[2 * 64 * (64 + 8)];
  threadgroup int shifts[BM];
  threadgroup bool group_valid[4];
  const int4 tile = tiles[tid.y];
  if (tile.x < 0) {
    return;
  }
  const int64_t col = int64_t(tile.z) * N + tid.x * 64;
  const auto scale_offset = col * (K / 32);
  const auto x_tile = x + int64_t(tile.x) * K;
  const auto tile_scales = scales + scale_offset;
  const bool valid = fp_gather_qmm_rhs_prepare(
      x_tile, tile_scales, shifts, group_valid, tile.y, K, lid, simd_gid, lane);

  if (!valid) {
    fp_gather_qmm_rhs_staged_impl<bfloat, BM, true, false>(
        x,
        (const device uint32_t*)w,
        scales,
        nullptr,
        y,
        tile,
        N,
        K,
        tid.x,
        simd_gid,
        lane,
        (threadgroup bfloat*)scratch);
    return;
  }

  w += col * K;
  y += int64_t(tile.x) * N + tid.x * 64;
  if (tile.y <= 16) {
    fp_gather_qmm_rhs_mixed_matmul<16>(
        x_tile, w, tile_scales, scratch, shifts, y, tile.y, N, K, lid);
  } else if (tile.y <= 32) {
    fp_gather_qmm_rhs_mixed_matmul<32>(
        x_tile, w, tile_scales, scratch, shifts, y, tile.y, N, K, lid);
  } else if constexpr (BM == 64) {
    fp_gather_qmm_rhs_mixed_matmul<64>(
        x_tile, w, tile_scales, scratch, shifts, y, tile.y, N, K, lid);
  }
}

#endif

template <
    typename T,
    int group_size,
    int bits,
    int WK = 8,
    int BN = 32,
    typename Wtype = bfloat>
[[kernel]] void fp_qmv_nax(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
  static_assert(BN % 32 == 0, "BN should be divisible by 32");
  static_assert(
      (group_size == 16 && bits == 4) ||
          (group_size == 32 && (bits == 4 || bits == 8)),
      "qmv_nax reads nvfp4, mxfp4 and mxfp8");

  using Frag = BaseNAXFrag;
  using scale_bits_t = metal::conditional_t<group_size == 16, ushort, uint8_t>;
  constexpr int BK = 128;
  constexpr short TK = BK / 16;
  constexpr short TN = BN / 16;
  constexpr int pack_factor = 8 / bits;
  constexpr short loads = bits / 4;

  const short2 coord = Frag::get_coord();
  const short fm = coord.y;
  const int k_lane = 8 * coord.x;
  const int row_bytes = K / pack_factor;
  const int row_scales = K / group_size;

  const int y_col = tid.x * BN;
  auto wl = (const device uint8_t*)w +
      (y_col + fm) * static_cast<int64_t>(row_bytes) + k_lane / pack_factor;
  scales +=
      (y_col + fm) * static_cast<int64_t>(row_scales) + k_lane / group_size;
  x += fm * static_cast<int64_t>(K) + k_lane;
  y += y_col;
  const bool x_rows[2] = {fm < M, fm + 8 < M};

  NAXTile<float, 1, TN> Dtile;
  Dtile.clear();

  for (int k = simd_gid * BK; k < K; k += WK * BK) {
    vec<T, 8> xs[2][4];
    STEEL_PRAGMA_UNROLL
    for (short r = 0; r < 2; r++) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 4; i++) {
        xs[r][i] = x_rows[r]
            ? *(const device vec<T, 8>*)(x + r * 8 * static_cast<int64_t>(K) +
                                         k + 8 * i)
            : vec<T, 8>(0);
      }
    }
    uint4 ws[TN][2][loads];
    scale_bits_t ss[TN][2];
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; t++) {
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; r++) {
        const int row = 16 * t + 8 * r;
        const device uint8_t* wt =
            wl + row * static_cast<int64_t>(row_bytes) + k / pack_factor;
        const device uint8_t* st =
            scales + row * static_cast<int64_t>(row_scales) + k / group_size;
        STEEL_PRAGMA_UNROLL
        for (short l = 0; l < loads; l++) {
          ws[t][r][l] = *(const device uint4*)(wt + 16 * l);
        }
        ss[t][r] = *(const device scale_bits_t*)st;
      }
    }

    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < TK; f++) {
      typename Frag::template dtype_frag_t<T> a;
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; r++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
          a[4 * r + j] = xs[r][f / 2][4 * (f % 2) + j];
        }
      }
      typename Frag::template dtype_frag_t<Wtype> b[TN];
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < TN; t++) {
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 2; r++) {
          uint q;
          if constexpr (bits == 4) {
            q = ws[t][r][0][f / 2] >> (16 * (f % 2));
          } else {
            q = ws[t][r][f / 4][f % 4];
          }
          uint8_t s = ss[t][r];
          if constexpr (group_size == 16) {
            s = ss[t][r] >> (8 * (f / 4));
          }
          const vec<Wtype, 4> v =
              dequantize_fp_x4<Wtype, group_size, bits>(q, s);
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 4; j++) {
            b[t][4 * r + j] = v[j];
          }
        }
      }
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < TN; t += 2) {
        Frag::mma(
            Dtile.frag_at(0, t),
            Dtile.frag_at(0, t + 1),
            a,
            metal::bool_constant<false>{},
            b[t],
            b[t + 1],
            metal::bool_constant<true>{});
      }
    }
  }

  threadgroup float Ps[(WK - 1) * 16 * BN];
  if (simd_gid > 0) {
    Dtile.template store<float, BN, 1>(Ps + (simd_gid - 1) * 16 * BN);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0) {
    for (int i = 0; i < WK - 1; i++) {
      NAXTile<float, 1, TN> Ptile;
      Ptile.template load<float, BN, 1>(Ps + i * 16 * BN);
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < Dtile.kNumFrags; j++) {
        Dtile.val_frags[j] += Ptile.val_frags[j];
      }
    }
    Dtile.store_rows(y, N, M);
  }
}
