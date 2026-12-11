// Copyright © 2026 Apple Inc.
#pragma once

#include "mlx/backend/metal/kernels/gated_delta_decay.h"
#include "mlx/backend/metal/kernels/gated_delta_layout.h"
#include "mlx/backend/metal/kernels/gated_delta_nax_ops.h"

using namespace metal;
using namespace mpp;
using namespace mpp::tensor_ops;

///////////////////////////////////////////////////////////////////////////////
// Function constants
///////////////////////////////////////////////////////////////////////////////

constant bool save_state_cache [[function_constant(200)]];
constant ushort gated_delta_nax_stage [[function_constant(202)]];
constant bool gated_delta_nax_vector_load [[function_constant(203)]];

using GdnTile = mlx::steel::NAXTile<float, 1, 1>;
using GdnPair = mlx::steel::NAXTile<float, 1, 2>;

template <int Dk>
using GdnState = mlx::steel::NAXTile<float, 1, Dk / 16>;

using mlx::gdn::GatedDeltaChunkData;

METAL_FUNC short gated_delta_causal_row4(short row, short col) {
  const short group = row / 4;
  return (8 * group + 4 * (row % 4)) * (group + 1) + col;
}

METAL_FUNC void gated_delta_store_causal16(
    const thread GdnTile& inverse,
    const thread GdnTile& qk,
    device float* dst) {
  const auto p = mlx::steel::BaseNAXFrag::get_coord();
  constexpr short second = mlx::steel::BaseNAXFrag::kElemRowsJump;
  constexpr short matrix_size = GatedDeltaChunkData<16>::matrix_size();
  const auto a = inverse.frag_at(0, 0);
  const auto b = qk.frag_at(0, 0);
  if (p.x / 4 <= p.y / 4) {
    const auto offset = gated_delta_causal_row4(p.y, p.x);
    *reinterpret_cast<device float4*>(dst + offset) = a.lo;
    *reinterpret_cast<device float4*>(dst + matrix_size + offset) = b.lo;
  }
  if (p.x / 4 <= (p.y + second) / 4) {
    const auto offset = gated_delta_causal_row4(p.y + second, p.x);
    *reinterpret_cast<device float4*>(dst + offset) = a.hi;
    *reinterpret_cast<device float4*>(dst + matrix_size + offset) = b.hi;
  }
}

template <bool Bounded, typename Tile, typename T>
METAL_FUNC void gated_delta_load_rows(
    thread Tile& tile,
    const device T* src,
    int stride,
    short rows);

template <typename InT, int Dk, int Hk, int C>
METAL_FUNC void gated_delta_gram_nax(
    const device InT* q,
    const device InT* k,
    threadgroup float* gram,
    short rows,
    uint simdgroup) {
  using GramPair = metal::conditional_t<
      C == 16 && metal::is_same_v<InT, bfloat>,
      mlx::steel::NAXTile<InT, 1, 2>,
      GdnPair>;
  const auto left = simdgroup == 0 ? k : q;
  STEEL_PRAGMA_UNROLL
  for (short r = 0; r < C; r += 16) {
    STEEL_PRAGMA_UNROLL
    for (short c = 0; c <= r; c += 16) {
      GdnTile product;
      product.clear();
      if (r < rows) {
        GramPair lhs, rhs;
        STEEL_PRAGMA_UNROLL
        for (short d = 0; d < Dk; d += 32) {
          const auto kd = k + c * Hk * Dk + d;
          const auto ld = left + r * Hk * Dk + d;
          const bool full = rows >= r + 16;
          if (full) {
            gated_delta_load_rows<false>(rhs, kd, Hk * Dk, 16);
          } else {
            gated_delta_load_rows<true>(rhs, kd, Hk * Dk, rows - c);
          }
          if (simdgroup == 0 && r == c) {
            lhs = rhs;
          } else if (full) {
            gated_delta_load_rows<false>(lhs, ld, Hk * Dk, 16);
          } else {
            gated_delta_load_rows<true>(lhs, ld, Hk * Dk, rows - r);
          }
          MMA16x16x32(product, 0, lhs, false, 0, rhs, true, 0);
        }
      }
      product.template store<float, C, 1>(gram + r * C + c);
    }
  }
}

METAL_FUNC GdnTile gated_delta_identity_nax() {
  GdnTile identity;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < GdnTile::kElemsPerFrag; ++i) {
    const short2 coord = mlx::steel::BaseNAXFrag::get_coord(i);
    AT_NAX(identity, i) = coord.x == coord.y ? 1.0f : 0.0f;
  }
  return identity;
}

METAL_FUNC float
gated_delta_interval_decay(short row, short col, float prefix, uint gates) {
  const float row_prefix = simd_shuffle(prefix, ushort(row));
  const float col_prefix = simd_shuffle(prefix, ushort(col));
  const uint row_gates = simd_shuffle(gates, ushort(row));
  const uint col_gates = simd_shuffle(gates, ushort(col));
  return col <= row
      ? gated_delta_decay(row_prefix - col_prefix, row_gates - col_gates)
      : 0.0f;
}

template <int C, int Row, int Col, bool Guarded>
METAL_FUNC GdnTile gated_delta_lower_nax(
    const threadgroup float* gram,
    float beta,
    float prefix,
    uint gates) {
  GdnTile lower;
  lower.template load<float, C, 1>(gram + Row * C + Col);
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < GdnTile::kElemsPerFrag; ++i) {
    const short2 coord = mlx::steel::BaseNAXFrag::get_coord(i);
    const short row = Row + coord.y;
    const short col = Col + coord.x;
    const float row_beta = simd_shuffle(beta, ushort(row));
    const float decay = gated_delta_interval_decay(row, col, prefix, gates);
    AT_NAX(lower, i) =
        col < row && decay != 0.0f && (!Guarded || row_beta != 0.0f)
        ? -row_beta * (decay * AT_NAX(lower, i))
        : 0.0f;
  }
  return lower;
}

// Inverse of BaseNAXFrag::get_coord() for a group of four columns.
METAL_FUNC ushort gated_delta_fragment_lane(short row, short col) {
  return ((row & 4) << 2) | ((row & 3) << 1) | (col & 8) | ((col >> 2) & 1);
}

template <bool Guarded>
METAL_FUNC void gated_delta_eliminate_nax(
    thread GdnTile& inverse,
    const thread GdnTile& lower,
    const thread GdnTile& solved,
    short pivot) {
  const auto coord = mlx::steel::BaseNAXFrag::get_coord();
  const auto rows = solved.frag_at(0, 0);
  const auto pivot_row = simd_shuffle(
      pivot < 8 ? rows.lo : rows.hi, gated_delta_fragment_lane(pivot, coord.x));
  const auto column =
      float2(AT_NAX(lower, pivot % 4), AT_NAX(lower, pivot % 4 + 4));
  const auto scale =
      simd_shuffle(column, gated_delta_fragment_lane(coord.y, pivot));
  thread auto& dst = inverse.frag_at(0, 0);
  const auto lo = fma(float4(scale.x), pivot_row, dst.lo);
  const auto hi = fma(float4(scale.y), pivot_row, dst.hi);
  if constexpr (Guarded) {
    dst.lo = select(lo, dst.lo, scale.x == 0.0f);
    dst.hi = select(hi, dst.hi, scale.y == 0.0f);
  } else {
    dst.lo = lo;
    dst.hi = hi;
  }
}

template <bool Guarded>
METAL_FUNC void gated_delta_solve_c16_nax(
    const threadgroup float* gram,
    device float* dst,
    float beta,
    float prefix,
    uint gates) {
  constexpr int C = 16;
  constexpr short second = mlx::steel::BaseNAXFrag::kElemRowsJump;
  const auto coord = mlx::steel::BaseNAXFrag::get_coord();
  const ushort first = coord.y;
  const ushort last = first + second;
  const float2 row_prefix(
      simd_shuffle(prefix, first), simd_shuffle(prefix, last));
  const uint2 row_gates(simd_shuffle(gates, first), simd_shuffle(gates, last));
  const float2 row_beta(simd_shuffle(beta, first), simd_shuffle(beta, last));

  GdnTile lower, qk;
  lower.template load<float, C, 1>(gram);
  qk.template load<float, C, 1>(gram + C * C);
  thread auto& l = lower.frag_at(0, 0);
  thread auto& q = qk.frag_at(0, 0);
  STEEL_PRAGMA_UNROLL
  for (ushort i = 0; i < 4; ++i) {
    const ushort col = coord.x + i;
    const float cp = simd_shuffle(prefix, col);
    const uint cg = simd_shuffle(gates, col);
    const float d0 = col <= first
        ? gated_delta_decay(row_prefix.x - cp, row_gates.x - cg)
        : 0.0f;
    const float d1 = col <= last
        ? gated_delta_decay(row_prefix.y - cp, row_gates.y - cg)
        : 0.0f;
    l[i] = col < first && d0 != 0.0f && (!Guarded || row_beta.x != 0.0f)
        ? -row_beta.x * (d0 * l[i])
        : 0.0f;
    l[i + 4] = col < last && d1 != 0.0f && (!Guarded || row_beta.y != 0.0f)
        ? -row_beta.y * (d1 * l[i + 4])
        : 0.0f;
    q[i] = d0 != 0.0f ? q[i] * d0 : 0.0f;
    q[i + 4] = d1 != 0.0f ? q[i + 4] * d1 : 0.0f;
  }

  GdnTile inverse = gated_delta_identity_nax();
  STEEL_PRAGMA_UNROLL
  for (short pivot = 0; pivot < C - 1; ++pivot) {
    gated_delta_eliminate_nax<Guarded>(inverse, lower, inverse, pivot);
  }
  gated_delta_store_causal16(inverse, qk, dst);
}

template <int C>
METAL_FUNC void gated_delta_store_coeff_nax(
    const thread GdnTile& inverse,
    const threadgroup float* gram,
    device float* dst,
    float prefix,
    uint gates,
    short r,
    short c) {
  GdnTile qk;
  qk.template load<float, C, 1>(gram + C * C + r * C + c);
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < GdnTile::kElemsPerFrag; ++i) {
    const short2 coord = mlx::steel::BaseNAXFrag::get_coord(i);
    const float decay =
        gated_delta_interval_decay(r + coord.y, c + coord.x, prefix, gates);
    AT_NAX(qk, i) = decay != 0.0f ? AT_NAX(qk, i) * decay : 0.0f;
  }
  const short ld = r == 0 ? 16 : C;
  const short block = r * 16 + c;
  inverse.store(dst + block, ld);
  qk.store(dst + GatedDeltaChunkData<C>::matrix_size() + block, ld);
}

template <int C, bool Guarded>
METAL_FUNC void gated_delta_solve_nax(
    const threadgroup float* gram,
    device float* dst,
    float beta,
    float prefix,
    uint gates) {
  const auto lower0 =
      gated_delta_lower_nax<C, 0, 0, Guarded>(gram, beta, prefix, gates);
  GdnTile inverse0 = gated_delta_identity_nax();
  // Forward substitution keeps the inverse in FP32.
  STEEL_PRAGMA_UNROLL
  for (short pivot = 0; pivot < 15; ++pivot) {
    gated_delta_eliminate_nax<Guarded>(inverse0, lower0, inverse0, pivot);
  }
  if constexpr (C == 32) {
    const auto lower_cross =
        gated_delta_lower_nax<C, 16, 0, Guarded>(gram, beta, prefix, gates);
    GdnTile cross;
    cross.clear();
    STEEL_PRAGMA_UNROLL
    for (short pivot = 0; pivot < 16; ++pivot) {
      gated_delta_eliminate_nax<Guarded>(cross, lower_cross, inverse0, pivot);
    }
    const auto lower1 =
        gated_delta_lower_nax<C, 16, 16, Guarded>(gram, beta, prefix, gates);
    GdnTile inverse1 = gated_delta_identity_nax();
    STEEL_PRAGMA_UNROLL
    for (short pivot = 0; pivot < 15; ++pivot) {
      gated_delta_eliminate_nax<Guarded>(cross, lower1, cross, pivot);
      gated_delta_eliminate_nax<Guarded>(inverse1, lower1, inverse1, pivot);
    }
    gated_delta_store_coeff_nax<C>(cross, gram, dst, prefix, gates, 16, 0);
    gated_delta_store_coeff_nax<C>(inverse1, gram, dst, prefix, gates, 16, 16);
  }
  gated_delta_store_coeff_nax<C>(inverse0, gram, dst, prefix, gates, 0, 0);
}

template <typename InT, int Dk, int Hk, int Hv, int C>
METAL_FUNC void gated_delta_prepare_nax(
    const device InT* q,
    const device InT* k,
    const device float* g,
    const device float* beta,
    device float* chunks,
    threadgroup float* gram,
    int T,
    uint3 pos,
    uint lane,
    uint simdgroup) {
  const uint b = pos.z / Hk;
  const uint hk = pos.z % Hk;
  const uint hv = hk * 2 + simdgroup;
  const size_t n = size_t(b) * Hv + hv;
  const uint chunk = pos.y / 2;
  const int t = int(chunk) * C;
  const short rows = min(T - t, C);
  const int n_chunks = 1 + (T - 1) / C;
  const size_t token = size_t(b) * T + t;
  const size_t qk_offset = (token * Hk + hk) * Dk;
  g += token * Hv + hv;
  beta += token * Hv + hv;

  gated_delta_gram_nax<InT, Dk, Hk, C>(
      q + qk_offset, k + qk_offset, gram + simdgroup * C * C, rows, simdgroup);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float gate = lane < uint(rows) ? g[lane * Hv] : 1.0f;
  const auto [prefix, gates] = gated_delta_decay_prefix(gate);
  const float beta_t = lane < uint(rows) ? beta[lane * Hv] : 0.0f;
  constexpr int matrix_size = GatedDeltaChunkData<C>::matrix_size();
  constexpr int record_size = GatedDeltaChunkData<C>::record_size();
  auto dst = chunks + (n * n_chunks + chunk) * record_size;

  // The Gram diagonal bounds the solve and allows for normalized BF16 rounding.
  const bool bounded_solve = simd_all(
      lane >= uint(rows) ||
      (gram[lane * (C + 1)] <= 2.0f && abs(beta_t) <= 1.0f &&
       abs(gate) <= 1.0f));
  if constexpr (C == 16) {
    if (bounded_solve) {
      gated_delta_solve_c16_nax<false>(gram, dst, beta_t, prefix, gates);
    } else {
      gated_delta_solve_c16_nax<true>(gram, dst, beta_t, prefix, gates);
    }
  } else {
    if (bounded_solve) {
      gated_delta_solve_nax<C, false>(gram, dst, beta_t, prefix, gates);
    } else {
      gated_delta_solve_nax<C, true>(gram, dst, beta_t, prefix, gates);
    }
  }

  const float last = simd_shuffle(prefix, C - 1);
  const uint last_gates = simd_shuffle(gates, C - 1);
  const float entry = gated_delta_decay(prefix, gates);
  const float exit = gated_delta_decay(last - prefix, last_gates - gates);
  const bool guarded = !bounded_solve || simd_any(
      lane < uint(rows) && (entry == 0.0f || exit == 0.0f || beta_t == 0.0f));
  if constexpr (C == 16) {
    if (lane == 0) {
      *reinterpret_cast<device float4*>(dst + 2 * matrix_size) = float4(0);
    }
  }
  if (lane < C) {
    auto row_data = reinterpret_cast<device float4*>(
        dst + GatedDeltaChunkData<C>::rows_offset());
    // Row 0 carries the total decay. Row 1 carries the chunk-wide mask flag.
    const float total_decay = gated_delta_decay(last, last_gates);
    row_data[lane] = float4(
        entry, exit, beta_t, lane == 0 ? total_decay : float(guarded));
  }
}

template <bool Bounded, typename Tile, typename T>
METAL_FUNC void gated_delta_load_rows(
    thread Tile& tile,
    const device T* src,
    int stride,
    short rows) {
  using InputVec = metal::vec<T, 4>;
  using FragVec = metal::vec<typename Tile::elem_type, 4>;
  using Fragment = typename Tile::frag_type;
  const short2 coord = mlx::steel::BaseNAXFrag::get_coord();
  constexpr short second = mlx::steel::BaseNAXFrag::kElemRowsJump;
  STEEL_PRAGMA_UNROLL
  for (short f = 0; f < Tile::kNumFrags; ++f) {
    auto frag_src = src + f * 16;
    if (gated_delta_nax_vector_load) {
      FragVec first(0);
      FragVec last(0);
      if (!Bounded || coord.y < rows) {
        first = FragVec(*reinterpret_cast<const device InputVec*>(
            frag_src + coord.y * stride + coord.x));
      }
      if (!Bounded || coord.y + second < rows) {
        last = FragVec(*reinterpret_cast<const device InputVec*>(
            frag_src + (coord.y + second) * stride + coord.x));
      }
      tile.frag_at(0, f) = Fragment(first, last);
    } else if constexpr (Bounded) {
      mlx::steel::BaseNAXFrag::load_rows(
          tile.frag_at(0, f), frag_src, stride, mlx::steel::Int<1>{}, rows);
    } else {
      mlx::steel::BaseNAXFrag::load(
          tile.frag_at(0, f), frag_src, stride, mlx::steel::Int<1>{});
    }
  }
}

template <int Dk>
METAL_FUNC void gated_delta_store_state(
    const thread GdnState<Dk>& state,
    device float* dst) {
  STEEL_PRAGMA_UNROLL
  for (short f = 0; f < Dk / 16; ++f) {
    mlx::steel::BaseNAXFrag::store(
        state.frag_at(0, f), dst + f * 16, Dk, mlx::steel::Int<1>{});
  }
}

template <typename InT, int Dk, int C>
struct GdnPropagationChunk {
  using InputVec = metal::vec<InT, 4>;
  // Offset each row by one vector to spread fragment loads across banks.
  STEEL_CONST int stride = Dk / 4 + 1;
  STEEL_CONST int input_size = C * stride;
  STEEL_CONST int coeff_size = GatedDeltaChunkData<C>::record_size() / 4;

  InputVec q[input_size];
  InputVec k[input_size];
  float4 coeffs[coeff_size];
};

template <bool Bounded, typename InT, int Dk, int Hk>
METAL_FUNC void gated_delta_stage_c16_panel(
    threadgroup GdnPropagationChunk<InT, Dk, 16>& dst,
    const device InT* q,
    const device InT* k,
    const device float* chunks,
    uint tid,
    short panel,
    short rows) {
  using Chunk = GdnPropagationChunk<InT, Dk, 16>;
  using Wide = metal::vec<InT, 8>;
  constexpr uint vectors_per_row = Dk / 8;
  static_assert(2 * 128 / vectors_per_row == 16);
  const uint row = tid / vectors_per_row + 8 * panel;
  const uint col = tid % vectors_per_row;
  const uint offset = row * (Hk * Dk) + 8 * col;
  Wide q_vec(0), k_vec(0);
  if (!Bounded || row < uint(rows)) {
    if (gated_delta_nax_vector_load) {
      q_vec = *reinterpret_cast<const device Wide*>(q + offset);
      k_vec = *reinterpret_cast<const device Wide*>(k + offset);
    } else {
      STEEL_PRAGMA_UNROLL
      for (uint i = 0; i < 8; ++i) {
        q_vec[i] = q[offset + i];
        k_vec[i] = k[offset + i];
      }
    }
  }
  const uint index = row * Chunk::stride + 2 * col;
  dst.q[index] = q_vec.lo;
  dst.q[index + 1] = q_vec.hi;
  dst.k[index] = k_vec.lo;
  dst.k[index + 1] = k_vec.hi;
  if (panel == 0 && tid < Chunk::coeff_size) {
    dst.coeffs[tid] = reinterpret_cast<const device float4*>(chunks)[tid];
  }
}

template <bool Bounded, typename InT, int Dk, int Hk, int C>
METAL_FUNC void gated_delta_stage_chunk(
    threadgroup GdnPropagationChunk<InT, Dk, C>& dst,
    const device InT* q,
    const device InT* k,
    const device float* chunks,
    uint tid,
    short rows) {
  using Chunk = GdnPropagationChunk<InT, Dk, C>;
  using Vec = typename Chunk::InputVec;
  constexpr uint threads = 4 * 32;
  constexpr uint vec_cols = Dk / 4;
  STEEL_PRAGMA_UNROLL
  for (uint i = tid; i < C * vec_cols; i += threads) {
    const uint row = i / vec_cols;
    const uint col = i % vec_cols;
    const uint offset = row * (Hk * Dk) + col * 4;
    Vec q_vec(0), k_vec(0);
    if (!Bounded || row < uint(rows)) {
      if (gated_delta_nax_vector_load) {
        q_vec = *reinterpret_cast<const device Vec*>(q + offset);
        k_vec = *reinterpret_cast<const device Vec*>(k + offset);
      } else {
        q_vec = Vec(q[offset], q[offset + 1], q[offset + 2], q[offset + 3]);
        k_vec = Vec(k[offset], k[offset + 1], k[offset + 2], k[offset + 3]);
      }
    }
    dst.q[row * Chunk::stride + col] = q_vec;
    dst.k[row * Chunk::stride + col] = k_vec;
  }
  const auto coeffs = reinterpret_cast<const device float4*>(chunks);
  STEEL_PRAGMA_UNROLL
  for (uint i = tid; i < Chunk::coeff_size; i += threads) {
    dst.coeffs[i] = coeffs[i];
  }
}

template <typename Tile, typename T>
METAL_FUNC void gated_delta_load_staged_rows(
    thread Tile& tile,
    const threadgroup metal::vec<T, 4>* src,
    int stride) {
  using Fragment = typename Tile::frag_type;
  const short2 coord = mlx::steel::BaseNAXFrag::get_coord();
  constexpr short second = mlx::steel::BaseNAXFrag::kElemRowsJump;
  src += coord.y * stride + coord.x / 4;
  STEEL_PRAGMA_UNROLL
  for (short f = 0; f < Tile::kNumFrags; ++f) {
    const auto first = float4(src[f * 4]);
    const auto last = float4(src[second * stride + f * 4]);
    tile.frag_at(0, f) = Fragment(first, last);
  }
}

template <int C>
METAL_FUNC void gated_delta_load_coeff(
    thread GdnTile& tile,
    const threadgroup float4* chunks,
    int offset) {
  if constexpr (C == 16) {
    const auto p = mlx::steel::BaseNAXFrag::get_coord();
    constexpr short second = mlx::steel::BaseNAXFrag::kElemRowsJump;
    constexpr short zero = 2 * GatedDeltaChunkData<C>::matrix_size();
    const short first_offset =
        p.x / 4 <= p.y / 4 ? offset + gated_delta_causal_row4(p.y, p.x) : zero;
    const short last_offset = p.x / 4 <= (p.y + second) / 4
        ? offset + gated_delta_causal_row4(p.y + second, p.x)
        : zero;
    tile.frag_at(0, 0) =
        GdnTile::frag_type(chunks[first_offset / 4], chunks[last_offset / 4]);
  } else {
    gated_delta_load_staged_rows(tile, chunks + offset / 4, 16 / 4);
  }
}

METAL_FUNC GdnTile::frag_type gated_delta_row_coefficients(float2 rows) {
  return GdnTile::frag_type(
      rows.x, rows.x, rows.x, rows.x, rows.y, rows.y, rows.y, rows.y);
}

template <bool Guarded, typename Tile>
METAL_FUNC void gated_delta_scale_nax(
    thread Tile& tile,
    typename Tile::frag_type scale) {
  STEEL_PRAGMA_UNROLL
  for (short f = 0; f < Tile::kNumFrags; ++f) {
    thread auto& frag = tile.frag_at(0, f);
    if constexpr (Guarded) {
      frag.lo = select(frag.lo * scale.lo, float4(0), scale.lo == 0.0f);
      frag.hi = select(frag.hi * scale.hi, float4(0), scale.hi == 0.0f);
    } else {
      frag *= scale;
    }
  }
}

// Relaxed NAX products truncate FP32 operands to ten fraction bits.
constant uint gated_delta_nax_low_bits = 0x1fffu;

METAL_FUNC GdnTile::frag_type gated_delta_round_nax(GdnTile::frag_type value) {
  using Bits = metal::vec<uint, GdnTile::kElemsPerFrag>;
  const auto bits = as_type<Bits>(value);
  const auto nearest =
      (bits + (gated_delta_nax_low_bits >> 1) + ((bits >> 13) & 1u)) &
      ~gated_delta_nax_low_bits;
  const auto roundable = (bits & 0x7fffffffu) < 0x7f7fe000u;
  return as_type<GdnTile::frag_type>(Bits(
      select(bits.lo, nearest.lo, roundable.lo),
      select(bits.hi, nearest.hi, roundable.hi)));
}

template <bool Guarded, typename Tile>
METAL_FUNC Tile gated_delta_split_nax(thread Tile& tile) {
  using Bits = metal::vec<uint, Tile::kElemsPerFrag>;
  using Fragment = typename Tile::frag_type;
  Tile roundoff;
  STEEL_PRAGMA_UNROLL
  for (short f = 0; f < Tile::kNumFrags; ++f) {
    thread auto& frag = tile.frag_at(0, f);
    const auto value = frag;
    const auto bits = as_type<Bits>(value);
    const auto high = as_type<Fragment>(bits & ~gated_delta_nax_low_bits);
    thread auto& low = roundoff.frag_at(0, f);
    if constexpr (Guarded) {
      const auto finite = (bits & 0x7fffffffu) < 0x7f800000u;
      frag = Fragment(
          select(value.lo, high.lo, finite.lo),
          select(value.hi, high.hi, finite.hi));
      low = Fragment(
          select(float4(0), value.lo - high.lo, finite.lo),
          select(float4(0), value.hi - high.hi, finite.hi));
    } else {
      frag = high;
      low = value - high;
    }
  }
  return roundoff;
}

// Include the two first-order terms discarded by the relaxed product.
template <bool Guarded, typename Tile>
METAL_FUNC void gated_delta_apply_inverse_nax(
    thread GdnTile& delta,
    Tile coeff,
    Tile residual) {
  const auto coeff_low = gated_delta_split_nax<Guarded>(coeff);
  const auto residual_low = gated_delta_split_nax<Guarded>(residual);
  delta.clear();
  if constexpr (Tile::kNumFrags == 1) {
    MMA16x16x16(delta, 0, coeff, false, 0, residual_low, false, 0);
    GdnPair coeffs, residuals;
    coeffs.frag_at(0, 0) = coeff.frag_at(0, 0);
    coeffs.frag_at(0, 1) = coeff_low.frag_at(0, 0);
    residuals.frag_at(0, 0) = residual.frag_at(0, 0);
    residuals.frag_at(0, 1) = residual.frag_at(0, 0);
    MMA16x16x32(delta, 0, coeffs, false, 0, residuals, false, 0);
  } else {
    MMA16x16x32(delta, 0, coeff_low, false, 0, residual, false, 0);
    MMA16x16x32(delta, 0, coeff, false, 0, residual_low, false, 0);
    MMA16x16x32(delta, 0, coeff, false, 0, residual, false, 0);
  }
}

template <
    typename InT,
    int Dk,
    int Dv,
    int Hv,
    int Stride,
    bool Bounded,
    bool Guarded>
METAL_FUNC void gated_delta_project_nax(
    const threadgroup metal::vec<InT, 4>* q,
    const threadgroup metal::vec<InT, 4>* k,
    const device InT* v,
    const threadgroup float4* meta,
    const thread GdnState<Dk>& state,
    thread GdnTile& residual,
    thread GdnTile& out,
    short rows) {
  const short row = mlx::steel::BaseNAXFrag::get_coord().y;
  const auto row0 = meta[row];
  const auto row1 = meta[row + mlx::steel::BaseNAXFrag::kElemRowsJump];
  const auto decay = gated_delta_row_coefficients(float2(row0.x, row1.x));
  const auto betas = gated_delta_row_coefficients(float2(row0.z, row1.z));
  GdnTile ks;
  GdnPair tile;
  ks.clear();
  out.clear();
  STEEL_PRAGMA_UNROLL
  for (short d = 0; d < Dk; d += 32) {
    GdnPair projected_state;
    projected_state.frag_at(0, 0) =
        gated_delta_round_nax(state.frag_at(0, d / 16));
    projected_state.frag_at(0, 1) =
        gated_delta_round_nax(state.frag_at(0, d / 16 + 1));
    gated_delta_load_staged_rows(tile, k + d / 4, Stride);
    MMA16x16x32(ks, 0, tile, false, 0, projected_state, true, 0);
    gated_delta_load_staged_rows(tile, q + d / 4, Stride);
    gated_delta_scale_nax<Guarded>(tile, decay);
    MMA16x16x32(out, 0, tile, false, 0, projected_state, true, 0);
  }
  gated_delta_load_rows<Bounded>(residual, v, Hv * Dv, rows);
  if constexpr (Guarded) {
    gated_delta_scale_nax<true>(ks, decay);
    SUB_NAX(residual, residual, ks);
    gated_delta_scale_nax<true>(residual, betas);
  } else {
    thread auto& panel = residual.frag_at(0, 0);
    panel = (panel - ks.frag_at(0, 0) * decay) * betas;
  }
}

METAL_FUNC void gated_delta_accumulate_state_c16(
    thread GdnTile::frag_type& state0,
    thread GdnTile::frag_type& state1,
    const thread GdnTile::frag_type& low,
    const thread GdnTile::frag_type& high,
    const thread GdnPair& key) {
  constexpr auto desc = matmul2d_descriptor(
      16,
      32,
      16,
      true,
      false,
      true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto a = op.template get_left_input_cooperative_tensor<float, float, float>();
  auto b = op.template get_right_input_cooperative_tensor<float, float, float>();
  auto c = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a)>,
      metal::remove_addrspace_t<decltype(b)>,
      float>();
  constexpr short elems = GdnTile::kElemsPerFrag;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < elems; ++i) {
    a[i] = low[i];
    b[i] = key.frag_at(0, 0)[i];
    b[elems + i] = key.frag_at(0, 1)[i];
    c[i] = state0[i];
    c[elems + i] = state1[i];
  }
  op.run(a, b, c);
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < elems; ++i) {
    a[i] = high[i];
  }
  op.run(a, b, c);
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < elems; ++i) {
    state0[i] = c[i];
    state1[i] = c[elems + i];
  }
}

template <
    typename InT,
    int Dk,
    int C,
    int Stride,
    bool Guarded,
    typename StageNext>
METAL_FUNC void gated_delta_update_state_nax(
    const threadgroup metal::vec<InT, 4>* k,
    const threadgroup float4* meta,
    GdnTile delta,
    thread GdnState<Dk>& state,
    StageNext stage_next) {
  const short row = mlx::steel::BaseNAXFrag::get_coord().y;
  const auto decay = gated_delta_row_coefficients(float2(
      meta[row].y, meta[row + mlx::steel::BaseNAXFrag::kElemRowsJump].y));
  gated_delta_scale_nax<Guarded>(delta, decay);
  const auto delta_low = gated_delta_split_nax<Guarded>(delta);
  GdnPair tile;
  STEEL_PRAGMA_UNROLL
  for (short d = 0; d < Dk; d += 32) {
    [[clang::always_inline]] stage_next(d);
    gated_delta_load_staged_rows(tile, k + d / 4, Stride);
    if constexpr (C == 16) {
      // Keep K and the FP32 accumulator resident across both compensation passes.
      gated_delta_accumulate_state_c16(
          state.frag_at(0, d / 16),
          state.frag_at(0, d / 16 + 1),
          delta_low.frag_at(0, 0),
          delta.frag_at(0, 0),
          tile);
    } else {
      MMA16x32x16(state, d / 16, delta_low, true, 0, tile, false, 0);
      MMA16x32x16(state, d / 16, delta, true, 0, tile, false, 0);
    }
  }
}

template <typename InT, int Dk, int Dv, int Hk, int Hv, int C>
METAL_FUNC void gated_delta_propagate_nax(
    const device InT* q,
    const device InT* k,
    const device InT* v,
    const device float* state_in,
    const device float* chunks,
    device float* state_cache,
    device InT* y,
    device float* state_out,
    threadgroup GdnPropagationChunk<InT, Dk, C>* scratch,
    int T,
    uint3 pos,
    uint tid) {
  const uint n = pos.z;
  const uint b = n / Hv;
  const uint hv = n % Hv;
  const uint hk = hv / (Hv / Hk);
  const uint dv = pos.y * 16;
  const int n_chunks = 1 + (T - 1) / C;
  q += (size_t(b) * T * Hk + hk) * Dk;
  k += (size_t(b) * T * Hk + hk) * Dk;
  v += (size_t(b) * T * Hv + hv) * Dv + dv;
  y += (size_t(b) * T * Hv + hv) * Dv + dv;
  const size_t state_offset = (size_t(n) * Dv + dv) * Dk;
  constexpr int matrix_size = GatedDeltaChunkData<C>::matrix_size();
  constexpr int record_size = GatedDeltaChunkData<C>::record_size();
  constexpr int stride = GdnPropagationChunk<InT, Dk, C>::stride;
  constexpr int meta_offset = GatedDeltaChunkData<C>::rows_offset() / 4;
  chunks += size_t(n) * n_chunks * record_size;

  GdnState<Dk> state;
  gated_delta_load_rows<false>(state, state_in + state_offset, Dk, 16);
  if (save_state_cache) {
    state_cache += (size_t(n) * n_chunks * Dv + dv) * Dk;
  }

  auto chunk = [&](const threadgroup GdnPropagationChunk<InT, Dk, C>& staged,
                   short rows,
                   auto bounded,
                   auto guarded,
                   auto stage_next) __attribute__((always_inline)) {
    constexpr bool Bounds = decltype(bounded)::value;
    constexpr bool Guarded = decltype(guarded)::value;
    const auto meta = staged.coeffs + meta_offset;

    GdnTile residual0, out0, coeff, delta0;
    gated_delta_project_nax<InT, Dk, Dv, Hv, stride, Bounds, Guarded>(
        staged.q, staged.k, v, meta, state, residual0, out0, rows);
    gated_delta_load_coeff<C>(coeff, staged.coeffs, 0);
    gated_delta_apply_inverse_nax<Guarded>(delta0, coeff, residual0);
    gated_delta_load_coeff<C>(coeff, staged.coeffs, matrix_size);
    MMA16x16x16(out0, 0, coeff, false, 0, delta0, false, 0);
    if constexpr (Bounds) {
      out0.store_rows(y, Hv * Dv, rows);
    } else {
      out0.store(y, Hv * Dv);
    }

    GdnTile delta1;
    if constexpr (C == 32) {
      if (!Bounds || rows > 16) {
        GdnTile residual1, out1;
        gated_delta_project_nax<InT, Dk, Dv, Hv, stride, Bounds, Guarded>(
            staged.q + 16 * stride,
            staged.k + 16 * stride,
            v + 16 * Hv * Dv,
            meta + 16,
            state,
            residual1,
            out1,
            rows - 16);
        GdnPair operands, coeffs;
        operands.frag_at(0, 0) = residual0.frag_at(0, 0);
        operands.frag_at(0, 1) = residual1.frag_at(0, 0);
        gated_delta_load_staged_rows(
            coeffs, staged.coeffs + 16 * 16 / 4, C / 4);
        gated_delta_apply_inverse_nax<Guarded>(delta1, coeffs, operands);

        operands.frag_at(0, 0) = delta0.frag_at(0, 0);
        operands.frag_at(0, 1) = delta1.frag_at(0, 0);
        gated_delta_load_staged_rows(
            coeffs, staged.coeffs + (matrix_size + 16 * 16) / 4, C / 4);
        MMA16x16x32(out1, 0, coeffs, false, 0, operands, false, 0);
        if constexpr (Bounds) {
          out1.store_rows(y + 16 * Hv * Dv, Hv * Dv, rows - 16);
        } else {
          out1.store(y + 16 * Hv * Dv, Hv * Dv);
        }
      }
    }

    gated_delta_scale_nax<Guarded>(state, GdnTile::frag_type(meta[0].w));
    gated_delta_update_state_nax<InT, Dk, C, stride, Guarded>(
        staged.k, meta, delta0, state, stage_next);
    if constexpr (C == 32) {
      if (!Bounds || rows > 16) {
        gated_delta_update_state_nax<InT, Dk, C, stride, Guarded>(
            staged.k + 16 * stride, meta + 16, delta1, state, stage_next);
      }
    }
  };

  int t = 0;
  int bank = 0;
  if constexpr (C == 16) {
    if (T >= C) {
      gated_delta_stage_c16_panel<false, InT, Dk, Hk>(
          scratch[0], q, k, chunks, tid, 0, C);
      gated_delta_stage_c16_panel<false, InT, Dk, Hk>(
          scratch[0], q, k, chunks, tid, 1, C);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  for (; t <= T - C; t += C) {
    if (save_state_cache) {
      gated_delta_store_state<Dk>(state, state_cache);
      state_cache += Dv * Dk;
    }
    threadgroup auto& staged = scratch[bank];
    if constexpr (C == 32) {
      gated_delta_stage_chunk<false, InT, Dk, Hk>(staged, q, k, chunks, tid, C);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool next_full = t <= T - 2 * C;
    auto stage_next = [&](short d) __attribute__((always_inline)) {
      if constexpr (C == 16) {
        if (next_full && (d == 0 || d == Dk / 2)) {
          gated_delta_stage_c16_panel<false, InT, Dk, Hk>(
              scratch[bank ^ 1],
              q + C * Hk * Dk,
              k + C * Hk * Dk,
              chunks + record_size,
              tid,
              d == 0 ? 0 : 1,
              C);
        }
      }
    };
    if (staged.coeffs[meta_offset + 1].w == 0.0f) {
      chunk(staged, C, metal::false_type{}, metal::false_type{}, stage_next);
    } else {
      chunk(staged, C, metal::false_type{}, metal::true_type{}, stage_next);
    }
    if constexpr (C == 16) {
      // Publish the next chunk after every SIMD group releases this bank.
      if (next_full) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      bank ^= 1;
    } else {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    q += C * Hk * Dk;
    k += C * Hk * Dk;
    v += C * Hv * Dv;
    y += C * Hv * Dv;
    chunks += record_size;
  }
  if (t < T) {
    if (save_state_cache) {
      gated_delta_store_state<Dk>(state, state_cache);
    }
    threadgroup auto& staged = scratch[bank];
    if constexpr (C == 16) {
      gated_delta_stage_c16_panel<true, InT, Dk, Hk>(
          staged, q, k, chunks, tid, 0, T - t);
      gated_delta_stage_c16_panel<true, InT, Dk, Hk>(
          staged, q, k, chunks, tid, 1, T - t);
    } else {
      gated_delta_stage_chunk<true, InT, Dk, Hk>(
          staged, q, k, chunks, tid, T - t);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    chunk(staged, T - t, metal::true_type{}, metal::true_type{}, [](short) {});
  }
  gated_delta_store_state<Dk>(state, state_out + state_offset);
}

template <typename InT, int Dk, int Dv, int Hk, int Hv, int C, int Ckpt>
METAL_FUNC void gated_delta_fused_nax_legacy(
    const device InT* q,
    const device InT* k,
    const device InT* v,
    const device float* state_in,
    const device float* g,
    const device float* beta,
    device InT* y,
    device float* state_out,
    constant int& T,
    device float* state_cache, // [B, Hv, n_ckpt, Dv, Dk]
    threadgroup GatedDeltaDecay* gamma_all,
    uint3 thread_position_in_grid,
    uint3 thread_position_in_threadgroup,
    uint thread_index_in_simdgroup) {
  auto n = thread_position_in_grid.z;
  auto b_idx = n / Hv;
  auto hv_idx = n % Hv;
  auto hk_idx = hv_idx / (Hv / Hk);

  auto dv_idx = thread_position_in_grid.y * 16;
  const short sg_id = thread_position_in_threadgroup.y; // 0..3

  const ushort simd_lane_id = __metal_get_thread_index_in_simdgroup(ushort());
  const short qid = simd_lane_id >> 2;
  const short fm = ((qid & 4) | ((simd_lane_id >> 1) & 3));

  // set up pointers
  // g: [B, T, Hv]
  auto g_ = g + size_t(b_idx) * T * Hv;

  // q, k: [B, T, Hk, Dk]
  auto q_ = q + size_t(b_idx) * T * Hk * Dk + hk_idx * Dk;
  auto k_ = k + size_t(b_idx) * T * Hk * Dk + hk_idx * Dk;

  // v, y: [B, T, Hv, Dv]
  y += size_t(b_idx) * T * Hv * Dv + hv_idx * Dv;
  auto v_ = v + size_t(b_idx) * T * Hv * Dv + hv_idx * Dv;
  auto beta_ = beta + size_t(b_idx) * T * Hv;

  // state_in, state_out: [B, Hv, Dv, Dk]
  auto i_state = state_in + (size_t(n) * Dv + dv_idx) * Dk;
  auto o_state = state_out + (size_t(n) * Dv + dv_idx) * Dk;

  device float* c_state = nullptr;
  if (save_state_cache) {
    const int n_chunks = 1 + (T - 1) / C;
    const int n_ckpt = 1 + (n_chunks - 1) / Ckpt;
    c_state = state_cache + (size_t(n) * n_ckpt * Dv + dv_idx) * Dk;
  }

  threadgroup GatedDeltaDecay* gamma = gamma_all + sg_id * C;

  float beta_fm[2];

  mlx::steel::NAXTile<float, 1, Dk / 16> S_tile;
  S_tile.load(i_state, Dk);

  mlx::steel::NAXTile<float, 1, 2> K_tile, Q_tile;
  mlx::steel::NAXTile<float, 1, Dk / 16> W_tile; // panel

  mlx::steel::NAXTile<float, 1, 1> V_tile;
  mlx::steel::NAXTile<float, 1, 1> U_tile;
  mlx::steel::NAXTile<float, 1, 1> WS_tile;
  mlx::steel::NAXTile<float, 1, 1> delta_tile;
  mlx::steel::NAXTile<float, 1, 1> tmp_tile;
  mlx::steel::NAXTile<float, 1, 1> QKt_tile;
  mlx::steel::NAXTile<float, 1, 1> out_tile;
  GdnTile Tinv_tile;

  mlx::steel::NAXTile<float, 1, 1> KKtK_tile, KKt_tile;

  // Which chunk process_chunk is on, so it knows whether this is a segment
  // boundary.
  int chunk_idx = 0;

  auto process_chunk = [&](const short valid_rows,
                           auto bounded_tag) __attribute__((always_inline)) {
    constexpr bool B = decltype(bounded_tag)::value;

    auto load_seq = [&](thread auto& tile, auto src, int ld) {
      if constexpr (B) {
        tile.load_rows(src, ld, valid_rows);
      } else {
        tile.load(src, ld);
      }
    };

    // Checkpoint the state entering this chunk before anything mutates it, on
    // segment boundaries only.
    if (save_state_cache && (chunk_idx % Ckpt) == 0) {
      S_tile.store(c_state, Dk);
      c_state += Dv * Dk;
    }

    const float gate = thread_index_in_simdgroup < uint(valid_rows)
        ? g_[thread_index_in_simdgroup * Hv + hv_idx]
        : 1.0f;
    const auto prefix = gated_delta_decay_prefix(gate);
    if (thread_index_in_simdgroup < C) {
      gamma[thread_index_in_simdgroup] = prefix;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    beta_fm[0] = (fm < valid_rows) ? beta_[fm * Hv + hv_idx] : 0.0f;
    const short fm1 = fm + mlx::steel::BaseNAXFrag::kElemRowsJump;
    beta_fm[1] = (fm1 < valid_rows) ? beta_[fm1 * Hv + hv_idx] : 0.0f;

    KKt_tile.clear();
    for (int kk = 0; kk < Dk; kk += 32) {
      load_seq(K_tile, k_ + kk, Dk * Hk);
      MMA16x16x32(KKt_tile, 0, K_tile, false, 0, K_tile, true, 0);
    }

    KKtK_tile = KKt_tile;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < GdnTile::kElemsPerFrag; ++i) {
      const auto coord = mlx::steel::BaseNAXFrag::get_coord(i);
      AT_NAX(KKtK_tile, i) = coord.x < coord.y && beta_fm[i >> 2] != 0.0f
          ? -beta_fm[i >> 2] *
              gated_delta_scale(
                  AT_NAX(KKtK_tile, i),
                  gated_delta_decay(gamma[coord.y], gamma[coord.x]))
          : 0.0f;
    }
    Tinv_tile = gated_delta_identity_nax();
    STEEL_PRAGMA_UNROLL
    for (short pivot = 0; pivot < C - 1; ++pivot) {
      gated_delta_eliminate_nax<true>(Tinv_tile, KKtK_tile, Tinv_tile, pivot);
    }

    const float2 entry_decay(
        gated_delta_decay(gamma[fm]), gated_delta_decay(gamma[fm1]));
    const auto decay = gated_delta_row_coefficients(entry_decay);
    const auto beta_decay = gated_delta_row_coefficients(
        float2(beta_fm[0], beta_fm[1]) * entry_decay);
    STEEL_PRAGMA_UNROLL
    for (short nn = 0; nn < Dk / 16; nn += 2) {
      load_seq(K_tile, k_ + nn * 16, Dk * Hk);
      gated_delta_scale_nax<true>(K_tile, beta_decay);
      MM16x32x16(W_tile, nn, Tinv_tile, false, 0, K_tile, false, 0);
    }

    load_seq(V_tile, v_ + dv_idx, Dv * Hv);
    gated_delta_scale_nax<true>(
        V_tile, gated_delta_row_coefficients(float2(beta_fm[0], beta_fm[1])));
    MM16x16x16(U_tile, 0, Tinv_tile, false, 0, V_tile, false, 0);

    WS_tile.clear();
    STEEL_PRAGMA_UNROLL
    for (short kk = 0; kk < Dk / 16; kk += 2) {
      MMA16x16x32(WS_tile, 0, W_tile, false, kk, S_tile, true, kk)
    }

    SUB_NAX(delta_tile, U_tile, WS_tile)

    QKt_tile.clear();
    tmp_tile.clear();
    for (int kk = 0; kk < Dk; kk += 32) {
      load_seq(Q_tile, q_ + kk, Hk * Dk);
      load_seq(K_tile, k_ + kk, Hk * Dk);
      MMA16x16x32(QKt_tile, 0, Q_tile, false, 0, K_tile, true, 0);
      gated_delta_scale_nax<true>(Q_tile, decay);
      MMA16x16x32(tmp_tile, 0, Q_tile, false, 0, S_tile, true, kk / 16);
    }

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < GdnTile::kElemsPerFrag; ++i) {
      const auto coord = mlx::steel::BaseNAXFrag::get_coord(i);
      AT_NAX(QKt_tile, i) = coord.x <= coord.y
          ? gated_delta_scale(
                AT_NAX(QKt_tile, i),
                gated_delta_decay(gamma[coord.y], gamma[coord.x]))
          : 0.0f;
    }
    out_tile = tmp_tile;
    MMA16x16x16(out_tile, 0, QKt_tile, false, 0, delta_tile, false, 0);

    STEEL_PRAGMA_UNROLL
    for (short _i = 0; _i < decltype(out_tile)::kElemsPerFrag; _i++) {
      const short2 _c = mlx::steel::BaseNAXFrag::get_coord(_i); // {fn, fm}
      const short _fn = _c.x;
      const short _fm = _c.y;
      if (_fm < valid_rows) {
        y[_fm * Hv * Dv + dv_idx + _fn] =
            static_cast<InT>(AT_NAX(out_tile, _i));
      }
    }

    const auto last = gamma[C - 1];
    gated_delta_scale_nax<true>(
        S_tile, GdnTile::frag_type(gated_delta_decay(last)));
    const auto exit_decay = gated_delta_row_coefficients(float2(
        gated_delta_decay(last, gamma[fm]),
        gated_delta_decay(last, gamma[fm1])));

    for (int kk = 0; kk < Dk; kk += 32) {
      load_seq(K_tile, k_ + kk, Hk * Dk);
      gated_delta_scale_nax<true>(K_tile, exit_decay);
      MMA16x32x16(S_tile, kk / 16, delta_tile, true, 0, K_tile, false, 0);
    }

    chunk_idx++;
  };

  int t = 0;
  for (; t <= T - C; t += C) {
    process_chunk(C, metal::false_type{});
    q_ += C * Hk * Dk;
    k_ += C * Hk * Dk;
    v_ += C * Hv * Dv;
    beta_ += C * Hv;
    y += C * Hv * Dv;
    g_ += C * Hv;
  }
  if (t < T) {
    process_chunk(short(T - t), metal::true_type{});
  }

  S_tile.store(o_state, Dk);
}

template <typename InT, int Dk, int Dv, int Hk, int Hv, int C, int Ckpt>
[[kernel]] void gated_delta_fused_nax(
    const device InT* q [[buffer(0)]],
    const device InT* k [[buffer(1)]],
    const device InT* v [[buffer(2)]],
    const device float* state_in [[buffer(3)]],
    const device float* g [[buffer(4)]],
    const device float* beta [[buffer(5)]],
    device InT* y [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    constant int& T [[buffer(8)]],
    device float* state_cache
    [[buffer(9), function_constant(save_state_cache)]],
    device float* chunks [[buffer(10)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
  if constexpr (Hv == 2 * Hk) {
    if (gated_delta_nax_stage == mlx::gdn::Prepare) {
      threadgroup float gram[2 * C * C];
      gated_delta_prepare_nax<InT, Dk, Hk, Hv, C>(
          q,
          k,
          g,
          beta,
          chunks,
          gram,
          T,
          thread_position_in_grid,
          thread_index_in_simdgroup,
          thread_position_in_threadgroup.y);
      return;
    }
    if constexpr (metal::is_same_v<InT, bfloat>) {
      if (gated_delta_nax_stage == mlx::gdn::Propagate) {
        threadgroup GdnPropagationChunk<InT, Dk, C> scratch[C == 16 ? 2 : 1];
        gated_delta_propagate_nax<InT, Dk, Dv, Hk, Hv, C>(
            q,
            k,
            v,
            state_in,
            chunks,
            state_cache,
            y,
            state_out,
            scratch,
            T,
            thread_position_in_grid,
            thread_position_in_threadgroup.y * 32 + thread_index_in_simdgroup);
        return;
      }
    }
  }

  if constexpr (C == 16) {
    threadgroup GatedDeltaDecay gamma_all[C * 4];
    gated_delta_fused_nax_legacy<InT, Dk, Dv, Hk, Hv, C, Ckpt>(
        q,
        k,
        v,
        state_in,
        g,
        beta,
        y,
        state_out,
        T,
        state_cache,
        gamma_all,
        thread_position_in_grid,
        thread_position_in_threadgroup,
        thread_index_in_simdgroup);
  }
}
