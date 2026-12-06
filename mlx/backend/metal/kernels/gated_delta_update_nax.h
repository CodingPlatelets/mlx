// Copyright © 2026 Apple Inc.
#pragma once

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

template <int C>
struct GatedDeltaChunkData {
  STEEL_CONST int matrix_size = C * (C + (C == 16 ? 4 : 16)) / 2;
  STEEL_CONST int rows_offset = 2 * matrix_size + (C == 16 ? 4 : 0);
  STEEL_CONST int record_size = rows_offset + 4 * C;
};

METAL_FUNC short gated_delta_causal_row4(short row, short col) {
  const short group = row / 4;
  return (8 * group + 4 * (row % 4)) * (group + 1) + col;
}

METAL_FUNC void gated_delta_store_causal16(
    const thread GdnTile& tile,
    device float* dst) {
  const auto p = mlx::steel::BaseNAXFrag::get_coord();
  constexpr short second = mlx::steel::BaseNAXFrag::kElemRowsJump;
  const auto vals = tile.frag_at(0, 0);
  if (p.x / 4 <= p.y / 4) {
    const auto offset = gated_delta_causal_row4(p.y, p.x);
    *reinterpret_cast<device float4*>(dst + offset) =
        float4(vals[0], vals[1], vals[2], vals[3]);
  }
  if (p.x / 4 <= (p.y + second) / 4) {
    const auto offset = gated_delta_causal_row4(p.y + second, p.x);
    *reinterpret_cast<device float4*>(dst + offset) =
        float4(vals[4], vals[5], vals[6], vals[7]);
  }
}

template <typename InT, int Dk, int Hk, int C>
METAL_FUNC void gated_delta_gram_nax(
    const device InT* q,
    const device InT* k,
    threadgroup float* gram,
    short rows,
    uint simdgroup) {
  const auto left = simdgroup == 0 ? k : q;
  STEEL_PRAGMA_UNROLL
  for (short r = 0; r < C; r += 16) {
    STEEL_PRAGMA_UNROLL
    for (short c = 0; c <= r; c += 16) {
      GdnTile product;
      product.clear();
      if (r < rows) {
        GdnPair lhs, rhs;
        STEEL_PRAGMA_UNROLL
        for (short d = 0; d < Dk; d += 32) {
          const auto kd = k + c * Hk * Dk + d;
          const auto ld = left + r * Hk * Dk + d;
          const bool full = rows >= r + 16;
          if (full) {
            rhs.load(kd, Hk * Dk);
          } else {
            rhs.load_rows(kd, Hk * Dk, rows - c);
          }
          if (simdgroup == 0 && r == c) {
            lhs = rhs;
          } else if (full) {
            lhs.load(ld, Hk * Dk);
          } else {
            lhs.load_rows(ld, Hk * Dk, rows - r);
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

// Six low bits count negative gates. The upper bits count zero gates.
METAL_FUNC float gated_delta_decay(float log_product, uint gates) {
  if (gates >= 64) {
    return 0.0f;
  }
  const float magnitude = metal::fast::exp(log_product);
  return (gates & 1) ? -magnitude : magnitude;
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

template <int C, int Row, int Col>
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
    AT_NAX(lower, i) = col < row && decay != 0.0f
        ? -row_beta * (decay * AT_NAX(lower, i))
        : 0.0f;
  }
  return lower;
}

// Inverse of BaseNAXFrag::get_coord() for a group of four columns.
METAL_FUNC ushort gated_delta_fragment_lane(short row, short col) {
  return ((row & 4) << 2) | ((row & 3) << 1) | (col & 8) | ((col >> 2) & 1);
}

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
  dst.lo = fma(float4(scale.x), pivot_row, dst.lo);
  dst.hi = fma(float4(scale.y), pivot_row, dst.hi);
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
  if constexpr (C == 16) {
    gated_delta_store_causal16(inverse, dst);
    gated_delta_store_causal16(qk, dst + GatedDeltaChunkData<C>::matrix_size);
  } else {
    const short ld = r == 0 ? 16 : C;
    const short block = r * 16 + c;
    inverse.store(dst + block, ld);
    qk.store(dst + GatedDeltaChunkData<C>::matrix_size + block, ld);
  }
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
  const uint n = b * Hv + hv;
  const uint chunk = pos.y / 2;
  const int t = chunk * C;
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
  const float prefix =
      simd_prefix_inclusive_sum(gate == 0 ? 0.0f : metal::fast::log(abs(gate)));
  const uint gates =
      simd_prefix_inclusive_sum(gate == 0 ? 64u : uint(gate < 0));
  const float beta_t = lane < uint(rows) ? beta[lane * Hv] : 0.0f;
  constexpr int matrix_size = GatedDeltaChunkData<C>::matrix_size;
  constexpr int record_size = GatedDeltaChunkData<C>::record_size;
  auto dst = chunks + (size_t(n) * n_chunks + chunk) * record_size;

  const auto lower0 =
      gated_delta_lower_nax<C, 0, 0>(gram, beta_t, prefix, gates);
  GdnTile inverse0 = gated_delta_identity_nax();
  // Forward substitution keeps the inverse in FP32 throughout the solve.
  STEEL_PRAGMA_UNROLL
  for (short pivot = 0; pivot < 15; ++pivot) {
    gated_delta_eliminate_nax(inverse0, lower0, inverse0, pivot);
  }
  if constexpr (C == 32) {
    const auto lower_cross =
        gated_delta_lower_nax<C, 16, 0>(gram, beta_t, prefix, gates);
    GdnTile cross;
    cross.clear();
    STEEL_PRAGMA_UNROLL
    for (short pivot = 0; pivot < 16; ++pivot) {
      gated_delta_eliminate_nax(cross, lower_cross, inverse0, pivot);
    }
    const auto lower1 =
        gated_delta_lower_nax<C, 16, 16>(gram, beta_t, prefix, gates);
    GdnTile inverse1 = gated_delta_identity_nax();
    STEEL_PRAGMA_UNROLL
    for (short pivot = 0; pivot < 15; ++pivot) {
      gated_delta_eliminate_nax(cross, lower1, cross, pivot);
      gated_delta_eliminate_nax(inverse1, lower1, inverse1, pivot);
    }
    gated_delta_store_coeff_nax<C>(cross, gram, dst, prefix, gates, 16, 0);
    gated_delta_store_coeff_nax<C>(inverse1, gram, dst, prefix, gates, 16, 16);
  }
  gated_delta_store_coeff_nax<C>(inverse0, gram, dst, prefix, gates, 0, 0);

  const float last = simd_shuffle(prefix, C - 1);
  const uint last_gates = simd_shuffle(gates, C - 1);
  if constexpr (C == 16) {
    if (lane == 0) {
      *reinterpret_cast<device float4*>(dst + 2 * matrix_size) = float4(0);
    }
  }
  if (lane < C) {
    auto row_data =
        reinterpret_cast<device float4*>(dst + GatedDeltaChunkData<C>::rows_offset);
    row_data[lane] = float4(
        gated_delta_decay(prefix, gates),
        gated_delta_decay(last - prefix, last_gates - gates),
        beta_t,
        gated_delta_decay(last, last_gates));
  }
}

template <bool Bounded, typename Tile, typename T>
METAL_FUNC void gated_delta_load_rows(
    thread Tile& tile,
    const device T* src,
    int stride,
    short rows) {
  if (!gated_delta_nax_vector_load) {
    if constexpr (Bounded) {
      tile.load_rows(src, stride, rows);
    } else {
      tile.load(src, stride);
    }
    return;
  }

  using InputVec = metal::vec<T, 4>;
  using Fragment = typename Tile::frag_type;
  const short2 coord = mlx::steel::BaseNAXFrag::get_coord();
  constexpr short second = mlx::steel::BaseNAXFrag::kElemRowsJump;
  mlx::steel::const_for_loop<0, Tile::kNumFrags, 1>([&](auto f) {
    const short col = coord.x + f.value * 16;
    float4 first(0);
    float4 last(0);
    if (!Bounded || coord.y < rows) {
      first = float4(*reinterpret_cast<const device InputVec*>(
          src + coord.y * stride + col));
    }
    if (!Bounded || coord.y + second < rows) {
      last = float4(*reinterpret_cast<const device InputVec*>(
          src + (coord.y + second) * stride + col));
    }
    tile.template frag_at<0, f.value>() =
        Fragment(first.x, first.y, first.z, first.w, last.x, last.y, last.z, last.w);
  });
}

template <int C>
METAL_FUNC void gated_delta_load_coeff(
    thread GdnTile& tile,
    const device float* chunks,
    int offset) {
  if constexpr (C == 16) {
    const auto p = mlx::steel::BaseNAXFrag::get_coord();
    constexpr short second = mlx::steel::BaseNAXFrag::kElemRowsJump;
    constexpr short zero = 2 * GatedDeltaChunkData<C>::matrix_size;
    const short first_offset = p.x / 4 <= p.y / 4
        ? offset + gated_delta_causal_row4(p.y, p.x)
        : zero;
    const short last_offset = p.x / 4 <= (p.y + second) / 4
        ? offset + gated_delta_causal_row4(p.y + second, p.x)
        : zero;
    const auto first =
        *reinterpret_cast<const device float4*>(chunks + first_offset);
    const auto last =
        *reinterpret_cast<const device float4*>(chunks + last_offset);
    tile.frag_at(0, 0) = GdnTile::frag_type(
        first.x, first.y, first.z, first.w, last.x, last.y, last.z, last.w);
  } else {
    gated_delta_load_rows<false>(tile, chunks + offset, 16, 16);
  }
}

METAL_FUNC GdnTile::frag_type gated_delta_row_coefficients(float2 rows) {
  return GdnTile::frag_type(
      rows.x, rows.x, rows.x, rows.x, rows.y, rows.y, rows.y, rows.y);
}

template <typename Tile>
METAL_FUNC void gated_delta_scale_nax(
    thread Tile& tile,
    typename Tile::frag_type scale) {
  mlx::steel::const_for_loop<0, Tile::kNumFrags, 1>([&](auto f) {
    tile.template frag_at<0, f.value>() *= scale;
  });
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

template <typename Tile>
METAL_FUNC Tile gated_delta_split_nax(thread Tile& tile) {
  using Bits = metal::vec<uint, Tile::kElemsPerFrag>;
  using Fragment = typename Tile::frag_type;
  Tile roundoff;
  mlx::steel::const_for_loop<0, Tile::kNumFrags, 1>([&](auto f) {
    thread auto& frag = tile.template frag_at<0, f.value>();
    const auto value = frag;
    const auto bits = as_type<Bits>(value);
    frag = as_type<Fragment>(bits & ~gated_delta_nax_low_bits);
    roundoff.template frag_at<0, f.value>() = value - frag;
  });
  return roundoff;
}

// Include the two first-order terms discarded by the relaxed product.
template <typename Tile>
METAL_FUNC void gated_delta_apply_inverse_nax(
    thread GdnTile& delta,
    Tile coeff,
    Tile residual) {
  const auto coeff_low = gated_delta_split_nax(coeff);
  const auto residual_low = gated_delta_split_nax(residual);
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

template <typename InT, int Dk, int Dv, int Hk, int Hv, bool Bounded>
METAL_FUNC void gated_delta_project_nax(
    const device InT* q,
    const device InT* k,
    const device InT* v,
    const device float4* meta,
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
  mlx::steel::const_for_loop<0, Dk, 32>([&](auto index) {
    constexpr int d = decltype(index)::value;
    GdnPair projected_state;
    projected_state.frag_at(0, 0) =
        gated_delta_round_nax(state.frag_at(0, d / 16));
    projected_state.frag_at(0, 1) =
        gated_delta_round_nax(state.frag_at(0, d / 16 + 1));
    gated_delta_load_rows<Bounded>(tile, k + d, Hk * Dk, rows);
    MMA16x16x32(ks, 0, tile, false, 0, projected_state, true, 0);
    gated_delta_load_rows<Bounded>(tile, q + d, Hk * Dk, rows);
    gated_delta_scale_nax(tile, decay);
    MMA16x16x32(out, 0, tile, false, 0, projected_state, true, 0);
  });
  gated_delta_load_rows<Bounded>(residual, v, Hv * Dv, rows);
  thread auto& panel = residual.frag_at(0, 0);
  panel = (panel - ks.frag_at(0, 0) * decay) * betas;
}

template <typename InT, int Dk, int Hk, bool Bounded>
METAL_FUNC void gated_delta_update_state_nax(
    const device InT* k,
    const device float4* meta,
    GdnTile delta,
    thread GdnState<Dk>& state,
    short rows) {
  const short row = mlx::steel::BaseNAXFrag::get_coord().y;
  const auto decay = gated_delta_row_coefficients(float2(
      meta[row].y,
      meta[row + mlx::steel::BaseNAXFrag::kElemRowsJump].y));
  gated_delta_scale_nax(delta, decay);
  const auto delta_low = gated_delta_split_nax(delta);
  GdnPair tile;
  mlx::steel::const_for_loop<0, Dk, 32>([&](auto index) {
    constexpr int d = decltype(index)::value;
    gated_delta_load_rows<Bounded>(tile, k + d, Hk * Dk, rows);
    MMA16x32x16(state, d / 16, delta_low, true, 0, tile, false, 0);
    MMA16x32x16(state, d / 16, delta, true, 0, tile, false, 0);
  });
}

template <typename InT, int Dk, int Dv, int Hk, int Hv, int C>
METAL_FUNC void gated_delta_propagate_nax(
    const device InT* q,
    const device InT* k,
    const device InT* v,
    const device float* state_in,
    const device float* chunks,
    device InT* y,
    device float* state_out,
    int T,
    uint3 pos) {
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
  constexpr int matrix_size = GatedDeltaChunkData<C>::matrix_size;
  constexpr int record_size = GatedDeltaChunkData<C>::record_size;
  chunks += size_t(n) * n_chunks * record_size;

  GdnState<Dk> state;
  gated_delta_load_rows<false>(state, state_in + state_offset, Dk, 16);

  auto chunk = [&](short rows, auto bounded) __attribute__((always_inline)) {
    constexpr bool Bounds = decltype(bounded)::value;
    const auto meta = reinterpret_cast<const device float4*>(
        chunks + GatedDeltaChunkData<C>::rows_offset);

    GdnTile residual0, out0, coeff, delta0;
    gated_delta_project_nax<InT, Dk, Dv, Hk, Hv, Bounds>(
        q, k, v, meta, state, residual0, out0, rows);
    gated_delta_load_coeff<C>(coeff, chunks, 0);
    gated_delta_apply_inverse_nax(delta0, coeff, residual0);
    gated_delta_load_coeff<C>(coeff, chunks, matrix_size);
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
        gated_delta_project_nax<InT, Dk, Dv, Hk, Hv, Bounds>(
            q + 16 * Hk * Dk,
            k + 16 * Hk * Dk,
            v + 16 * Hv * Dv,
            meta + 16,
            state,
            residual1,
            out1,
            rows - 16);
        GdnPair operands, coeffs;
        operands.frag_at(0, 0) = residual0.frag_at(0, 0);
        operands.frag_at(0, 1) = residual1.frag_at(0, 0);
        gated_delta_load_rows<false>(coeffs, chunks + 16 * 16, C, 16);
        gated_delta_apply_inverse_nax(delta1, coeffs, operands);

        operands.frag_at(0, 0) = delta0.frag_at(0, 0);
        operands.frag_at(0, 1) = delta1.frag_at(0, 0);
        gated_delta_load_rows<false>(coeffs, chunks + matrix_size + 16 * 16, C, 16);
        MMA16x16x32(out1, 0, coeffs, false, 0, operands, false, 0);
        if constexpr (Bounds) {
          out1.store_rows(y + 16 * Hv * Dv, Hv * Dv, rows - 16);
        } else {
          out1.store(y + 16 * Hv * Dv, Hv * Dv);
        }
      }
    }

    gated_delta_scale_nax(state, GdnTile::frag_type(meta[0].w));
    gated_delta_update_state_nax<InT, Dk, Hk, Bounds>(k, meta, delta0, state, rows);
    if constexpr (C == 32) {
      if (!Bounds || rows > 16) {
        gated_delta_update_state_nax<InT, Dk, Hk, Bounds>(
            k + 16 * Hk * Dk, meta + 16, delta1, state, rows - 16);
      }
    }
  };

  int t = 0;
  for (; t + C <= T; t += C) {
    chunk(C, metal::false_type{});
    q += C * Hk * Dk;
    k += C * Hk * Dk;
    v += C * Hv * Dv;
    y += C * Hv * Dv;
    chunks += record_size;
  }
  if (t < T) {
    chunk(T - t, metal::true_type{});
  }
  state.store(state_out + state_offset, Dk);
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
    device float* chunk_mats, // [B, Hv, n_chunks, 3, 16, 16]
    device float* chunk_delta, // [B, Hv, n_chunks, C, Dv]
    threadgroup float* gamma_all,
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
  auto g_ = g + b_idx * T * Hv;

  // q, k: [B, T, Hk, Dk]
  auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
  auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;

  // v, y: [B, T, Hv, Dv]
  y += b_idx * T * Hv * Dv + hv_idx * Dv;
  auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
  auto beta_ = beta + b_idx * T * Hv;

  // state_in, state_out: [B, Hv, Dv, Dk]
  auto i_state = state_in + (n * Dv + dv_idx) * Dk;
  auto o_state = state_out + (n * Dv + dv_idx) * Dk;

  const int n_chunks = (T + C - 1) / C;
  const int n_ckpt = (n_chunks + Ckpt - 1) / Ckpt;
  auto c_state = state_cache + (n * n_ckpt * Dv + dv_idx) * Dk;

  auto o_chunk_mats = chunk_mats + n * n_chunks * 3 * 256;
  auto o_chunk_delta = chunk_delta + n * n_chunks * C * Dv + dv_idx;

  threadgroup float* gamma = gamma_all + sg_id * C;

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
  mlx::steel::NAXTile<float, 1, 1> Tinv_tile, P;

  mlx::steel::NAXTile<float, 1, 1> KKtK_tile, KKt_tile;

  mlx::steel::NAXTile<float, 1, 1> I_tile;
  STEEL_PRAGMA_UNROLL
  for (short _i = 0; _i < decltype(I_tile)::kElemsPerFrag; _i++) {
    const short2 _c = mlx::steel::BaseNAXFrag::get_coord(_i); /* {fn, fm} */
    const short _fn = _c.x;
    const short _fm = _c.y;
    AT_NAX(I_tile, _i) = (_fn == _fm) ? 1.0f : 0.0f;
  }
  mlx::steel::NAXTile<float, 1, 1> TMP_tile;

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

    float g_val = (thread_index_in_simdgroup < (uint)valid_rows)
        ? metal::fast::log(
              metal::max(
                  float(g_[thread_index_in_simdgroup * Hv + hv_idx]), 1e-6))
        : 0.0f;

    auto gamma_val = simd_prefix_inclusive_sum(g_val);
    if (thread_index_in_simdgroup < C) {
      gamma[thread_index_in_simdgroup] = static_cast<float>(gamma_val);
    }

    beta_fm[0] = (fm < valid_rows) ? beta_[fm * Hv + hv_idx] : 0.0f;
    const short fm1 = fm + mlx::steel::BaseNAXFrag::kElemRowsJump;
    beta_fm[1] = (fm1 < valid_rows) ? beta_[fm1 * Hv + hv_idx] : 0.0f;

    KKt_tile.clear();
    for (int kk = 0; kk < Dk; kk += 32) {
      load_seq(K_tile, k_ + kk, Dk * Hk);
      MMA16x16x32(KKt_tile, 0, K_tile, false, 0, K_tile, true, 0);
    }

    // KKt_raw is identical for every Dv tile of this chunk; only the first
    // tile needs to write it out for the vjp kernel to reuse.
    if (save_state_cache && dv_idx == 0) {
      KKt_tile.store(o_chunk_mats, 16);
    }

    KKtK_tile = KKt_tile;

    SCALE_TRIEQ_NAX1(KKtK_tile, beta_fm);
    SUB_NAX(Tinv_tile, I_tile, KKtK_tile);
    STEEL_PRAGMA_UNROLL
    for (int step = 0; step < 15; step++) {
      MM16x16x16(TMP_tile, 0, KKtK_tile, false, 0, Tinv_tile, false, 0);
      SUB_NAX(Tinv_tile, I_tile, TMP_tile);
    }

    // Same as KKt_raw: cache the pre-decay inverse before it is overwritten
    // below by the gamma-scaled (TUinv) version.
    if (save_state_cache && dv_idx == 0) {
      Tinv_tile.store(o_chunk_mats + 256, 16);
    }

    STEEL_PRAGMA_UNROLL
    for (short nn = 0; nn < Dk / 16; nn += 2) {
      load_seq(K_tile, k_ + nn * 16, Dk * Hk);
      SCALE_BETA_NAX(K_tile, beta_fm);
      MM16x32x16(W_tile, nn, Tinv_tile, false, 0, K_tile, false, 0);
    }
    SCALE_ROW_NAX(W_tile, gamma)

    SCALE_TRI_NAX(Tinv_tile, gamma)
    load_seq(V_tile, v_ + dv_idx, Dv * Hv);
    SCALE_BETA_NAX(V_tile, beta_fm);
    MM16x16x16(U_tile, 0, Tinv_tile, false, 0, V_tile, false, 0)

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
      SCALE_ROW_NAX(Q_tile, gamma);
      MMA16x16x32(tmp_tile, 0, Q_tile, false, 0, S_tile, true, kk / 16);
    }

    if (save_state_cache) {
      if (dv_idx == 0) {
        QKt_tile.store(o_chunk_mats + 512, 16);
      }
      // Every Dv tile stores its own slice.
      delta_tile.store(o_chunk_delta, Dv);
      o_chunk_mats += 3 * 256;
      o_chunk_delta += C * Dv;
    }

    // Output path runs unconditionally: the forward serves both inference and
    // the training save, so y and state_out are always needed.
    SCALE_TRI_NAX(QKt_tile, gamma)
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

    SCALE_NAX(S_tile, metal::fast::exp(gamma[C - 1]));

    for (int kk = 0; kk < Dk; kk += 32) {
      load_seq(K_tile, k_ + kk, Hk * Dk);
      SCALE2_NAX(K_tile, gamma);
      MMA16x32x16(S_tile, kk / 16, delta_tile, true, 0, K_tile, false, 0);
    }

    chunk_idx++;
  };

  int t = 0;
  for (; t + C <= T; t += C) {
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
    device float* state_cache [[buffer(9)]], // [B, Hv, n_ckpt, Dv, Dk]
    device float* chunk_mats [[buffer(10)]], // [B, Hv, n_chunks, 3, 16, 16]
    device float* chunk_delta [[buffer(11)]], // [B, Hv, n_chunks, C, Dv]
    uint3 thread_position_in_grid [[thread_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
  if constexpr (Hv == 2 * Hk) {
    if (gated_delta_nax_stage == 1) {
      threadgroup float gram[2 * C * C];
      gated_delta_prepare_nax<InT, Dk, Hk, Hv, C>(
          q,
          k,
          g,
          beta,
          chunk_mats,
          gram,
          T,
          thread_position_in_grid,
          thread_index_in_simdgroup,
          thread_position_in_threadgroup.y);
      return;
    }
    if (gated_delta_nax_stage == 2) {
      gated_delta_propagate_nax<InT, Dk, Dv, Hk, Hv, C>(
          q, k, v, state_in, chunk_mats, y, state_out, T, thread_position_in_grid);
      return;
    }
  }

  if constexpr (C == 16) {
    threadgroup float gamma_all[C * 4];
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
        chunk_mats,
        chunk_delta,
        gamma_all,
        thread_position_in_grid,
        thread_position_in_threadgroup,
        thread_index_in_simdgroup);
  }
}
