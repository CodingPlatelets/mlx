#pragma once

#include <metal_stdlib>
#include "mlx/backend/metal/kernels/gated_delta_decay.h"
#include "mlx/backend/metal/kernels/utils.h"

constant bool save_state [[function_constant(200)]];
constant bool vectorized_g [[function_constant(201)]];
constant bool gated_delta_vector_load [[function_constant(202)]];
constant ushort gated_delta_decode_steps [[function_constant(203)]];

#define AT(TILE, IDX) TILE.thread_elements()[IDX]
#define SUB(TILE0, TILE1, TILE2)                \
  {                                             \
    AT(TILE0, 0) = AT(TILE1, 0) - AT(TILE2, 0); \
    AT(TILE0, 1) = AT(TILE1, 1) - AT(TILE2, 1); \
  }
#define ADD(TILE0, TILE1, TILE2)                \
  {                                             \
    AT(TILE0, 0) = AT(TILE1, 0) + AT(TILE2, 0); \
    AT(TILE0, 1) = AT(TILE1, 1) + AT(TILE2, 1); \
  }
#define FMA(TILE0, S, TILE1, TILE2)                                     \
  {                                                                     \
    AT(TILE0, 0) =                                                      \
        (S) == 0.0f ? AT(TILE2, 0) : (S) * AT(TILE1, 0) + AT(TILE2, 0); \
    AT(TILE0, 1) =                                                      \
        (S) == 0.0f ? AT(TILE2, 1) : (S) * AT(TILE1, 1) + AT(TILE2, 1); \
  }

#define SCALE(TILE0, S)                                \
  {                                                    \
    AT(TILE0, 0) = gated_delta_scale(AT(TILE0, 0), S); \
    AT(TILE0, 1) = gated_delta_scale(AT(TILE0, 1), S); \
  }
#define SCALE2(TILE0, S0, S1)                           \
  {                                                     \
    AT(TILE0, 0) = gated_delta_scale(AT(TILE0, 0), S0); \
    AT(TILE0, 1) = gated_delta_scale(AT(TILE0, 1), S1); \
  }
#define SCALE_TRI(TILE0, S0, S1)                                            \
  {                                                                         \
    AT(TILE0, 0) = fn > fm ? 0.f : gated_delta_scale(AT(TILE0, 0), S0);     \
    AT(TILE0, 1) = fn + 1 > fm ? 0.f : gated_delta_scale(AT(TILE0, 1), S1); \
  }
#define SCALE_TRIEQ(TILE0, S0, S1)                                           \
  {                                                                          \
    AT(TILE0, 0) = fn >= fm ? 0.f : gated_delta_scale(AT(TILE0, 0), S0);     \
    AT(TILE0, 1) = fn + 1 >= fm ? 0.f : gated_delta_scale(AT(TILE0, 1), S1); \
  }

// lambdas are not supported in metal 14 so porting to macros.

// non transposed
#define LOAD_M(M, SRC, LD, B)                                                  \
  if constexpr (B) {                                                           \
    AT(M, 0) =                                                                 \
        static_cast<float>((fm < valid_rows) ? ((SRC)[fm * (LD) + fn]) : 0.f); \
    AT(M, 1) = static_cast<float>(                                             \
        (fm < valid_rows) ? ((SRC)[fm * (LD) + fn + 1]) : 0.f);                \
  } else {                                                                     \
    AT(M, 0) = static_cast<float>((SRC)[fm * (LD) + fn]);                      \
    AT(M, 1) = static_cast<float>((SRC)[fm * (LD) + fn + 1]);                  \
  }

// transposed load: sequence is the column -> mask fn / fn+1
#define LOAD_MT(M, SRC, LD, B)                                                 \
  if constexpr (B) {                                                           \
    AT(M, 0) =                                                                 \
        static_cast<float>((fn < valid_rows) ? ((SRC)[fn * (LD) + fm]) : 0.f); \
    AT(M, 1) = static_cast<float>(                                             \
        (fn + 1 < valid_rows) ? ((SRC)[(fn + 1) * (LD) + fm]) : 0.f);          \
  } else {                                                                     \
    AT(M, 0) = static_cast<float>((SRC)[fn * (LD) + fm]);                      \
    AT(M, 1) = static_cast<float>((SRC)[(fn + 1) * (LD) + fm]);                \
  }

#define PROCESS_CHUNK_SG(B, S_tile, VALID)                                     \
  {                                                                            \
    const short valid_rows = (VALID);                                          \
                                                                               \
    const float gate = thread_index_in_simdgroup < uint(valid_rows)            \
        ? g_[thread_index_in_simdgroup * Hv + hv_idx]                          \
        : 1.0f;                                                                \
    const auto prefix = gated_delta_decay_prefix(gate);                        \
    if (thread_index_in_simdgroup < C) {                                       \
      gamma[thread_index_in_simdgroup] = prefix;                               \
    }                                                                          \
    simdgroup_barrier(mem_flags::mem_threadgroup);                             \
                                                                               \
    const float gamma_fm = gated_delta_decay(gamma[fm]);                       \
    const float gamma_fmdfn = gated_delta_decay(gamma[fm], gamma[fn]);         \
    const float gamma_fmdfn1 = gated_delta_decay(gamma[fm], gamma[fn + 1]);    \
    const float gamma_Cdfn = gated_delta_decay(gamma[C - 1], gamma[fn]);       \
    const float gamma_Cdfn1 = gated_delta_decay(gamma[C - 1], gamma[fn + 1]);  \
    const float gamma_C = gated_delta_decay(gamma[C - 1]);                     \
                                                                               \
    if (save_state) {                                                          \
      for (int kk = 0; kk < Dk; kk += 8) {                                     \
        simdgroup_store(                                                       \
            S_tile[kk / 8], checkpoint + kk, Dk, ulong2(0, 0), true);          \
      }                                                                        \
      checkpoint += Dv * Dk;                                                   \
    }                                                                          \
                                                                               \
    float beta_fm = (fm < valid_rows) ? beta_[fm * Hv + hv_idx] : 0.0f;        \
                                                                               \
    KKt_tile = make_filled_simdgroup_matrix<float, 8>(0.f);                    \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int kk = 0; kk < Dk; kk += 8) {                                       \
      LOAD_M(K_tile, k_ + kk, Dk * Hk, B)                                      \
      LOAD_MT(KT_tile, k_ + kk, Dk * Hk, B)                                    \
      simdgroup_multiply_accumulate(KKt_tile, K_tile, KT_tile, KKt_tile);      \
    }                                                                          \
                                                                               \
    KKtK_tile = KKt_tile;                                                      \
    SCALE_TRIEQ(KKtK_tile, beta_fm * gamma_fmdfn, beta_fm * gamma_fmdfn1)      \
                                                                               \
    simdgroup_float8x8 Tinv, P;                                                \
    AT(P, 0) = AT(KKtK_tile, 0);                                               \
    AT(P, 1) = AT(KKtK_tile, 1);                                               \
    SUB(Tinv, I_tile, KKtK_tile)                                               \
                                                                               \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int step = 1; (1 << step) < C; step++) {                              \
      simdgroup_multiply(P, P, P);                                             \
      simdgroup_multiply_accumulate(Tinv, Tinv, P, Tinv);                      \
    }                                                                          \
                                                                               \
    WS_tile = make_filled_simdgroup_matrix<float, 8>(0.f);                     \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int kk = 0; kk < Dk; kk += 8) {                                       \
      LOAD_M(K_tile, k_ + kk, Dk * Hk, B)                                      \
      SCALE(K_tile, beta_fm * gamma_fm)                                        \
      simdgroup_multiply(W_tile, Tinv, K_tile);                                \
      simdgroup_multiply_accumulate(WS_tile, W_tile, S_tile[kk / 8], WS_tile); \
    }                                                                          \
                                                                               \
    LOAD_M(V_tile, v_ + dv_idx, Dv * Hv, B)                                    \
    SCALE(V_tile, beta_fm)                                                     \
    simdgroup_multiply(U_tile, Tinv, V_tile);                                  \
    SUB(delta_tile, U_tile, WS_tile)                                           \
                                                                               \
    tmp_tile = make_filled_simdgroup_matrix<float, 8>(0.f);                    \
    QKt_tile = make_filled_simdgroup_matrix<float, 8>(0.f);                    \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int kk = 0; kk < Dk; kk += 8) {                                       \
      LOAD_M(Q_tile, q_ + kk, Hk * Dk, B)                                      \
      LOAD_MT(K_tile, k_ + kk, Hk * Dk, B)                                     \
      simdgroup_multiply_accumulate(QKt_tile, Q_tile, K_tile, QKt_tile);       \
      SCALE(Q_tile, gamma_fm)                                                  \
      simdgroup_multiply_accumulate(                                           \
          tmp_tile, Q_tile, S_tile[kk / 8], tmp_tile);                         \
    }                                                                          \
                                                                               \
    SCALE_TRI(QKt_tile, gamma_fmdfn, gamma_fmdfn1)                             \
                                                                               \
    simdgroup_multiply_accumulate(out_tile, QKt_tile, delta_tile, tmp_tile);   \
                                                                               \
    if (fm < valid_rows) {                                                     \
      y[fm * Hv * Dv + dv_idx + fn] = static_cast<InT>(AT(out_tile, 0));       \
      y[fm * Hv * Dv + dv_idx + fn + 1] = static_cast<InT>(AT(out_tile, 1));   \
    }                                                                          \
                                                                               \
    MLX_MTL_PRAGMA_UNROLL                                                      \
    for (int kk = 0; kk < Dk; kk += 8) {                                       \
      LOAD_MT(K_tile, k_ + kk, Hk * Dk, B)                                     \
      SCALE2(K_tile, gamma_Cdfn, gamma_Cdfn1)                                  \
      simdgroup_multiply(KD_tile, K_tile, delta_tile);                         \
      FMA(S_tile[kk / 8], gamma_C, S_tile[kk / 8], KD_tile)                    \
    }                                                                          \
  }

template <typename InT, int Dk, int Dv, int Hk, int Hv, int C>
[[kernel]] void gated_delta_fused_chunk(
    const device InT* q [[buffer(0)]],
    const device InT* k [[buffer(1)]],
    const device InT* v [[buffer(2)]],
    const device float* state_in [[buffer(3)]],
    const device float* g [[buffer(4)]],
    const device float* beta [[buffer(5)]],
    device InT* y [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    constant int& T [[buffer(8)]],
    device float* state_cache [[buffer(9), function_constant(save_state)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
  auto n = thread_position_in_grid.z;
  auto b_idx = n / Hv;
  auto hv_idx = n % Hv;
  auto hk_idx = hv_idx / (Hv / Hk);

  const short qid = thread_index_in_simdgroup / 4;
  const short fm = (qid & 4) +
      ((thread_index_in_simdgroup / 2) % 4); // row coordinate of the held tile
  const short fn = (qid & 2) * 2 +
      (thread_index_in_simdgroup % 2) * 2; // column coordinate of the held tile

  auto dv_idx = thread_position_in_grid.y * 8;
  const short sg_id = thread_position_in_threadgroup.y; // 0..3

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

  simdgroup_float8x8 S_tile[Dk / 8];

  // simdgroup matrices
  simdgroup_float8x8 V_tile, K_tile, KT_tile, Q_tile;
  simdgroup_float8x8 W_tile, U_tile;
  simdgroup_float8x8 WS_tile;
  simdgroup_float8x8 delta_tile;
  simdgroup_float8x8 tmp_tile;
  simdgroup_float8x8 QKt_tile;
  simdgroup_float8x8 out_tile;
  simdgroup_float8x8 KD_tile;

  // tiles for WY form computation
  simdgroup_float8x8 KKtK_tile, KKt_tile;

  threadgroup GatedDeltaDecay gamma_all[C * 4];
  threadgroup GatedDeltaDecay* gamma = gamma_all + sg_id * C;
  device float* checkpoint = nullptr;
  if (save_state) {
    const int n_chunks = 1 + (T - 1) / C;
    checkpoint = state_cache + (size_t(n) * n_chunks * Dv + dv_idx) * Dk;
  }

  simdgroup_float8x8 I_tile = make_filled_simdgroup_matrix<float, 8>(0.f);
  AT(I_tile, 0) = (fm == fn) ? 1.0f : 0.0f;
  AT(I_tile, 1) = (fm == fn + 1) ? 1.0f : 0.0f;

  // load initial state into registers
  for (int kk = 0; kk < Dk; kk += 8) {
    simdgroup_load(S_tile[kk / 8], i_state + kk, Dk, ulong2(0, 0), true);
  }

  int t = 0;
  MLX_MTL_PRAGMA_UNROLL
  for (; t <= T - C; t += C) {
    PROCESS_CHUNK_SG(false, S_tile, C);
    q_ += C * Hk * Dk;
    k_ += C * Hk * Dk;
    v_ += C * Hv * Dv;
    beta_ += C * Hv;
    y += C * Hv * Dv;
    g_ += C * Hv;
  }
  if (t < T) {
    PROCESS_CHUNK_SG(true, S_tile, short(T - t));
  }

  MLX_MTL_PRAGMA_UNROLL
  for (int kk = 0; kk < Dk; kk += 8) {
    simdgroup_store(S_tile[kk / 8], o_state + kk, Dk, ulong2(0, 0), true);
  }
}

METAL_FUNC float gated_delta_dot4(float4 a, float4 b) {
  float dot = 0.0f;
  dot += a.x * b.x;
  dot += a.y * b.y;
  dot += a.z * b.z;
  dot += a.w * b.w;
  return simd_sum(dot);
}

template <int Step, int QKStride, int VStride, int GateStride, typename InT>
METAL_FUNC void gated_delta_decode_pair_step(
    thread float4& state0,
    thread float4& state1,
    const device InT* q,
    const device InT* k,
    const device InT* v,
    const device float* g,
    const device float* beta,
    device InT* y,
    bool write) {
  using InputVec = metal::vec<InT, 4>;
  const auto key =
      float4(*reinterpret_cast<const device InputVec*>(k + Step * QKStride));
  const auto query =
      float4(*reinterpret_cast<const device InputVec*>(q + Step * QKStride));
  const float gate = g[Step * GateStride];
  const float beta_t = beta[Step * GateStride];
  const auto value = v + Step * VStride;
  state0 *= gate;
  state1 *= gate;
  const float kv0 = gated_delta_dot4(state0, key);
  const float kv1 = gated_delta_dot4(state1, key);
  const float delta0 = (static_cast<float>(value[0]) - kv0) * beta_t;
  const float delta1 = (static_cast<float>(value[1]) - kv1) * beta_t;
  state0 += key * delta0;
  state1 += key * delta1;
  const float out0 = gated_delta_dot4(state0, query);
  const float out1 = gated_delta_dot4(state1, query);
  if (write) {
    using OutputVec = metal::vec<InT, 2>;
    *reinterpret_cast<device OutputVec*>(y + Step * VStride) =
        OutputVec(static_cast<InT>(out0), static_cast<InT>(out1));
  }
}

template <typename InT, int Dk, int Dv, int Hk, int Hv, int Ckpt, int Rows>
METAL_FUNC void gated_delta_seq_rows(
    const device InT* q,
    const device InT* k,
    const device InT* v,
    const device float* state_in,
    const device float* g,
    const device float* beta,
    device InT* y,
    device float* state_out,
    int T,
    device float* state_cache,
    uint3 pos) {
  auto n = pos.z;
  auto b_idx = n / Hv;
  auto hv_idx = n % Hv;
  auto hk_idx = hv_idx / (Hv / Hk);
  constexpr int n_per_t = Dk / 32;

  // q, k: [B, T, Hk, Dk]
  auto q_ = q + size_t(b_idx) * T * Hk * Dk + hk_idx * Dk;
  auto k_ = k + size_t(b_idx) * T * Hk * Dk + hk_idx * Dk;

  // v, y: [B, T, Hv, Dv]
  auto v_ = v + size_t(b_idx) * T * Hv * Dv + hv_idx * Dv;
  y += size_t(b_idx) * T * Hv * Dv + hv_idx * Dv;

  auto dk_idx = pos.x;
  auto dv_idx = pos.y * Rows;

  // state_in, state_out: [B, Hv, Dv, Dk]
  auto i_state = state_in + (size_t(n) * Dv + dv_idx) * Dk;
  auto o_state = state_out + (size_t(n) * Dv + dv_idx) * Dk;

  using StateVec = metal::vec<float, n_per_t>;
  using InputVec = metal::vec<InT, n_per_t>;

  auto g_ = g +
      (vectorized_g ? (size_t(b_idx) * T * Hv * Dk) : (size_t(b_idx) * T * Hv));
  auto beta_ = beta + size_t(b_idx) * T * Hv;

  if constexpr (Rows == 2) {
    auto state0 = reinterpret_cast<const device float4*>(i_state)[dk_idx];
    auto state1 = reinterpret_cast<const device float4*>(i_state + Dk)[dk_idx];
    const auto q_lane = q_ + n_per_t * dk_idx;
    const auto k_lane = k_ + n_per_t * dk_idx;
    const auto v_pair = v_ + dv_idx;
    const auto gate = g_ + hv_idx;
    const auto beta_head = beta_ + hv_idx;
    auto dst = y + dv_idx;
    const bool write = dk_idx == 0;
    gated_delta_decode_pair_step<0, Hk * Dk, Hv * Dv, Hv>(
        state0, state1, q_lane, k_lane, v_pair, gate, beta_head, dst, write);
    if (gated_delta_decode_steps >= 2) {
      gated_delta_decode_pair_step<1, Hk * Dk, Hv * Dv, Hv>(
          state0, state1, q_lane, k_lane, v_pair, gate, beta_head, dst, write);
    }
    if (gated_delta_decode_steps >= 3) {
      gated_delta_decode_pair_step<2, Hk * Dk, Hv * Dv, Hv>(
          state0, state1, q_lane, k_lane, v_pair, gate, beta_head, dst, write);
    }
    if (gated_delta_decode_steps >= 4) {
      gated_delta_decode_pair_step<3, Hk * Dk, Hv * Dv, Hv>(
          state0, state1, q_lane, k_lane, v_pair, gate, beta_head, dst, write);
    }
    reinterpret_cast<device float4*>(o_state)[dk_idx] = state0;
    reinterpret_cast<device float4*>(o_state + Dk)[dk_idx] = state1;
  } else {
    StateVec state;
    if (gated_delta_vector_load) {
      state = reinterpret_cast<const device StateVec*>(i_state)[dk_idx];
    } else {
      MLX_MTL_PRAGMA_UNROLL
      for (int i = 0; i < n_per_t; ++i) {
        state[i] = i_state[n_per_t * dk_idx + i];
      }
    }

    const int n_ckpt = 1 + (T - 1) / Ckpt;
    for (int t = 0; t < T; ++t) {
      StateVec key, query;
      if (gated_delta_vector_load) {
        key = StateVec(reinterpret_cast<const device InputVec*>(k_)[dk_idx]);
        query = StateVec(reinterpret_cast<const device InputVec*>(q_)[dk_idx]);
      } else {
        MLX_MTL_PRAGMA_UNROLL
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          key[i] = static_cast<float>(k_[s_idx]);
          query[i] = static_cast<float>(q_[s_idx]);
        }
      }

      // The backward pass replays from the state before this step.
      if (save_state && (t % Ckpt) == 0) {
        auto c_state =
            state_cache + ((size_t(n) * n_ckpt + t / Ckpt) * Dv + dv_idx) * Dk;
        for (int i = 0; i < n_per_t; ++i) {
          c_state[n_per_t * dk_idx + i] = state[i];
        }
      }

      float kv_mem = 0.0f;
      MLX_MTL_PRAGMA_UNROLL
      for (int i = 0; i < n_per_t; ++i) {
        auto s_idx = n_per_t * dk_idx + i;
        auto g_idx = vectorized_g ? (hv_idx * Dk + s_idx) : hv_idx;
        state[i] = state[i] * g_[g_idx];
        kv_mem += state[i] * key[i];
      }
      kv_mem = simd_sum(kv_mem);

      auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];
      float out = 0.0f;
      MLX_MTL_PRAGMA_UNROLL
      for (int i = 0; i < n_per_t; ++i) {
        state[i] = state[i] + key[i] * delta;
        out += state[i] * query[i];
      }
      out = simd_sum(out);
      if (dk_idx == 0) {
        y[dv_idx] = static_cast<InT>(out);
      }
      q_ += Hk * Dk;
      k_ += Hk * Dk;
      v_ += Hv * Dv;
      y += Hv * Dv;
      g_ += vectorized_g ? (Hv * Dk) : Hv;
      beta_ += Hv;
    }

    if (gated_delta_vector_load) {
      reinterpret_cast<device StateVec*>(o_state)[dk_idx] = state;
    } else {
      MLX_MTL_PRAGMA_UNROLL
      for (int i = 0; i < n_per_t; ++i) {
        o_state[n_per_t * dk_idx + i] = state[i];
      }
    }
  }
}

template <typename InT, int Dk, int Dv, int Hk, int Hv, int Ckpt>
[[kernel]] void gated_delta_seq(
    const device InT* q [[buffer(0)]],
    const device InT* k [[buffer(1)]],
    const device InT* v [[buffer(2)]],
    const device float* state_in [[buffer(3)]],
    const device float* g [[buffer(4)]],
    const device float* beta [[buffer(5)]],
    device InT* y [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    constant int& T [[buffer(8)]],
    device float* state_cache [[buffer(9), function_constant(save_state)]],
    uint3 pos [[thread_position_in_grid]]) {
  if (gated_delta_decode_steps) {
    gated_delta_seq_rows<InT, Dk, Dv, Hk, Hv, Ckpt, 2>(
        q, k, v, state_in, g, beta, y, state_out, T, state_cache, pos);
  } else {
    gated_delta_seq_rows<InT, Dk, Dv, Hk, Hv, Ckpt, 1>(
        q, k, v, state_in, g, beta, y, state_out, T, state_cache, pos);
  }
}
