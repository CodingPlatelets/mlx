// Copyright © 2024-26 Apple Inc.

#include "mlx/backend/metal/kernels/steel/attn/nax.h"
#include "mlx/backend/metal/kernels/steel/attn/params.h"
#include "mlx/backend/metal/kernels/steel/attn/transforms.h"
#include "mlx/backend/metal/kernels/steel/utils.h"

using namespace mlx::steel;

///////////////////////////////////////////////////////////////////////////////
// Attention kernels
///////////////////////////////////////////////////////////////////////////////

constant bool align_Q [[function_constant(200)]];
constant bool align_K [[function_constant(201)]];

constant bool has_mask [[function_constant(300)]];
constant bool do_causal [[function_constant(301)]];
constant bool has_sinks [[function_constant(302)]];
constant bool save_lse [[function_constant(303)]];
constant int window_size [[function_constant(304)]];
constant bool has_window = window_size > 0;

template <typename T>
struct TransformScale {
  T scale;
  METAL_FUNC TransformScale(T scale_) thread : scale(scale_) {}

  METAL_FUNC T apply(T x) const thread {
    return scale * x;
  }
};

struct MaxOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return metal::max(x, y);
  }
};

struct SumOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x + y;
  }
};

struct MulOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x * y;
  }
};

struct SubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x - y;
  }
};

struct ExpSubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return fast::exp2(x - y);
  }
};

struct DivOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x / y;
  }
};

template <typename Tile, typename T>
METAL_FUNC void load_attention_tile(
    thread Tile& tile,
    const device T* src,
    int stride,
    short rows,
    short cols = Tile::kCols) {
  if (cols != Tile::kCols) {
    tile.load_safe(src, stride, short2(cols, rows));
  } else if (rows != Tile::kRows) {
    tile.load_rows(src, stride, rows);
  } else {
    tile.load(src, stride);
  }
}

template <typename C, typename A, typename B>
METAL_FUNC void attention_mma_tail(
    thread BaseNAXFrag::dtype_frag_t<C>& accum,
    const thread BaseNAXFrag::dtype_frag_t<A>& a0,
    const thread BaseNAXFrag::dtype_frag_t<A>& a1,
    const thread BaseNAXFrag::dtype_frag_t<B>& b0,
    const thread BaseNAXFrag::dtype_frag_t<B>& b1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16,
      16,
      32,
      false,
      false,
      true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto a = op.template get_left_input_cooperative_tensor<A, B, C>();
  auto b = op.template get_right_input_cooperative_tensor<A, B, C>();
  auto c = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a)>,
      metal::remove_addrspace_t<decltype(b)>,
      C>();
  constexpr short elems = BaseNAXFrag::kElemsPerFrag;

  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < elems; ++i) {
    a[i] = a0[i];
    a[elems + i] = a1[i];
    b[i] = b0[i];
    b[elems + i] = b1[i];
    c[i] = accum[i];
  }
  op.run(a, b, c);
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < elems; ++i) {
    accum[i] = c[i];
  }
}

template <bool Static, int Count, int Step = 1, int Index = 0, typename F>
[[clang::always_inline]] METAL_FUNC void for_attention_frag(F body) {
  if constexpr (Static) {
    if constexpr (Index < Count) {
      [[clang::always_inline]] body(Index);
      for_attention_frag<true, Count, Step, Index + Step>(body);
    }
  } else {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < Count; i += Step) {
      body(i);
    }
  }
}

template <typename Op, typename T>
METAL_FUNC T attention_reduce_row(metal::vec<T, 4> row) {
  T acc = Op::apply(Op::apply(row.x, row.y), Op::apply(row.z, row.w));
  acc = Op::apply(acc, simd_shuffle_xor(acc, ushort(1)));
  return Op::apply(acc, simd_shuffle_xor(acc, ushort(8)));
}

template <typename Op, bool Static, typename Tile, typename Rows>
METAL_FUNC void attention_row_reduce(
    const thread Tile& tile,
    thread Rows& rows) {
  if constexpr (Static) {
    for_attention_frag<true, Tile::kTileCols>([&](short i) {
      auto f = tile.frag_at(0, i);
      rows.x = Op::apply(rows.x, attention_reduce_row<Op>(f.lo));
      rows.y = Op::apply(rows.y, attention_reduce_row<Op>(f.hi));
    });
  } else {
    tile.template row_reduce<Op>(rows);
  }
}

template <typename Op, bool Static, typename Tile, typename Rows>
METAL_FUNC void attention_row_bin_op(thread Tile& tile, thread Rows& rows) {
  if constexpr (Static) {
    for_attention_frag<true, Tile::kTileCols>([&](short i) {
      using row_type = metal::vec<typename Tile::elem_type, 4>;
      thread auto& f = tile.frag_at(0, i);
      f.lo = Op::apply(f.lo, row_type(rows.x));
      f.hi = Op::apply(f.hi, row_type(rows.y));
    });
  } else {
    tile.template row_bin_op<Op>(rows);
  }
}

// clang-format off
template <
    typename T,
    int BQ,
    int BK,
    int BD,
    int BV,
    int WM,
    int WN,
    typename MaskType = float,
    typename AccumType = float>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void attention_nax(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* O [[buffer(3)]],
    const constant AttnParams* params [[buffer(4)]],
    const constant AttnMaskParams* mask_params [[buffer(5), function_constant(has_mask)]],
    const device MaskType* mask [[buffer(6), function_constant(has_mask)]],
    const device T* sinks [[buffer(7), function_constant(has_sinks)]],
    device float* lse [[buffer(8), function_constant(save_lse)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) { // clang-format on

  // Pacifying compiler
  (void)lid;
  (void)simd_lane_id;

  // Move to correct block
  ulong3 tidl{tid.x, tid.y, tid.z};

  Q += tidl.z * params->Q_strides[0] + // Batch
      tidl.y * params->Q_strides[1] + // Head
      tidl.x * BQ * params->Q_strides[2]; // Sequence

  ulong kv_head_idx = int(tid.y) / params->gqa_factor;
  K += tidl.z * params->K_strides[0] + // Batch
      kv_head_idx * params->K_strides[1]; // Head

  V += tidl.z * params->V_strides[0] + // Batch
      kv_head_idx * params->V_strides[1]; // Head

  O += tidl.z * params->O_strides[0] + // Batch
      tidl.y * params->O_strides[1] + // Head
      tidl.x * BQ * params->O_strides[2]; // Sequence

  if (save_lse) {
    // [B, H, qL], contiguous.
    lse += tidl.z * params->H * params->qL + // Batch
        tidl.y * params->qL + // Head
        tidl.x * BQ; // Sequence
  }

  if (has_mask) {
    mask += tidl.z * mask_params->M_strides[0] + // Batch
        tidl.y * mask_params->M_strides[1]; // Head
  }

  const metal::uniform<float> scale2 =
      make_uniform(params->scale) * make_uniform(1.44269504089f);

  // Prepare MMA tiles
  constexpr short kU = 16;

  constexpr int kNWarps = WM * WN;
  static_assert(
      BQ >= (kNWarps * kU) && BQ % (kNWarps * kU) == 0,
      "Each simdgroup must host atleast 1 simdgroup matrix along Q sequence.");

  // Q seq frags per warp
  constexpr int TQ = BQ / (kNWarps * kU);
  // HeadDim frags (all warps load the same frags)
  constexpr int TD = BD / kU;
  constexpr int TV = BV / kU;
  constexpr bool narrow_head = BD == 80 && BV == 80;
  static_assert(
      BD % kU == 0 && (BV % (2 * kU) == 0 || narrow_head),
      "Invalid head dimensions");
  // KV seq frags per warp
  constexpr short TK = BK / kU;

  static_assert(TQ == 1, "Check TQ");
  using otile_t = NAXTile<AccumType, TQ, TV>;
  otile_t Otile;

  for_attention_frag<narrow_head, TV>([&](short id) {
    Otile.frag_at(0, id) = typename otile_t::frag_type(0);
  });

  // Prepare mma tile offsets
  const short tm = kU * TQ * simd_group_id;
  Q += tm * int(params->Q_strides[2]);

  const short2 simd_coord = otile_t::NAXFrag_t::get_coord();
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;

  // Init row reduction variables
  constexpr short kRowsPT = otile_t::kRowsPerThread;

  metal::vec<AccumType, kRowsPT> max_score;
  metal::vec<AccumType, kRowsPT> sum_score{0};

  // Init to -Inf
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = Limits<AccumType>::finite_min;
  }

  if (has_sinks) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      max_score[i] = M_LOG2E_F * static_cast<AccumType>(sinks[tidl.y]);
      sum_score[i] = 1;
    }
  }

  int kb_lim = params->NK;
  int kb_min_causal = params->NK;

  // Blocks before this are ignored
  int kb_start = 0;

  // First block with no masked block edge
  int kb_win_lo = 0;
  // Last block with no masked block edge
  int kb_win_hi = params->NK;

  // Query positions covered by this block are [q_min, q_max)
  const int q_max = (tid.x + 1) * BQ + params->qL_off;
  const int q_min = max(0, int(tid.x) * BQ + params->qL_off);

  if (do_causal) {
    kb_lim = (q_max + BK - 1) / BK;
    kb_lim = min(params->NK, kb_lim);

    kb_min_causal = (q_min / BK);
  } else if (has_window) {
    int k_max = q_max + window_size - 1;
    kb_lim = (k_max + BK - 1) / BK;
    kb_lim = min(params->NK, kb_lim);
  }

  if (has_window) {
    // The smallest k this block attends to is decided by the window
    int k_min = max(0, q_min - window_size + 1);
    kb_start = k_min / BK;

    // Move the K and V pointers to the first key block
    K += kb_start * BK * params->K_strides[2];
    V += kb_start * BK * params->V_strides[2];

    // All queries in the block [q_min, q_max) attend to
    // keys [common_k_min, common_k_max)
    auto common_k_min = max(0, q_max - window_size);
    auto common_k_max = q_min + window_size;
    kb_win_lo = (common_k_min + BK - 1) / BK;
    kb_win_hi = common_k_max / BK;
  }

  const bool is_last_bq = int(tid.x) == (params->NQ_aligned);
  // const bool is_last_tq = int(simd_group_id) >= (params->qL_rem / UQ);
  const bool is_last_q = is_last_bq;

  const short lim_rows_q = params->qL_rem - tm;
  const short lim_rows_k = params->kL_rem;
  const short head_tail = narrow_head ? params->D - (BD - kU) : kU;

  NAXTile<T, 1, TD> query;
  if constexpr (narrow_head) {
    const short rows = !align_Q && is_last_q ? lim_rows_q : kU;
    for_attention_frag<true, TD>([&](short id) {
      const short cols = id == TD - 1 ? head_tail : kU;
      NAXTile<T, 1, 1> Qtile;
      load_attention_tile(
          Qtile, Q + id * kU, int(params->Q_strides[2]), rows, cols);
      query.frag_at(0, id) = Qtile.frag_at(0, 0);
    });
  }

  // Loop over KV seq length
  for (int kb = kb_start; kb < kb_lim; kb++) {
    const int is_last_k = (kb == (params->NK_aligned));

    // Do S = Q @ K.T
    using stile_t = NAXTile<AccumType, TQ, TK>;
    stile_t Stile;

    for_attention_frag<narrow_head, TK>([&](short ik) {
      Stile.frag_at(0, ik) = typename stile_t::frag_type(0);
    });

    for_attention_frag<narrow_head, TK, 2>([&](short ik) {
      auto qk = [&](short id) {
        NAXTile<T, 1, 1> Qtile;
        NAXTile<T, 2, 1> Ktile;

        const int K_load_off = ik * kU * int(params->K_strides[2]) + id * kU;

        const short cols = narrow_head && id == TD - 1 ? head_tail : kU;
        const short rows_k =
            !align_K && is_last_k ? lim_rows_k - ik * kU : 2 * kU;
        if constexpr (!narrow_head) {
          const short rows_q = !align_Q && is_last_q ? lim_rows_q : kU;
          load_attention_tile(
              Qtile, Q + id * kU, int(params->Q_strides[2]), rows_q);
        }
        load_attention_tile(
            Ktile, K + K_load_off, int(params->K_strides[2]), rows_k, cols);

        stile_t::NAXFrag_t::mma(
            Stile.frag_at(0, ik),
            Stile.frag_at(0, ik + 1),
            narrow_head ? query.frag_at(0, id) : Qtile.frag_at(0, 0),
            metal::false_type{},
            Ktile.frag_at(0, 0),
            Ktile.frag_at(1, 0),
            metal::true_type{});
      };
      if constexpr (narrow_head) {
        for_attention_frag<true, TD>(qk);
      } else {
        // Keep part of the head-dim loop rolled for the existing tiles.
#pragma clang loop unroll_count(4)
        for (short id = 0; id < TD; ++id) {
          qk(id);
        }
      }
    });

    // Scale S
    for_attention_frag<narrow_head, TK>(
        [&](short ik) { Stile.frag_at(0, ik) *= AccumType(scale2); });

    // Mask out if causal or at the window edge
    const bool is_causal_masked = do_causal && (kb >= kb_min_causal);
    const bool is_win_lo_masked = has_window && (kb < kb_win_lo);
    const bool is_win_hi_masked = has_window && !do_causal && (kb >= kb_win_hi);

    if (is_causal_masked || is_win_lo_masked || is_win_hi_masked) {
      constexpr auto neg_inf = Limits<AccumType>::finite_min;

      const int base_row = tid.x * BQ + params->qL_off + tm;
      const int base_col = kb * BK;

      for_attention_frag<narrow_head, TK>([&](short ik) {
        thread auto& fg = Stile.frag_at(0, ik);

        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const auto r = base_row + ii * stile_t::kFragRowsJump + sm;
            const auto c = base_col + ik * kU + jj + sn;
            const auto loc = ii * stile_t::kFragThrCols + jj;

            if (has_window) {
              if (is_causal_masked) {
                fg[loc] = (r < c) ? neg_inf : fg[loc];
              }
              if (is_win_lo_masked) {
                fg[loc] = ((r - c) >= window_size) ? neg_inf : fg[loc];
              }
              if (is_win_hi_masked) {
                fg[loc] = ((c - r) >= window_size) ? neg_inf : fg[loc];
              }
            } else if (do_causal) {
              fg[loc] = (r < c) ? neg_inf : fg[loc];
            }
          }
        }
      });
    }

    // Other masking as needed
    if (has_mask) {
      constexpr auto neg_inf = Limits<AccumType>::finite_min;

      const int base_row = tid.x * BQ + tm;
      const int base_col = kb * BK;

      constexpr bool is_bool = is_same_v<MaskType, bool>;
      using melem_t = typename metal::conditional_t<is_bool, bool, AccumType>;
      using mtile_t = NAXTile<melem_t, TQ, TK>;
      using mfrag_t = typename mtile_t::frag_type;

      if (base_row + BQ <= params->qL && base_col + BK <= params->kL) {
        for_attention_frag<narrow_head, TK>([&](short ik) {
          const int row_pos = base_row;
          const int col_pos = base_col + ik * kU;

          mfrag_t mfrag;
          mtile_t::NAXFrag_t::load(
              mfrag,
              mask,
              int64_t(mask_params->M_strides[2]),
              Int<1>{},
              row_pos,
              col_pos);

          thread auto& fg = Stile.frag_at(0, ik);

          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < mtile_t::kElemsPerFrag; jj++) {
            if constexpr (is_bool) {
              fg[jj] = mfrag[jj] ? fg[jj] : neg_inf;
            } else {
              fg[jj] += M_LOG2E_F * AccumType(mfrag[jj]);
            }
          }
        });
      } else {
        for_attention_frag<narrow_head, TK>([&](short ik) {
          const int row_pos = base_row;
          const int col_pos = base_col + ik * kU;

          mfrag_t mfrag;
          mtile_t::NAXFrag_t::load_safe(
              mfrag,
              mask,
              int64_t(mask_params->M_strides[2]),
              Int<1>{},
              params->qL,
              params->kL,
              row_pos,
              col_pos);

          thread auto& fg = Stile.frag_at(0, ik);

          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < mtile_t::kElemsPerFrag; jj++) {
            if constexpr (is_bool) {
              fg[jj] = mfrag[jj] ? fg[jj] : neg_inf;
            } else {
              fg[jj] += M_LOG2E_F * AccumType(mfrag[jj]);
            }
          }
        });
      }
    }

    // BD80 padding must have zero weight even when every logical key is masked.
    if (!align_K && is_last_k) {
      constexpr AccumType pad_score =
          narrow_head ? -INFINITY : Limits<AccumType>::finite_min;

      for_attention_frag<narrow_head, TK>([&](short ik) {
        const short col_pos = ik * kU + sn;
        thread auto& fg = Stile.frag_at(0, ik);

        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const auto loc = ii * stile_t::kFragThrCols + jj;
            fg[loc] = col_pos + jj < lim_rows_k ? fg[loc] : pad_score;
          }
        }
      });
    }

    // Do softmax

    // Temp variables
    metal::vec<AccumType, kRowsPT> new_max;
    metal::vec<AccumType, kRowsPT> factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      new_max[i] = max_score[i];
    }

    // Row max
    attention_row_reduce<MaxOp, narrow_head>(Stile, new_max);

    // exp(Si - rowmax(Si))
    attention_row_bin_op<ExpSubOp, narrow_head>(Stile, new_max);

    // Factor exp(rowmax(Si) - rowmax(Si-1))
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }

    // Row Sum
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      sum_score[i] = sum_score[i] * factor[i];
    }

    attention_row_reduce<SumOp, narrow_head>(Stile, sum_score);

    // Update O
    attention_row_bin_op<MulOp, narrow_head>(Otile, factor);

    simdgroup_barrier(mem_flags::mem_none);

    // Do O = P @ V
    for_attention_frag<narrow_head, TV - (TV % 2), 2>([&](short id) {
      if constexpr (BV == 128) {
        if (id == 4) {
          threadgroup_barrier(mem_flags::mem_none);
        }
      }

      for_attention_frag<narrow_head, TK>([&](short ik) {
        NAXTile<T, 1, 2> Vtile;

        const int V_load_off = ik * kU * int(params->V_strides[2]) + id * kU;

        if (!align_K && is_last_k) {
          Vtile.load_rows(
              V + V_load_off, int(params->V_strides[2]), lim_rows_k - ik * kU);
        } else {
          Vtile.load(V + V_load_off, int(params->V_strides[2]));
        }

        otile_t::NAXFrag_t::mma(
            Otile.frag_at(0, id),
            Otile.frag_at(0, id + 1),
            Stile.frag_at(0, ik),
            metal::false_type{},
            Vtile.frag_at(0, 0),
            Vtile.frag_at(0, 1),
            metal::false_type{});
      });
    });
    if constexpr (narrow_head) {
      static_assert(TK == 2, "The output tail uses both key fragments");
      NAXTile<T, 2, 1> Vtail;
      const short rows_k = !align_K && is_last_k ? lim_rows_k : BK;
      load_attention_tile(
          Vtail, V + (BV - kU), int(params->V_strides[2]), rows_k, head_tail);
      attention_mma_tail(
          Otile.frag_at(0, TV - 1),
          Stile.frag_at(0, 0),
          Stile.frag_at(0, 1),
          Vtail.frag_at(0, 0),
          Vtail.frag_at(1, 0));
    }

    // Prepare for next iteration
    K += BK * int(params->K_strides[2]);
    V += BK * int(params->V_strides[2]);
  }

  // Normalize output

  threadgroup_barrier(mem_flags::mem_none);

  metal::vec<AccumType, kRowsPT> rcp;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    rcp[i] = 1.f / sum_score[i];
  }

  attention_row_bin_op<MulOp, narrow_head>(Otile, rcp);

  if (save_lse && sn == 0) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      const short r = tm + i * otile_t::kFragRowsJump + sm;
      if (align_Q || !is_last_q || r < params->qL_rem) {
        lse[r] = max_score[i] * M_LN2_F + metal::log(sum_score[i]);
      }
    }
  }

  // Store results
  O += tm * int(params->O_strides[2]);

  if constexpr (narrow_head) {
    const short rows = !align_Q && is_last_q ? lim_rows_q : kU;
    if (rows <= 0) {
      return;
    }

    for_attention_frag<true, TV - 1>([&](short id) {
      otile_t::NAXFrag_t::store_rows(
          Otile.frag_at(0, id),
          O + id * kU,
          int(params->O_strides[2]),
          Int<1>{},
          rows);
    });
    otile_t::NAXFrag_t::store_safe(
        Otile.frag_at(0, TV - 1),
        O + BV - kU,
        int(params->O_strides[2]),
        Int<1>{},
        rows,
        head_tail);
  } else if (!align_Q && is_last_q) {
    if (lim_rows_q <= 0)
      return;

    Otile.store_rows(O, int(params->O_strides[2]), lim_rows_q);
  } else {
    Otile.store(O, int(params->O_strides[2]));
  }
}

///////////////////////////////////////////////////////////////////////////////
// Head-dim split attention kernel
///////////////////////////////////////////////////////////////////////////////

// Split wide heads across WN simdgroups to reduce the accumulator working set.
// Each group owns one D slice. The groups exchange their partial Q@K.T scores
// through threadgroup memory and reduce them in the same order. Each group then
// runs softmax and accumulates its P@V slice.

// clang-format off
template <
    typename T,
    int BQ,
    int BK,
    int BD,
    int WM,
    int WN,
    typename MaskType = float,
    typename AccumType = float>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void attention_nax_dsplit(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* O [[buffer(3)]],
    const constant AttnParams* params [[buffer(4)]],
    const constant AttnMaskParams* mask_params [[buffer(5), function_constant(has_mask)]],
    const device MaskType* mask [[buffer(6), function_constant(has_mask)]],
    const device T* sinks [[buffer(7), function_constant(has_sinks)]],
    device float* LSE [[buffer(8), function_constant(save_lse)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) { // clang-format on

  // Pacifying compiler
  (void)lid;

  // Move to correct block
  ulong3 tidl{tid.x, tid.y, tid.z};

  Q += tidl.z * params->Q_strides[0] + // Batch
      tidl.y * params->Q_strides[1] + // Head
      tidl.x * BQ * params->Q_strides[2]; // Sequence

  ulong kv_head_idx = int(tid.y) / params->gqa_factor;
  K += tidl.z * params->K_strides[0] + // Batch
      kv_head_idx * params->K_strides[1]; // Head

  V += tidl.z * params->V_strides[0] + // Batch
      kv_head_idx * params->V_strides[1]; // Head

  O += tidl.z * params->O_strides[0] + // Batch
      tidl.y * params->O_strides[1] + // Head
      tidl.x * BQ * params->O_strides[2]; // Sequence

  if (has_mask) {
    mask += tidl.z * mask_params->M_strides[0] + // Batch
        tidl.y * mask_params->M_strides[1]; // Head
  }

  const metal::uniform<float> scale2 =
      make_uniform(params->scale) * make_uniform(1.44269504089f);

  // Prepare MMA tiles
  constexpr short kU = 16;

  // The WM simdgroups along the first warp dimension split the Q sequence;
  // the WN simdgroups along the second split the head dim.
  static_assert(
      WN == 2 || WN == 4, "The head-dim split kernel needs WN == 2 or WN == 4");
  constexpr int kNWarps = WM;
  static_assert(
      BQ >= (kNWarps * kU) && BQ % (kNWarps * kU) == 0,
      "Each simdgroup must host atleast 1 simdgroup matrix along Q sequence.");

  // Q seq frags per warp
  constexpr int TQ = BQ / (kNWarps * kU);
  // HeadDim frags over the full head dim
  constexpr int TD = BD / kU;
  // KV seq frags per warp
  constexpr short TK = BK / kU;

  static_assert(TQ == 1, "Check TQ");
  static_assert(TD % WN == 0, "The head dim must split evenly across WN");

  // HeadDim frags / columns owned by each of the WN simdgroups of a row group
  constexpr int TDh = TD / WN;
  constexpr int BDh = BD / WN;

  static_assert(TDh % 2 == 0, "P@V accumulates output fragments in pairs");
  static_assert(TK % 2 == 0, "S fragments are computed pair by pair");

  const short row_group = simd_group_id / WN;
  const short d_group = simd_group_id % WN;

  using otile_t = NAXTile<AccumType, TQ, TDh>;
  otile_t Otile;
  Otile.clear();

  const short tm = kU * TQ * row_group;
  Q += tm * int(params->Q_strides[2]) + d_group * BDh;
  K += d_group * BDh;
  V += d_group * BDh;
  O += tm * int(params->O_strides[2]) + d_group * BDh;

  constexpr short kRowsPT = otile_t::kRowsPerThread;

  metal::vec<AccumType, kRowsPT> max_score;
  metal::vec<AccumType, kRowsPT> sum_score{0};

  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = Limits<AccumType>::finite_min;
  }

  if (has_sinks) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      max_score[i] = M_LOG2E_F * static_cast<AccumType>(sinks[tidl.y]);
      sum_score[i] = 1;
    }
  }

  int kb_lim = params->NK;
  int kb_min_causal = params->NK;

  // Blocks before this are ignored
  int kb_start = 0;

  // First block with no masked block edge
  int kb_win_lo = 0;
  // Last block with no masked block edge
  int kb_win_hi = params->NK;

  // Query positions covered by this block are [q_min, q_max)
  const int q_max = (tid.x + 1) * BQ + params->qL_off;
  const int q_min = max(0, int(tid.x) * BQ + params->qL_off);

  if (do_causal) {
    kb_lim = (q_max + BK - 1) / BK;
    kb_lim = min(params->NK, kb_lim);

    kb_min_causal = (q_min / BK);
  } else if (has_window) {
    int k_max = q_max + window_size - 1;
    kb_lim = (k_max + BK - 1) / BK;
    kb_lim = min(params->NK, kb_lim);
  }

  if (has_window) {
    // The smallest k this block attends to is decided by the window
    int k_min = max(0, q_min - window_size + 1);
    kb_start = k_min / BK;

    // Move the K and V pointers to the first key block
    K += kb_start * BK * params->K_strides[2];
    V += kb_start * BK * params->V_strides[2];

    // All queries in the block [q_min, q_max) attend to
    // keys [common_k_min, common_k_max)
    auto common_k_min = max(0, q_max - window_size);
    auto common_k_max = q_min + window_size;
    kb_win_lo = (common_k_min + BK - 1) / BK;
    kb_win_hi = common_k_max / BK;
  }

  const bool is_last_q = int(tid.x) == (params->NQ_aligned);
  const short lim_rows_q = params->qL_rem - tm;
  const short lim_rows_k = params->kL_rem;

  using stile_t = NAXTile<AccumType, TQ, TK>;
  constexpr short kEPF = stile_t::NAXFrag_t::kElemsPerFrag;

  // One slot per (row group, D group) in per-lane-linear layout. All groups
  // share the fragment-to-lane mapping.
  threadgroup AccumType s_xchg[WM][WN][TK * kEPF * 32];

  // Keep the simdgroup's Q slice resident in registers for the whole KV
  // loop: TDh fragments of T are cheap next to the accumulators.
  NAXTile<T, 1, 1> Qtiles[TDh];
  STEEL_PRAGMA_UNROLL
  for (short id = 0; id < TDh; id++) {
    const int Q_load_off = id * kU;
    if (!align_Q && is_last_q) {
      Qtiles[id].load_rows(
          Q + Q_load_off, int(params->Q_strides[2]), lim_rows_q);
    } else {
      Qtiles[id].load(Q + Q_load_off, int(params->Q_strides[2]));
    }
  }

  const short2 simd_coord = otile_t::NAXFrag_t::get_coord();
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;

  // Loop over KV seq length
  for (int kb = kb_start; kb < kb_lim; kb++) {
    const int is_last_k = (kb == (params->NK_aligned));

    stile_t Stile;
    Stile.clear();

    // S = Q @ K.T for this D slice.
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik += 2) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDh; id++) {
        NAXTile<T, 2, 1> Ktile;
        const int K_load_off = ik * kU * int(params->K_strides[2]) + id * kU;

        if (!align_K && is_last_k) {
          Ktile.load_rows(
              K + K_load_off, int(params->K_strides[2]), lim_rows_k - ik * kU);
        } else {
          Ktile.load(K + K_load_off, int(params->K_strides[2]));
        }

        stile_t::NAXFrag_t::mma(
            Stile.frag_at(0, ik),
            Stile.frag_at(0, ik + 1),
            Qtiles[id].frag_at(0, 0),
            metal::false_type{},
            Ktile.frag_at(0, 0),
            Ktile.frag_at(1, 0),
            metal::true_type{});
      }
    }

    // Exchange all partial scores and reduce them in a fixed order.
    threadgroup AccumType* slot = s_xchg[row_group][d_group];
    const short base = short(simd_lane_id) * (TK * kEPF);
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      thread auto& s = Stile.frag_at(0, ik);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kEPF; i++) {
        slot[base + ik * kEPF + i] = s[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      thread auto& s = Stile.frag_at(0, ik);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kEPF; i++) {
        s[i] = s_xchg[row_group][0][base + ik * kEPF + i];
      }
      STEEL_PRAGMA_UNROLL
      for (short peer_group = 1; peer_group < WN; peer_group++) {
        const threadgroup AccumType* peer = s_xchg[row_group][peer_group];
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < kEPF; i++) {
          s[i] += peer[base + ik * kEPF + i];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scale S
    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < stile_t::kElemsPerTile; ii++) {
      Stile.elems()[ii] *= float(scale2);
    }

    // Mask out length sequence
    if (!align_K && is_last_k) {
      constexpr auto neg_inf = Limits<AccumType>::finite_min;

      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        const short col_pos = ik * kU + sn;
        thread auto& fg = Stile.frag_at(0, ik);

        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const auto loc = ii * stile_t::kFragThrCols + jj;
            fg[loc] = ((col_pos + jj) < params->kL_rem) ? fg[loc] : neg_inf;
          }
        }
      }
    }

    // Mask out if causal or at the window edge
    const bool is_causal_masked = do_causal && (kb >= kb_min_causal);
    const bool is_win_lo_masked = has_window && (kb < kb_win_lo);
    const bool is_win_hi_masked = has_window && !do_causal && (kb >= kb_win_hi);

    if (is_causal_masked || is_win_lo_masked || is_win_hi_masked) {
      constexpr auto neg_inf = Limits<AccumType>::finite_min;

      const int base_row = tid.x * BQ + params->qL_off + tm;
      const int base_col = kb * BK;

      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        thread auto& fg = Stile.frag_at(0, ik);

        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const auto r = base_row + ii * stile_t::kFragRowsJump + sm;
            const auto c = base_col + ik * kU + jj + sn;
            const auto loc = ii * stile_t::kFragThrCols + jj;

            if (has_window) {
              if (is_causal_masked) {
                fg[loc] = (r < c) ? neg_inf : fg[loc];
              }
              if (is_win_lo_masked) {
                fg[loc] = ((r - c) >= window_size) ? neg_inf : fg[loc];
              }
              if (is_win_hi_masked) {
                fg[loc] = ((c - r) >= window_size) ? neg_inf : fg[loc];
              }
            } else if (do_causal) {
              fg[loc] = (r < c) ? neg_inf : fg[loc];
            }
          }
        }
      }
    }

    // Other masking as needed
    if (has_mask) {
      constexpr auto neg_inf = Limits<AccumType>::finite_min;

      const int base_row = tid.x * BQ + tm;
      const int base_col = kb * BK;

      constexpr bool is_bool = is_same_v<MaskType, bool>;
      using melem_t = typename metal::conditional_t<is_bool, bool, AccumType>;
      using mtile_t = NAXTile<melem_t, TQ, TK>;
      using mfrag_t = typename mtile_t::frag_type;

      if (base_row + kU <= params->qL && base_col + BK <= params->kL) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          const int row_pos = base_row;
          const int col_pos = base_col + ik * kU;

          mfrag_t mfrag;
          mtile_t::NAXFrag_t::load(
              mfrag,
              mask,
              int64_t(mask_params->M_strides[2]),
              Int<1>{},
              row_pos,
              col_pos);

          thread auto& fg = Stile.frag_at(0, ik);

          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < mtile_t::kElemsPerFrag; jj++) {
            if constexpr (is_bool) {
              fg[jj] = mfrag[jj] ? fg[jj] : neg_inf;
            } else {
              fg[jj] += M_LOG2E_F * AccumType(mfrag[jj]);
            }
          }
        }
      } else {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          const int row_pos = base_row;
          const int col_pos = base_col + ik * kU;

          mfrag_t mfrag;
          mtile_t::NAXFrag_t::load_safe(
              mfrag,
              mask,
              int64_t(mask_params->M_strides[2]),
              Int<1>{},
              params->qL,
              params->kL,
              row_pos,
              col_pos);

          thread auto& fg = Stile.frag_at(0, ik);

          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < mtile_t::kElemsPerFrag; jj++) {
            if constexpr (is_bool) {
              fg[jj] = mfrag[jj] ? fg[jj] : neg_inf;
            } else {
              fg[jj] += M_LOG2E_F * AccumType(mfrag[jj]);
            }
          }
        }
      }
    }

    // Do softmax in each D group; the row statistics are cheap.
    metal::vec<AccumType, kRowsPT> new_max;
    metal::vec<AccumType, kRowsPT> factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      new_max[i] = max_score[i];
    }

    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      sum_score[i] = sum_score[i] * factor[i];
    }

    Stile.template row_reduce<SumOp>(sum_score);

    Otile.template row_bin_op<MulOp>(factor);

    simdgroup_barrier(mem_flags::mem_none);

    // O = P @ V for this D slice.
    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDh; id += 2) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        NAXTile<T, 1, 2> Vtile;

        const int V_load_off = ik * kU * int(params->V_strides[2]) + id * kU;

        if (!align_K && is_last_k) {
          Vtile.load_rows(
              V + V_load_off, int(params->V_strides[2]), lim_rows_k - ik * kU);
        } else {
          Vtile.load(V + V_load_off, int(params->V_strides[2]));
        }

        otile_t::NAXFrag_t::mma(
            Otile.frag_at(0, id),
            Otile.frag_at(0, id + 1),
            Stile.frag_at(0, ik),
            metal::false_type{},
            Vtile.frag_at(0, 0),
            Vtile.frag_at(0, 1),
            metal::false_type{});
      }
    }

    // Next block
    K += BK * int(params->K_strides[2]);
    V += BK * int(params->V_strides[2]);
  }

  // Normalize output
  threadgroup_barrier(mem_flags::mem_none);

  metal::vec<AccumType, kRowsPT> rcp;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    rcp[i] = 1.f / sum_score[i];
  }

  if (save_lse && d_group == 0 && sn == 0) {
    const int lse_row_base = int(tid.x) * BQ + tm;
    const int lse_head_off = (int(tid.z) * params->H + int(tid.y)) * params->qL;

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      const int row = lse_row_base + i * stile_t::kFragRowsJump + sm;
      if (row < params->qL) {
        LSE[lse_head_off + row] = (sum_score[i] == 0)
            ? -INFINITY
            : float(M_LN2_F * (max_score[i] + metal::log2(sum_score[i])));
      }
    }
  }

  Otile.template row_bin_op<MulOp>(rcp);

  if (!align_Q && is_last_q) {
    if (lim_rows_q <= 0)
      return;
    Otile.store_rows(O, int(params->O_strides[2]), lim_rows_q);
  } else {
    Otile.store(O, int(params->O_strides[2]));
  }
}

///////////////////////////////////////////////////////////////////////////////
// Split KV attention kernel
///////////////////////////////////////////////////////////////////////////////

// clang-format off
template <
    typename T,
    int BK,
    int BD,
    int WN,
    typename AccumType = float>
[[kernel, max_total_threads_per_threadgroup(WN * 32)]] void attention_split_nax(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    const constant AttnParams* params [[buffer(6)]],
    const constant int& split_blocks [[buffer(7)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) { // clang-format on

  constexpr short kU = 16;
  constexpr int BDh = BD / WN;
  constexpr int TDh = BDh / kU;
  constexpr short TK = BK / kU;

  static_assert(WN == 1 || WN == 2, "The split kernel needs WN == 1 or 2");
  static_assert(TDh % 2 == 0, "P@V accumulates output fragments in pairs");
  static_assert(TK % 2 == 0, "S fragments are computed pair by pair");

  const int qL = params->qL;
  const int gqa = params->gqa_factor;
  const int n_rows = gqa * qL;
  const int row_groups = (n_rows + kU - 1) / kU;

  const int split = tid.x / row_groups;
  const int blocks = tpg.x / row_groups;
  const int tm = kU * (tid.x % row_groups);
  const int kv_head = tid.y;
  const int batch = tid.z;
  const short d_group = simd_group_id;

  using otile_t = NAXTile<AccumType, 1, TDh>;
  using stile_t = NAXTile<AccumType, 1, TK>;
  constexpr short kRowsPT = otile_t::kRowsPerThread;
  constexpr short kElemsPT = stile_t::kElemsPerTile;

  const short2 simd_coord = otile_t::NAXFrag_t::get_coord();
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;

  NAXTile<T, 1, 1> Qtiles[TDh];
  int q_pos[kRowsPT];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; i++) {
    const int row = tm + i * otile_t::kFragRowsJump + sm;
    const int r = row % qL;
    q_pos[i] = params->qL_off + r;
    if (row < n_rows) {
      const device T* q = Q + batch * params->Q_strides[0] +
          (kv_head * gqa + row / qL) * params->Q_strides[1] +
          r * params->Q_strides[2] + d_group * BDh + sn;
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDh; id++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < otile_t::kFragThrCols; j++) {
          Qtiles[id].elems()[i * otile_t::kFragThrCols + j] = q[id * kU + j];
        }
      }
    } else {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDh; id++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < otile_t::kFragThrCols; j++) {
          Qtiles[id].elems()[i * otile_t::kFragThrCols + j] = T(0);
        }
      }
    }
  }

  const int kb_start = split * split_blocks;
  const int kb_end = min(kb_start + split_blocks, params->NK);

  K += batch * params->K_strides[0] + kv_head * params->K_strides[1] +
      int64_t(kb_start) * BK * params->K_strides[2] + d_group * BDh;
  V += batch * params->V_strides[0] + kv_head * params->V_strides[1] +
      int64_t(kb_start) * BK * params->V_strides[2] + d_group * BDh;

  const metal::uniform<float> scale2 =
      make_uniform(params->scale) * make_uniform(1.44269504089f);

  otile_t Otile;
  Otile.clear();

  metal::vec<AccumType, kRowsPT> max_score;
  metal::vec<AccumType, kRowsPT> sum_score{0};

  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    max_score[i] = Limits<AccumType>::finite_min;
  }

  const short lim_rows_k = params->kL_rem;

  threadgroup AccumType s_xchg[kElemsPT * 32];

  for (int kb = kb_start; kb < kb_end; kb++) {
    const bool is_last_k = (kb == params->NK_aligned);

    stile_t Stile;
    Stile.clear();

    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ik += 2) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TDh; id++) {
        NAXTile<T, 2, 1> Ktile;
        const int K_load_off = ik * kU * int(params->K_strides[2]) + id * kU;

        if (!align_K && is_last_k) {
          Ktile.load_rows(
              K + K_load_off, int(params->K_strides[2]), lim_rows_k - ik * kU);
        } else {
          Ktile.load(K + K_load_off, int(params->K_strides[2]));
        }

        stile_t::NAXFrag_t::mma(
            Stile.frag_at(0, ik),
            Stile.frag_at(0, ik + 1),
            Qtiles[id].frag_at(0, 0),
            metal::false_type{},
            Ktile.frag_at(0, 0),
            Ktile.frag_at(1, 0),
            metal::true_type{});
      }
    }

    if constexpr (WN > 1) {
      if (d_group == 1) {
        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < kElemsPT; ii++) {
          s_xchg[ii * 32 + simd_lane_id] = Stile.elems()[ii];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (d_group == 0) {
        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < kElemsPT; ii++) {
          Stile.elems()[ii] += s_xchg[ii * 32 + simd_lane_id];
          s_xchg[ii * 32 + simd_lane_id] = Stile.elems()[ii];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (d_group == 1) {
        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < kElemsPT; ii++) {
          Stile.elems()[ii] = s_xchg[ii * 32 + simd_lane_id];
        }
      }
    }

    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < kElemsPT; ii++) {
      Stile.elems()[ii] *= float(scale2);
    }

    constexpr auto neg_inf = Limits<AccumType>::finite_min;

    if (!align_K && is_last_k) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        const short col_pos = ik * kU + sn;
        thread auto& fg = Stile.frag_at(0, ik);

        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const auto loc = ii * stile_t::kFragThrCols + jj;
            fg[loc] = ((col_pos + jj) < lim_rows_k) ? fg[loc] : neg_inf;
          }
        }
      }
    }

    if (do_causal && (kb + 1) * BK > params->qL_off + 1) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        const int col_pos = kb * BK + ik * kU + sn;
        thread auto& fg = Stile.frag_at(0, ik);

        STEEL_PRAGMA_UNROLL
        for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
          STEEL_PRAGMA_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
            const auto loc = ii * stile_t::kFragThrCols + jj;
            fg[loc] = (col_pos + jj > q_pos[ii]) ? neg_inf : fg[loc];
          }
        }
      }
    }

    metal::vec<AccumType, kRowsPT> new_max;
    metal::vec<AccumType, kRowsPT> factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      new_max[i] = max_score[i];
    }

    Stile.template row_reduce<MaxOp>(new_max);
    Stile.template row_bin_op<ExpSubOp>(new_max);

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      sum_score[i] = sum_score[i] * factor[i];
    }

    Stile.template row_reduce<SumOp>(sum_score);

    Otile.template row_bin_op<MulOp>(factor);

    simdgroup_barrier(mem_flags::mem_none);

    STEEL_PRAGMA_UNROLL
    for (short id = 0; id < TDh; id += 2) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        NAXTile<T, 1, 2> Vtile;

        const int V_load_off = ik * kU * int(params->V_strides[2]) + id * kU;

        if (!align_K && is_last_k) {
          Vtile.load_rows(
              V + V_load_off, int(params->V_strides[2]), lim_rows_k - ik * kU);
        } else {
          Vtile.load(V + V_load_off, int(params->V_strides[2]));
        }

        otile_t::NAXFrag_t::mma(
            Otile.frag_at(0, id),
            Otile.frag_at(0, id + 1),
            Stile.frag_at(0, ik),
            metal::false_type{},
            Vtile.frag_at(0, 0),
            Vtile.frag_at(0, 1),
            metal::false_type{});
      }
    }

    K += BK * int(params->K_strides[2]);
    V += BK * int(params->V_strides[2]);
  }

  metal::vec<AccumType, kRowsPT> keep;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    keep[i] = (max_score[i] == Limits<AccumType>::finite_min) ? 0 : 1;
    sum_score[i] *= keep[i];
  }
  Otile.template row_bin_op<MulOp>(keep);

  const int64_t row0 = (int64_t(batch) * params->H + kv_head * gqa) * qL;
  if (d_group == 0 && sn == 0) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      const int row = tm + i * otile_t::kFragRowsJump + sm;
      if (row < n_rows) {
        const int64_t idx = (row0 + row) * blocks + split;
        sums[idx] = sum_score[i];
        maxs[idx] = max_score[i] * M_LN2_F;
      }
    }
  }

  O += (row0 + tm) * blocks * BD + split * BD + d_group * BDh;
  Otile.store_rows(O, blocks * BD, n_rows - tm);
}
