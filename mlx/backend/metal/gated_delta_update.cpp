// Copyright © 2026 Apple Inc.

#include <fmt/format.h>

#include "mlx/backend/common/compiled.h"
#include "mlx/backend/common/gated_delta_update.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/kernels.h"
#include "mlx/backend/metal/kernels/defines.h"
#include "mlx/backend/metal/kernels/gated_delta_layout.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/fast_primitives.h"
#include "mlx/utils.h"

namespace mlx::core::fast {

namespace {

inline int gated_delta_chunk_size(Dtype dtype, bool vectorized_g, int T) {
  if (vectorized_g) {
    // Only sequential kernel supports vectorized g.
    return 1;
  }
  bool nax =
      metal::is_nax_available() && (env::enable_tf32() || dtype != float32);
  int C = config::get("MLX_GATED_DELTA_CHUNK", -1);
  // Configuration caches the default. Resolve automatic choices per call.
  if (C == -1) {
    C = T > 8 ? (nax ? 16 : 8) : 1;
  }
  return (C == 16 && !nax) ? 8 : C;
}

bool supported_gated_delta_shape(int Hk, int Dk, int Hv, int Dv) {
  if (Dk != 128 || Dv != 128) {
    return false;
  }
  return (Hk == 24 && Hv == 24) || (Hk == 32 && Hv == 32) ||
      (Hk == 16 && Hv == 32) || (Hk == 16 && Hv == 48) ||
      (Hk == 16 && Hv == 16) || (Hk == 16 && Hv == 64);
}

array ensure_row_contiguous(const array& x, const Stream& s) {
  if (!x.flags().row_contiguous) {
    array x_copy = contiguous_copy_gpu(x, s);
    metal::get_command_encoder(s).add_temporary(x_copy);
    return x_copy;
  } else {
    return x;
  }
}

array scratch_alloc(Shape shape, Dtype dt, const Stream& s) {
  array a(std::move(shape), dt, nullptr, {});
  a.set_data(allocator::malloc(a.nbytes()));
  metal::get_command_encoder(s).add_temporary(a);
  return a;
}

struct GatedDeltaPlan {
  int chunk;
  bool staged;
  int checkpoint_stride;
};

GatedDeltaPlan
gated_delta_plan(const array& q, const array& v, const array& g) {
  int chunk = gated_delta_chunk_size(q.dtype(), g.ndim() == 4, q.shape(1));
  if (chunk != 0 && chunk != 1 && chunk != 8 && chunk != 16) {
    throw std::invalid_argument(
        "[gated_delta_update] MLX_GATED_DELTA_CHUNK must be 0, 1, 8, or 16");
  }
  if (chunk == 0 || chunk == 1) {
    int stride = config::get("MLX_GATED_DELTA_CKPT", 16);
    if (stride != 1 && stride != 4 && stride != 8 && stride != 16) {
      stride = 16;
    }
    return {1, false, stride};
  }
  const bool staged = chunk == 16 && q.dtype() == bfloat16 &&
      q.shape(2) == 16 && v.shape(2) == 32 && q.shape(1) >= 64 &&
      config::get("MLX_GATED_DELTA_STAGED", 1);
  if (staged) {
    int override = config::get("MLX_GATED_DELTA_CHUNK_SIZE", -1);
    if (override == -1) {
      override = config::get("MLX_GATED_DELTA_STAGED_CHUNK", -1);
    }
    chunk = override == 32 ? 32 : 16;
  }
  return {chunk, staged, chunk};
}

void validate_metal_inputs(const std::vector<array>& inputs, size_t count) {
  if (inputs.size() != count) {
    throw std::invalid_argument(
        "[gated_delta_update] invalid Metal input count");
  }
  gdn::validate_gated_delta_inputs(
      inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], &inputs[5]);
}

void encode_gated_delta_forward(
    const array& q,
    const array& k,
    const array& v,
    const array& g,
    const array& beta,
    const array& h0,
    array& out,
    array& hf,
    array* state_cache,
    GatedDeltaPlan plan,
    const Stream& s) {
  auto& d = metal::device(s.device);
  const int B = q.shape(0);
  const int T = q.shape(1);
  const int Hk = q.shape(2);
  const int Dk = q.shape(3);
  const int Hv = v.shape(2);
  const int Dv = v.shape(3);
  const int chunk = plan.chunk;
  const size_t value_heads = size_t(B) * Hv;
  const bool vectorized_g = g.ndim() == 4;
  const bool save_state = state_cache != nullptr;

  std::string suffix =
      fmt::format("{}_{}_{}_{}_{}", get_type_string(q.dtype()), Dk, Dv, Hk, Hv);

  auto& compute_encoder = metal::get_command_encoder(s);

  metal::MTLFCList func_consts = {
      {&save_state, MTL::DataType::DataTypeBool, 200},
      {&vectorized_g, MTL::DataType::DataTypeBool, 201},
  };

  switch (chunk) {
    case 16:
    case 32: {
      constexpr int kernel_ckpt = 1;
      std::string base_name = fmt::format(
          "gated_delta_fused_nax_{}_{}_{}", suffix, chunk, kernel_ckpt);
      const int qk_alignment = chunk == 16 ? 16 : 4 * q.itemsize();
      const bool qk_aligned = q.offset() % qk_alignment == 0 &&
          k.offset() % qk_alignment == 0;
      auto dispatch = [&](mlx::gdn::NaxStage stage,
                          const std::string& name,
                          array& chunk_data,
                          MTL::Size grid,
                          MTL::Size threads) {
        const bool save = save_state && stage != mlx::gdn::Prepare;
        const bool vector_load = qk_aligned &&
            ((stage == mlx::gdn::Prepare && chunk == 16) ||
             (stage == mlx::gdn::Propagate &&
              v.offset() % (4 * v.itemsize()) == 0 && h0.offset() % 16 == 0));
        metal::MTLFCList nax_consts = {
            {&save, MTL::DataType::DataTypeBool, 200},
            {&stage, MTL::DataType::DataTypeUShort, 202},
            {&vector_load, MTL::DataType::DataTypeBool, 203},
        };
        auto delta_kernel = get_gated_delta_nax_kernel(
            d,
            base_name,
            name + (vector_load ? "_vec4" : "") + (save ? "_save" : ""),
            nax_consts,
            q,
            Dk,
            Dv,
            Hk,
            Hv,
            chunk,
            kernel_ckpt);
        compute_encoder.set_compute_pipeline_state(delta_kernel);
        compute_encoder.set_input_array(q, 0);
        compute_encoder.set_input_array(k, 1);
        compute_encoder.set_input_array(v, 2);
        compute_encoder.set_input_array(h0, 3);
        compute_encoder.set_input_array(g, 4);
        compute_encoder.set_input_array(beta, 5);
        compute_encoder.set_bytes(T, 8);
        if (stage == mlx::gdn::Prepare) {
          compute_encoder.set_input_array(out, 6);
          compute_encoder.set_input_array(hf, 7);
          compute_encoder.set_output_array(chunk_data, 10);
        } else {
          compute_encoder.set_output_array(out, 6);
          compute_encoder.set_output_array(hf, 7);
          if (save_state) {
            compute_encoder.set_output_array(*state_cache, 9);
          }
          compute_encoder.set_input_array(chunk_data, 10);
        }
        compute_encoder.dispatch_threads(grid, threads);
      };

      if (plan.staged) {
        const int n_chunks = 1 + (T - 1) / chunk;
        const int chunk_data_size = chunk == 32
            ? mlx::gdn::GatedDeltaChunkData<32>::record_size()
            : mlx::gdn::GatedDeltaChunkData<16>::record_size();
        auto chunks =
            scratch_alloc({B, Hv, n_chunks, chunk_data_size}, float32, s);
        dispatch(
            mlx::gdn::Prepare,
            base_name + "_prepare",
            chunks,
            MTL::Size(32, 2 * size_t(n_chunks), size_t(B) * Hk),
            MTL::Size(32, 2, 1));
        dispatch(
            mlx::gdn::Propagate,
            base_name + "_propagate",
            chunks,
            MTL::Size(32, Dv / 16, value_heads),
            MTL::Size(32, 4, 1));
      } else {
        auto dummy = scratch_alloc({1}, float32, s);
        dispatch(
            mlx::gdn::Legacy,
            base_name,
            dummy,
            MTL::Size(32, Dv / 16, value_heads),
            MTL::Size(32, 4, 1));
      }
      break;
    }
    case 8: {
      std::string base_name =
          fmt::format("gated_delta_fused_chunk_{}_{}", suffix, chunk);

      auto delta_kernel = get_gated_delta_kernel(
          d,
          base_name,
          save_state ? base_name + "_save" : base_name,
          func_consts);

      compute_encoder.set_compute_pipeline_state(delta_kernel);
      compute_encoder.set_input_array(q, 0);
      compute_encoder.set_input_array(k, 1);
      compute_encoder.set_input_array(v, 2);
      compute_encoder.set_input_array(h0, 3); // initial state in
      compute_encoder.set_input_array(g, 4);
      compute_encoder.set_input_array(beta, 5);
      compute_encoder.set_output_array(out, 6);
      compute_encoder.set_output_array(hf, 7); // final state out
      compute_encoder.set_bytes(T, 8);

      if (save_state) {
        compute_encoder.set_output_array(*state_cache, 9);
      }
      auto grid = MTL::Size(32, Dv / 8, value_heads);
      auto threads = MTL::Size(32, 4, 1);
      compute_encoder.dispatch_threads(grid, threads);
      break;
    }
    case 1: {
      const int stride = save_state ? plan.checkpoint_stride : 1;
      std::string base_name =
          fmt::format("seq_gated_delta_{}_{}", suffix, stride);

      const bool vector_load = T <= 4 && !vectorized_g &&
          h0.offset() % 16 == 0 && q.offset() % (4 * q.itemsize()) == 0 &&
          k.offset() % (4 * k.itemsize()) == 0;
      const bool pair_rows = !save_state && vector_load &&
          q.dtype() == bfloat16 && Hk == 16 && Hv == 32;
      const uint16_t decode_steps = pair_rows ? T : 0;
      auto seq_consts = func_consts;
      seq_consts.emplace_back(&vector_load, MTL::DataType::DataTypeBool, 202);
      seq_consts.emplace_back(
          &decode_steps, MTL::DataType::DataTypeUShort, 203);
      auto hash_name = vectorized_g ? base_name + "_vecg" : base_name;
      if (pair_rows) {
        hash_name += fmt::format("_vec4_pair{}", decode_steps);
      } else if (vector_load) {
        hash_name += "_vec4";
      }
      if (save_state) {
        hash_name += "_save";
      }
      auto delta_kernel =
          get_gated_delta_kernel(d, base_name, hash_name, seq_consts);

      compute_encoder.set_compute_pipeline_state(delta_kernel);

      // Order must match the kernel signature: state_in is slot 3, g is 4.
      compute_encoder.set_input_array(q, 0);
      compute_encoder.set_input_array(k, 1);
      compute_encoder.set_input_array(v, 2);
      compute_encoder.set_input_array(h0, 3);
      compute_encoder.set_input_array(g, 4);
      compute_encoder.set_input_array(beta, 5);
      compute_encoder.set_output_array(out, 6);
      compute_encoder.set_output_array(hf, 7);
      compute_encoder.set_bytes(T, 8);
      if (save_state) {
        compute_encoder.set_output_array(*state_cache, 9);
      }

      auto grid = MTL::Size(32, Dv / (pair_rows ? 2 : 1), value_heads);
      auto threads = MTL::Size(32, 4, 1);
      compute_encoder.dispatch_threads(grid, threads);
      break;
    }
    default: {
      throw std::runtime_error(
          "NYI: Only sequential and chunk size 8,16 are supported");
    }
  }
}

} // namespace

bool GatedDeltaUpdate::use_fallback(
    int Hk,
    int Dk,
    int Hv,
    int Dv,
    bool has_mask,
    Stream s) {
  if (s.device == Device::cpu) {
    return true;
  }
  if (has_mask) {
    return true;
  }
  return !supported_gated_delta_shape(Hk, Dk, Hv, Dv);
}

void GatedDeltaUpdate::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  validate_metal_inputs(inputs, 6);
  auto& s = stream();
  auto& out = outputs[0];
  auto& hf = outputs[1];

  if (out.size() == 0) {
    out.set_data(allocator::malloc(0));
    copy_gpu(inputs[5], hf, CopyType::General, s);
    return;
  }

  auto q = ensure_row_contiguous(inputs[0], s);
  auto k = ensure_row_contiguous(inputs[1], s);
  auto v = ensure_row_contiguous(inputs[2], s);
  auto g = ensure_row_contiguous(inputs[3], s);
  auto beta = ensure_row_contiguous(inputs[4], s);
  auto h0 = ensure_row_contiguous(inputs[5], s);

  out.set_data(allocator::malloc(out.nbytes()));
  hf.set_data(allocator::malloc(hf.nbytes()));
  encode_gated_delta_forward(
      q, k, v, g, beta, h0, out, hf, nullptr, gated_delta_plan(q, v, g), s);
}

bool GatedDeltaUpdateVJP::use_fallback(
    int Hk,
    int Dk,
    int Hv,
    int Dv,
    Stream s) {
  if (s.device == Device::cpu) {
    return true;
  }
  return !supported_gated_delta_shape(Hk, Dk, Hv, Dv);
}

void GatedDeltaUpdateVJP::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  validate_metal_inputs(inputs, 8);
  gdn::validate_gated_delta_shape(inputs[6], inputs[2].shape(), "cotangent y");
  gdn::validate_gated_delta_shape(inputs[7], inputs[5].shape(), "cotangent hf");

  auto& s = stream();
  auto& d = metal::device(s.device);

  // With no steps the initial state gradient is the final state cotangent
  if (inputs[0].size() == 0) {
    for (int i = 0; i < 5; i++) {
      outputs[i].set_data(allocator::malloc(0));
    }
    copy_gpu(inputs[7], outputs[5], CopyType::General, s);
    return;
  }

  auto q = ensure_row_contiguous(inputs[0], s);
  auto k = ensure_row_contiguous(inputs[1], s);
  auto v = ensure_row_contiguous(inputs[2], s);
  auto g = ensure_row_contiguous(inputs[3], s);
  auto beta = ensure_row_contiguous(inputs[4], s);
  auto h0 = ensure_row_contiguous(inputs[5], s);
  auto cot_o = ensure_row_contiguous(inputs[6], s);
  auto cot_h = ensure_row_contiguous(inputs[7], s);

  int B = q.shape(0);
  int T = q.shape(1);
  int Hk = q.shape(2);
  int Dk = q.shape(3);
  int Hv = v.shape(2);
  int Dv = v.shape(3);

  const bool vectorized_g = g.ndim() == 4;
  const auto plan = gated_delta_plan(q, v, g);
  const int stride = plan.checkpoint_stride;
  const int n_states = 1 + (T - 1) / stride;

  auto& dq = outputs[0];
  auto& dk = outputs[1];
  auto& dv = outputs[2];
  auto& dg = outputs[3];
  auto& db = outputs[4];
  auto& dh = outputs[5];

  auto& compute_encoder = metal::get_command_encoder(s);

  dq.set_data(allocator::malloc(dq.nbytes()));
  dk.set_data(allocator::malloc(dk.nbytes()));
  dv.set_data(allocator::malloc(dv.nbytes()));
  dg.set_data(allocator::malloc(dg.nbytes()));
  db.set_data(allocator::malloc(db.nbytes()));
  dh.set_data(allocator::malloc(dh.nbytes()));

  // The kernels accumulate their gradients as fp32, so we may need a cast.
  const bool stage_fp32 = (q.dtype() != float32);

  auto dq_acc = stage_fp32 ? scratch_alloc(dq.shape(), float32, s) : dq;
  auto dk_acc = stage_fp32 ? scratch_alloc(dk.shape(), float32, s) : dk;
  auto dv_acc = stage_fp32 ? scratch_alloc(dv.shape(), float32, s) : dv;

  array zero(0, float32);
  compute_encoder.add_temporary(zero);
  fill_gpu(zero, dq_acc, s);
  fill_gpu(zero, dk_acc, s);
  fill_gpu(zero, dg, s);
  fill_gpu(zero, db, s);

  array state_cache = scratch_alloc({B, Hv, n_states, Dv, Dk}, float32, s);
  auto y_scratch = scratch_alloc(v.shape(), q.dtype(), s);
  auto hf_scratch = scratch_alloc(h0.shape(), float32, s);
  encode_gated_delta_forward(
      q, k, v, g, beta, h0, y_scratch, hf_scratch, &state_cache, plan, s);

  // Replay the recurrence within each forward chunk. The recurrence adjoint
  // differentiates zero gates directly, including the derivative at a reset.
  const std::string base_name = fmt::format(
      "seq_gated_delta_vjp_{}_{}_{}_{}_{}_{}",
      get_type_string(q.dtype()),
      Dk,
      Dv,
      Hk,
      Hv,
      stride);
  metal::MTLFCList vjp_consts = {
      {&vectorized_g, MTL::DataType::DataTypeBool, 201},
  };
  auto delta_kernel = get_gated_delta_vjp_kernel(
      d, base_name, vectorized_g ? base_name + "_vecg" : base_name, vjp_consts);
  compute_encoder.set_compute_pipeline_state(delta_kernel);
  compute_encoder.set_input_array(q, 0);
  compute_encoder.set_input_array(k, 1);
  compute_encoder.set_input_array(v, 2);
  compute_encoder.set_input_array(g, 3);
  compute_encoder.set_input_array(beta, 4);
  compute_encoder.set_input_array(cot_o, 5);
  compute_encoder.set_input_array(cot_h, 6);
  compute_encoder.set_input_array(state_cache, 7);
  compute_encoder.set_bytes(T, 8);
  compute_encoder.set_output_array(dq_acc, 9);
  compute_encoder.set_output_array(dk_acc, 10);
  compute_encoder.set_output_array(dv_acc, 11);
  compute_encoder.set_output_array(dg, 12);
  compute_encoder.set_output_array(db, 13);
  compute_encoder.set_output_array(dh, 14);
  compute_encoder.dispatch_threads(
      MTL::Size(32, Dv, size_t(B) * Hv), MTL::Size(32, 4, 1));

  if (stage_fp32) {
    copy_gpu(dq_acc, dq, CopyType::General, s);
    copy_gpu(dk_acc, dk, CopyType::General, s);
    copy_gpu(dv_acc, dv, CopyType::General, s);
  }
}

} // namespace mlx::core::fast
