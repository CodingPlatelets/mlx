// Copyright © 2026 Apple Inc.

#include <fmt/format.h>

#include "mlx/backend/common/compiled.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/kernels.h"
#include "mlx/backend/metal/kernels/defines.h"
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
  int C = config::get("MLX_GATED_DELTA_CHUNK", T > 8 ? (nax ? 16 : 8) : 1);
  return (C == 16 && !nax) ? 8 : C;
}

inline int gated_delta_chunk_size_vjp(Dtype dtype, bool vectorized_g) {
  if (vectorized_g) {
    // Only sequential kernel supports vectorized g.
    return 1;
  }
  bool nax =
      metal::is_nax_available() && (env::enable_tf32() || dtype != float32);
  return nax ? config::get("MLX_GATED_DELTA_CHUNK_VJP", 16) : 1;
}

inline int gated_delta_ckpt(int chunk) {
  int c = config::get("MLX_GATED_DELTA_CKPT", 16);
  if (c != 1 && c != 4 && c != 8 && c != 16) {
    c = 16;
  }
  return (chunk == 16) ? c : 1;
}

inline int gated_delta_n_ckpt(int n_chunks, int ckpt) {
  return (n_chunks + ckpt - 1) / ckpt;
}

bool supported_gated_delta_shape(int Hk, int Dk, int Hv, int Dv) {
  if (Dk != 128 || Dv != 128) {
    return false;
  }
  return (Hk == 24 && Hv == 24) || (Hk == 32 && Hv == 32) ||
      (Hk == 16 && Hv == 32) || (Hk == 16 && Hv == 48) ||
      (Hk == 16 && Hv == 16) || (Hk == 16 && Hv == 64);
}

array ensure_row_contiguous(const array& x, metal::Device& d, const Stream& s) {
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
  auto& s = stream();
  auto& d = metal::device(s.device);

  auto& out = outputs[0];
  auto& hf = outputs[1];

  // With no steps the final state is the initial state
  if (out.size() == 0) {
    out.set_data(allocator::malloc(0));
    copy_gpu(inputs[5], hf, CopyType::General, s);
    return;
  }

  auto q = ensure_row_contiguous(inputs[0], d, s);
  auto k = ensure_row_contiguous(inputs[1], d, s);
  auto v = ensure_row_contiguous(inputs[2], d, s);
  auto g = ensure_row_contiguous(inputs[3], d, s);
  auto beta = ensure_row_contiguous(inputs[4], d, s);
  auto h0 = ensure_row_contiguous(inputs[5], d, s);

  int B = q.shape(0);
  int T = q.shape(1);
  int Hk = q.shape(2);
  int Dk = q.shape(3);
  int Hv = v.shape(2);
  int Dv = v.shape(3);

  bool vectorized_g = (g.ndim() == 4);
  int C = gated_delta_chunk_size(q.dtype(), vectorized_g, T);
  const int ckpt = gated_delta_ckpt(C);

  std::string suffix =
      fmt::format("{}_{}_{}_{}_{}", get_type_string(q.dtype()), Dk, Dv, Hk, Hv);

  auto& compute_encoder = metal::get_command_encoder(s);

  out.set_data(allocator::malloc(out.nbytes()));
  hf.set_data(allocator::malloc(hf.nbytes()));

  // The forward is inference-only here: the vjp runs its own save pass. The
  // kernel declares buffers 9, 10 and 11 unconditionally, so bind a placeholder
  // and turn the stores off with the function constant.
  bool save_state = false;
  metal::MTLFCList func_consts = {
      {&save_state, MTL::DataType::DataTypeBool, 200},
      {&vectorized_g, MTL::DataType::DataTypeBool, 201},
  };

  switch (C) {
    case 16: {
      const bool staged = q.dtype() == bfloat16 && Hk == 16 && Hv == 32 &&
          T >= 64 && config::get("MLX_GATED_DELTA_STAGED", 1);
      const bool wide =
          staged && config::get("MLX_GATED_DELTA_STAGED_CHUNK", 16) == 32;
      const int chunk = wide ? 32 : C;
      const int kernel_ckpt = chunk == C ? ckpt : 1;
      std::string base_name =
          fmt::format("gated_delta_fused_nax_{}_{}_{}", suffix, chunk, kernel_ckpt);
      const bool aligned =
          q.offset() % (4 * q.itemsize()) == 0 &&
          k.offset() % (4 * k.itemsize()) == 0 &&
          v.offset() % (4 * v.itemsize()) == 0 && h0.offset() % 16 == 0;
      auto dummy = scratch_alloc({1}, float32, s);

      auto dispatch = [&](uint16_t stage,
                          const std::string& name,
                          array& chunk_data,
                          MTL::Size grid,
                          MTL::Size threads) {
        auto nax_consts = func_consts;
        nax_consts.emplace_back(&stage, MTL::DataType::DataTypeUShort, 202);
        const bool vector_load = stage == 2 && aligned;
        nax_consts.emplace_back(&vector_load, MTL::DataType::DataTypeBool, 203);
        auto delta_kernel = get_gated_delta_nax_kernel(
            d,
            base_name,
            vector_load ? name + "_vec4" : name,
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
        compute_encoder.set_input_array(dummy, 9);
        compute_encoder.set_input_array(dummy, 11);
        if (stage == 1) {
          compute_encoder.set_input_array(out, 6);
          compute_encoder.set_input_array(hf, 7);
          compute_encoder.set_output_array(chunk_data, 10);
        } else {
          compute_encoder.set_output_array(out, 6);
          compute_encoder.set_output_array(hf, 7);
          compute_encoder.set_input_array(chunk_data, 10);
        }
        compute_encoder.dispatch_threads(grid, threads);
      };

      if (staged) {
        const int n_chunks = 1 + (T - 1) / chunk;
        const int matrix_size = chunk * (chunk + (wide ? 16 : 4)) / 2;
        const int chunk_data_size = 2 * matrix_size + 4 * chunk + (wide ? 0 : 4);
        auto chunks =
            scratch_alloc({B, Hv, n_chunks, chunk_data_size}, float32, s);
        dispatch(
            1,
            base_name + "_prepare",
            chunks,
            MTL::Size(32, 2 * n_chunks, B * Hk),
            MTL::Size(32, 2, 1));
        dispatch(
            2,
            base_name + "_propagate",
            chunks,
            MTL::Size(32, Dv / 16, B * Hv),
            MTL::Size(32, 2, 1));
      } else {
        dispatch(
            0,
            base_name,
            dummy,
            MTL::Size(32, Dv / 16, B * Hv),
            MTL::Size(32, 4, 1));
      }
      break;
    }
    case 8: {
      std::string base_name =
          fmt::format("gated_delta_fused_chunk_{}_{}", suffix, C);

      auto delta_kernel =
          get_gated_delta_kernel(d, base_name, base_name, func_consts);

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

      auto grid = MTL::Size(32, Dv / 8, B * Hv);
      auto threads = MTL::Size(32, 4, 1);
      compute_encoder.dispatch_threads(grid, threads);
      break;
    }
    case 1:
    case 0: {
      // Ckpt is a template parameter now, so even the inference path has to
      // name one; it just never stores.
      std::string base_name =
          fmt::format("seq_gated_delta_{}_{}", suffix, ckpt);

      const bool vector_load =
          T <= 4 && !vectorized_g && h0.offset() % 16 == 0 &&
          q.offset() % (4 * q.itemsize()) == 0 &&
          k.offset() % (4 * k.itemsize()) == 0;
      const bool pair_rows =
          vector_load && q.dtype() == bfloat16 && Hk == 16 && Hv == 32;
      const uint16_t decode_steps = pair_rows ? T : 0;
      auto seq_consts = func_consts;
      seq_consts.emplace_back(&vector_load, MTL::DataType::DataTypeBool, 202);
      seq_consts.emplace_back(&decode_steps, MTL::DataType::DataTypeUShort, 203);
      auto hash_name = vectorized_g ? base_name + "_vecg" : base_name;
      if (pair_rows) {
        hash_name += fmt::format("_vec4_pair{}", decode_steps);
      } else if (vector_load) {
        hash_name += "_vec4";
      }
      auto delta_kernel = get_gated_delta_kernel(
          d, base_name, hash_name, seq_consts);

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
      // Slot 9 is gated off by the function constant, so it stays unbound.

      auto grid = MTL::Size(32, Dv / (pair_rows ? 2 : 1), B * Hv);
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

/////////////////////////
// BACKWARD PASS STUFF //
/////////////////////////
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
  // Inputs are q, k, v, g, b, h0, cot_o, cot_h
  // Outputs are dq, dk, dv, dg, db, dh0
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

  auto q = ensure_row_contiguous(inputs[0], d, s);
  auto k = ensure_row_contiguous(inputs[1], d, s);
  auto v = ensure_row_contiguous(inputs[2], d, s);
  auto g = ensure_row_contiguous(inputs[3], d, s);
  auto beta = ensure_row_contiguous(inputs[4], d, s);
  auto h0 = ensure_row_contiguous(inputs[5], d, s);
  auto cot_o = ensure_row_contiguous(inputs[6], d, s);
  auto cot_h = ensure_row_contiguous(inputs[7], d, s);

  int B = q.shape(0);
  int T = q.shape(1);
  int Hk = q.shape(2);
  int Dk = q.shape(3);
  int Hv = v.shape(2);
  int Dv = v.shape(3);

  // 16 = chunked NAX, anything else = sequential.
  bool vectorized_g = (g.ndim() == 4);
  int C = gated_delta_chunk_size_vjp(q.dtype(), vectorized_g);
  const bool chunked = (C == 16);

  const int n_chunks = (T + 15) / 16;
  const int ckpt = gated_delta_ckpt(C);
  const int n_states = chunked ? gated_delta_n_ckpt(n_chunks, ckpt) : T;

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
  auto dg_acc = stage_fp32 ? scratch_alloc(dg.shape(), float32, s) : dg;
  auto db_acc = stage_fp32 ? scratch_alloc(db.shape(), float32, s) : db;

  array zero(0, float32);
  array zero_h(0, dh.dtype());
  compute_encoder.add_temporary(zero);
  compute_encoder.add_temporary(zero_h);
  fill_gpu(zero, dq_acc, s);
  fill_gpu(zero, dk_acc, s);
  fill_gpu(zero, dv_acc, s);
  fill_gpu(zero, dg_acc, s);
  fill_gpu(zero, db_acc, s);
  fill_gpu(zero_h, dh, s);

  array state_cache = scratch_alloc({B, Hv, n_states, Dv, Dk}, float32, s);
  array seg_states = scratch_alloc(
      chunked ? Shape({B, Hv, ckpt, Dv, Dk}) : Shape({1}), float32, s);
  array chunk_mats = scratch_alloc(
      chunked ? Shape({B, Hv, n_chunks, 3, 16, 16}) : Shape({1}), float32, s);
  array chunk_delta = scratch_alloc(
      chunked ? Shape({B, Hv, n_chunks, 16, Dv}) : Shape({1}), float32, s);

  if (chunked) {
    fill_gpu(zero, state_cache, s);
    fill_gpu(zero, chunk_mats, s);
    fill_gpu(zero, chunk_delta, s);
  }

  array y_scratch = scratch_alloc({B, T, Hv, Dv}, q.dtype(), s);
  array hf_scratch = scratch_alloc({B, Hv, Dv, Dk}, float32, s);

  std::string suffix =
      fmt::format("{}_{}_{}_{}_{}", get_type_string(q.dtype()), Dk, Dv, Hk, Hv);

  bool save_state = true;
  metal::MTLFCList save_consts = {
      {&save_state, MTL::DataType::DataTypeBool, 200},
      {&vectorized_g, MTL::DataType::DataTypeBool, 201},
  };
  metal::MTLFCList vjp_consts = {
      {&vectorized_g, MTL::DataType::DataTypeBool, 201},
  };
  metal::MTLFCList no_consts = {};

  switch (C) {
    case 16: {
      const std::string ckpt_suffix = fmt::format("_{}_{}", C, ckpt);

      // Forward save pass.
      {
        std::string base_name =
            fmt::format("gated_delta_fused_nax_{}{}", suffix, ckpt_suffix);

        const uint16_t stage = 0;
        const bool vector_load = false;
        auto nax_consts = save_consts;
        nax_consts.emplace_back(&stage, MTL::DataType::DataTypeUShort, 202);
        nax_consts.emplace_back(&vector_load, MTL::DataType::DataTypeBool, 203);
        auto delta_kernel = get_gated_delta_nax_kernel(
            d,
            base_name,
            fmt::format("{}_save", base_name),
            nax_consts,
            q,
            Dk,
            Dv,
            Hk,
            Hv,
            C,
            ckpt);

        compute_encoder.set_compute_pipeline_state(delta_kernel);
        compute_encoder.set_input_array(q, 0);
        compute_encoder.set_input_array(k, 1);
        compute_encoder.set_input_array(v, 2);
        compute_encoder.set_input_array(h0, 3);
        compute_encoder.set_input_array(g, 4);
        compute_encoder.set_input_array(beta, 5);
        compute_encoder.set_output_array(y_scratch, 6);
        compute_encoder.set_output_array(hf_scratch, 7);
        compute_encoder.set_bytes(T, 8);
        compute_encoder.set_output_array(state_cache, 9);
        compute_encoder.set_output_array(chunk_mats, 10);
        compute_encoder.set_output_array(chunk_delta, 11);

        auto grid = MTL::Size(32, Dv / 16, B * Hv);
        auto threads = MTL::Size(32, 4, 1);
        compute_encoder.dispatch_threads(grid, threads);
      }

      {
        std::string base_name =
            fmt::format("gated_delta_vjp_fused_nax_{}{}", suffix, ckpt_suffix);

        auto delta_kernel = get_gated_delta_vjp_nax_kernel(
            d,
            base_name,
            base_name,
            no_consts,
            q,
            Dk,
            Dv,
            Hk,
            Hv,
            C,
            ckpt,
            false);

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
        compute_encoder.set_output_array(dg_acc, 12);
        compute_encoder.set_output_array(db_acc, 13);
        compute_encoder.set_output_array(dh, 14);
        compute_encoder.set_input_array(chunk_mats, 15);
        compute_encoder.set_input_array(chunk_delta, 16);
        compute_encoder.set_output_array(seg_states, 17);

        auto grid = MTL::Size(32, Dv / 16, B * Hv);
        auto threads = MTL::Size(32, Dv / 16, 1);
        compute_encoder.dispatch_threads(grid, threads);
      }

      {
        int n_total = B * Hv;

        std::string base_name = fmt::format(
            "gated_delta_dgamma_to_dg_{}_{}", get_type_string(q.dtype()), C);

        auto dgamma_kernel = get_gated_delta_vjp_nax_kernel(
            d,
            base_name,
            base_name,
            no_consts,
            q,
            Dk,
            Dv,
            Hk,
            Hv,
            C,
            ckpt,
            true);

        compute_encoder.set_compute_pipeline_state(dgamma_kernel);
        compute_encoder.set_input_array(g, 0);
        compute_encoder.set_output_array(dg_acc, 1);
        compute_encoder.set_bytes(T, 2);
        compute_encoder.set_bytes(Hv, 3);
        compute_encoder.set_bytes(n_total, 4);

        auto grid = MTL::Size(n_total, n_chunks, 1);
        auto threads = MTL::Size(std::min(n_total, 32), 1, 1);
        compute_encoder.dispatch_threads(grid, threads);
      }
      break;
    }
    case 1:
    case 0: {
      const std::string ckpt_suffix = fmt::format("_{}", ckpt);

      {
        std::string base_name =
            fmt::format("seq_gated_delta_{}{}", suffix, ckpt_suffix);

        const bool vector_load = false;
        const uint16_t decode_steps = 0;
        auto seq_consts = save_consts;
        seq_consts.emplace_back(&vector_load, MTL::DataType::DataTypeBool, 202);
        seq_consts.emplace_back(&decode_steps, MTL::DataType::DataTypeUShort, 203);
        auto delta_kernel = get_gated_delta_kernel(
            d,
            base_name,
            vectorized_g ? base_name + "_save_vecg" : base_name + "_save",
            seq_consts);

        compute_encoder.set_compute_pipeline_state(delta_kernel);
        compute_encoder.set_input_array(q, 0);
        compute_encoder.set_input_array(k, 1);
        compute_encoder.set_input_array(v, 2);
        compute_encoder.set_input_array(h0, 3);
        compute_encoder.set_input_array(g, 4);
        compute_encoder.set_input_array(beta, 5);
        compute_encoder.set_output_array(y_scratch, 6);
        compute_encoder.set_output_array(hf_scratch, 7);
        compute_encoder.set_bytes(T, 8);
        compute_encoder.set_output_array(state_cache, 9);

        auto grid = MTL::Size(32, Dv, B * Hv);
        auto threads = MTL::Size(32, 4, 1);
        compute_encoder.dispatch_threads(grid, threads);
      }

      {
        std::string base_name =
            fmt::format("seq_gated_delta_vjp_{}{}", suffix, ckpt_suffix);

        auto delta_kernel = get_gated_delta_vjp_kernel(
            d,
            base_name,
            vectorized_g ? base_name + "_vecg" : base_name,
            vjp_consts);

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
        compute_encoder.set_output_array(dg_acc, 12);
        compute_encoder.set_output_array(db_acc, 13);
        compute_encoder.set_output_array(dh, 14);

        auto grid = MTL::Size(32, Dv, B * Hv);
        auto threads = MTL::Size(32, 4, 1);
        compute_encoder.dispatch_threads(grid, threads);
      }
      break;
    }
    default: {
      throw std::runtime_error(
          "NYI: Only sequential and chunk size 16 are supported for vjp");
    }
  }

  if (stage_fp32) {
    copy_gpu(dq_acc, dq, CopyType::General, s);
    copy_gpu(dk_acc, dk, CopyType::General, s);
    copy_gpu(dv_acc, dv, CopyType::General, s);
    copy_gpu(dg_acc, dg, CopyType::General, s);
    copy_gpu(db_acc, db, CopyType::General, s);
  }
}

} // namespace mlx::core::fast
