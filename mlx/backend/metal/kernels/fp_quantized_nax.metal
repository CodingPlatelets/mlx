// Copyright © 2025-2026 Apple Inc.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/fp_quantized_nax.h"

#define instantiate_mxfp8_gather_qmv_wide(type) \
  instantiate_kernel("mxfp8_gather_qmv_wide_" #type, mxfp8_gather_qmv_wide, type)

instantiate_mxfp8_gather_qmv_wide(float)
instantiate_mxfp8_gather_qmv_wide(float16_t)
instantiate_mxfp8_gather_qmv_wide(bfloat16_t)

///////////////////////////////////////////////////////////////////////////////
// fp_qmm_t_nax, fp_gather_qmm_t_nax, fp_qmm_t_nax_splitk
///////////////////////////////////////////////////////////////////////////////

#define instantiate_qmm(name, type, mode, group_size, bits, has_global_scale, aligned_n, batch, bm, bn, wm, wn) \
  instantiate_kernel(   \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_" #has_global_scale "_alN_" #aligned_n "_batch_" #batch "_bm_" #bm "_bn_" #bn "_wm_" #wm "_wn_" #wn, \
      fp_ ##name,       \
      type,             \
      group_size,       \
      bits,             \
      has_global_scale, \
      aligned_n,        \
      batch,            \
      bm,               \
      64,               \
      bn,               \
      wm,               \
      wn)

#define instantiate_qmm_wm2_wn2(name, type, mode, group_size, bits, has_global_scale, aligned_n, batch, bm, bn) \
  instantiate_qmm(name, type, mode, group_size, bits, has_global_scale, aligned_n, batch, bm, bn, 2, 2)

#define instantiate_qmm_aligned(name, type, mode, group_size, bits, has_global_scale, bm, bn) \
  instantiate_qmm_wm2_wn2(name, type, mode, group_size, bits, has_global_scale, 0, 0, bm, bn) \
  instantiate_qmm_wm2_wn2(name, type, mode, group_size, bits, has_global_scale, 1, 0, bm, bn)

#define instantiate_qmm_aligned_batched(name, type, mode, group_size, bits, has_global_scale, bm, bn) \
  instantiate_qmm_wm2_wn2(name, type, mode, group_size, bits, has_global_scale, 0, 0, bm, bn)         \
  instantiate_qmm_wm2_wn2(name, type, mode, group_size, bits, has_global_scale, 0, 1, bm, bn)         \
  instantiate_qmm_wm2_wn2(name, type, mode, group_size, bits, has_global_scale, 1, 0, bm, bn)         \
  instantiate_qmm_wm2_wn2(name, type, mode, group_size, bits, has_global_scale, 1, 1, bm, bn)

#define instantiate_qmm_all(type, mode, group_size, bits, has_global_scale)                          \
  instantiate_qmm_aligned_batched(qmm_t_nax, type, mode, group_size, bits, has_global_scale, 64, 64) \
  instantiate_qmm_aligned_batched(qmm_t_nax, type, mode, group_size, bits, has_global_scale, 32, 64) \
  instantiate_qmm_aligned(gather_qmm_t_nax, type, mode, group_size, bits, has_global_scale, 64, 64)

#define instantiate_qmm_all_missing_global_scale(type, mode, group_size, bits)              \
  instantiate_qmm_wm2_wn2(qmm_t_nax_splitk, type, mode, group_size, bits, 0, 1, 0, 32, 64)  \
  instantiate_qmm_wm2_wn2(qmm_t_nax_splitk, type, mode, group_size, bits, 0, 1, 0, 64, 64)  \

// Specializations for staged qmm_t_nax and qmm_t_nax_splitk.
#define instantiate_qmm_staged_all_missing_global_scale(type, mode, group_size, bits) \
  instantiate_qmm(qmm_t_nax, type, mode, group_size, bits, 0, 1, 0, 64, 64, 4, 1)     \
  instantiate_qmm(qmm_t_nax, type, mode, group_size, bits, 0, 1, 1, 64, 64, 4, 1)     \
  instantiate_qmm(qmm_t_nax_splitk, type, mode, group_size, bits, 0, 1, 0, 64, 64, 4, 1)

#define instantiate_mxfp8_qmm_short_tile(type, bm, bn, wm) \
  instantiate_qmm(qmm_t_nax, type, mxfp8, 32, 8, 0, 1, 0, bm, bn, wm, 1) \
  instantiate_qmm(qmm_t_nax, type, mxfp8, 32, 8, 0, 1, 1, bm, bn, wm, 1) \
  instantiate_qmm(qmm_t_nax_splitk, type, mxfp8, 32, 8, 0, 1, 0, bm, bn, wm, 1)

#define instantiate_mxfp8_qmm_short(type) \
  instantiate_mxfp8_qmm_short_tile(type, 16, 32, 1) \
  instantiate_mxfp8_qmm_short_tile(type, 32, 32, 2) \
  instantiate_mxfp8_qmm_short_tile(type, 32, 64, 2) \
  instantiate_mxfp8_qmm_short_tile(type, 64, 32, 4)

///////////////////////////////////////////////////////////////////////////////
// fp_gather_qmm_rhs_nax
///////////////////////////////////////////////////////////////////////////////

#define instantiate_grouped_qmm(name, type, mode, group_size, bits, has_global_scale, transpose, bm, bn) \
  instantiate_kernel(   \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_" #has_global_scale "_t_" #transpose "_bm_" #bm "_bn_" #bn, \
      fp_ ## name,      \
      type,             \
      group_size,       \
      bits,             \
      has_global_scale, \
      transpose,        \
      bm,               \
      bn,               \
      64,               \
      2,                \
      2)

#define instantiate_grouped_qmm_all(type, mode, group_size, bits, has_global_scale)                      \
  instantiate_grouped_qmm(gather_qmm_rhs_nax, type, mode, group_size, bits, has_global_scale, 0, 32, 64) \
  instantiate_grouped_qmm(gather_qmm_rhs_nax, type, mode, group_size, bits, has_global_scale, 0, 64, 64) \
  instantiate_grouped_qmm(gather_qmm_rhs_nax, type, mode, group_size, bits, has_global_scale, 1, 32, 64) \
  instantiate_grouped_qmm(gather_qmm_rhs_nax, type, mode, group_size, bits, has_global_scale, 1, 64, 64)

#define instantiate_mxfp8_grouped_staged_variant(type, bm, aligned, lhs, suffix) \
  instantiate_kernel(                           \
      "mxfp8_gather_qmm_rhs_staged_" #type "_bm_" #bm "_bn_64" suffix, \
      fp_gather_qmm_rhs_staged, type, bm, aligned, lhs)

#define instantiate_mxfp8_grouped_staged(type, bm) \
  instantiate_mxfp8_grouped_staged_variant(type, bm, true, false, "") \
  instantiate_mxfp8_grouped_staged_variant(type, bm, false, false, "_tail") \
  instantiate_mxfp8_grouped_staged_variant(type, bm, true, true, "_lhs_1") \
  instantiate_mxfp8_grouped_staged_variant(type, bm, false, true, "_tail_lhs_1")

#define instantiate_mxfp8_grouped_swiglu(bm) \
  instantiate_kernel(                      \
      "mxfp8_gather_qmm_rhs_swiglu_bm_" #bm "_bn_32_lhs_0", \
      fp_gather_qmm_rhs_swiglu, bm, false) \
  instantiate_kernel(                      \
      "mxfp8_gather_qmm_rhs_swiglu_bm_" #bm "_bn_32_lhs_1", \
      fp_gather_qmm_rhs_swiglu, bm, true)

instantiate_kernel("mxfp8_gather_qmm_rhs_tiles_bm_32", fp_gather_qmm_rhs_tiles, 32)
instantiate_kernel("mxfp8_gather_qmm_rhs_tiles_bm_64", fp_gather_qmm_rhs_tiles, 64)
instantiate_mxfp8_grouped_staged(float16_t, 32)
instantiate_mxfp8_grouped_staged(float16_t, 64)
instantiate_mxfp8_grouped_staged(bfloat16_t, 32)
instantiate_mxfp8_grouped_staged(bfloat16_t, 64)
instantiate_mxfp8_grouped_swiglu(32)
instantiate_mxfp8_grouped_swiglu(64)
#if __METAL_VERSION__ >= 410 && defined(__HAVE_TENSOR_MULTIPLANE__)
instantiate_kernel("mxfp8_gather_qmm_rhs_mixed_bm_32", fp_gather_qmm_rhs_mixed, 32)
instantiate_kernel("mxfp8_gather_qmm_rhs_mixed_bm_64", fp_gather_qmm_rhs_mixed, 64)
#endif

///////////////////////////////////////////////////////////////////////////////
// fp_qmv_nax
///////////////////////////////////////////////////////////////////////////////

#define instantiate_qmv_nax(name, type, mode, group_size, bits, has_global_scale, wk, bn) \
  instantiate_kernel(   \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_wk_" #wk "_bn_" #bn, \
      fp_ ## name,      \
      type,             \
      group_size,       \
      bits,             \
      wk,               \
      bn)

#define instantiate_qmv_nax_all_missing_global_scale(type, mode, group_size, bits) \
  instantiate_qmv_nax(qmv_nax, type, mode, group_size, bits, 0, 8, 32)

///////////////////////////////////////////////////////////////////////////////
// Instantiation
///////////////////////////////////////////////////////////////////////////////

#define instantiate_quantized_all(type, mode, group_size, bits, has_global_scale) \
  instantiate_qmm_all(type, mode, group_size, bits, has_global_scale)             \
  instantiate_grouped_qmm_all(type, mode, group_size, bits, has_global_scale)

#define instantiate_quantized_all_missing_global_scale(type, mode, group_size, bits) \
  instantiate_qmm_all_missing_global_scale(type, mode, group_size, bits)             \
  instantiate_qmv_nax_all_missing_global_scale(type, mode, group_size, bits)

#define instantiate_quantized_all_types(mode, group_size, bits, has_global_scale) \
  instantiate_quantized_all(float, mode, group_size, bits, has_global_scale)      \
  instantiate_quantized_all(float16_t, mode, group_size, bits, has_global_scale)  \
  instantiate_quantized_all(bfloat16_t, mode, group_size, bits, has_global_scale) \

#define instantiate_quantized_all_types_missing_global_scale(mode, group_size, bits) \
  instantiate_quantized_all_missing_global_scale(float, mode, group_size, bits)      \
  instantiate_quantized_all_missing_global_scale(float16_t, mode, group_size, bits)  \
  instantiate_quantized_all_missing_global_scale(bfloat16_t, mode, group_size, bits) \
  instantiate_qmm_staged_all_missing_global_scale(float16_t, mode, group_size, bits) \
  instantiate_qmm_staged_all_missing_global_scale(bfloat16_t, mode, group_size, bits)

instantiate_quantized_all_types(mxfp4, 32, 4, 0)
instantiate_quantized_all_types(mxfp8, 32, 8, 0)
instantiate_quantized_all_types(nvfp4, 16, 4, 0)
instantiate_quantized_all_types(nvfp4, 16, 4, 1)
instantiate_quantized_all_types_missing_global_scale(mxfp4, 32, 4)
instantiate_quantized_all_types_missing_global_scale(mxfp8, 32, 8)
instantiate_quantized_all_types_missing_global_scale(nvfp4, 16, 4)
instantiate_mxfp8_qmm_short(float16_t)
instantiate_mxfp8_qmm_short(bfloat16_t)
// clang-format on
