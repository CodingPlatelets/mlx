// Copyright © 2026 Apple Inc.
#pragma once

#include <sstream>
#include <stdexcept>

#include "mlx/array.h"
#include "mlx/utils.h"

namespace mlx::core::gdn {

inline void validate_gated_delta_shape(
    const array& a,
    const Shape& expected,
    const char* name) {
  if (a.shape() != expected) {
    std::ostringstream msg;
    msg << "[gated_delta_update] " << name << " must have shape " << expected
        << ", got " << a.shape();
    throw std::invalid_argument(msg.str());
  }
}

inline void validate_gated_delta_inputs(
    const array& q,
    const array& k,
    const array& v,
    const array& g,
    const array& beta,
    const array* h0,
    const array* mask = nullptr) {
  if (q.ndim() != 4) {
    throw std::invalid_argument(
        "[gated_delta_update] q must have rank 4 [B, T, Hk, Dk]");
  }
  if (v.ndim() != 4) {
    throw std::invalid_argument(
        "[gated_delta_update] v must have rank 4 [B, T, Hv, Dv]");
  }
  const auto B = q.shape(0);
  const auto T = q.shape(1);
  const auto Hk = q.shape(2);
  const auto Dk = q.shape(3);
  const auto Hv = v.shape(2);
  const auto Dv = v.shape(3);
  if (Hk == 0 || Hv == 0 || Hv % Hk != 0) {
    throw std::invalid_argument(
        "[gated_delta_update] Hv must be a positive multiple of positive Hk");
  }
  validate_gated_delta_shape(k, q.shape(), "k");
  validate_gated_delta_shape(v, {B, T, Hv, Dv}, "v");
  if (g.ndim() != 3 && g.ndim() != 4) {
    throw std::invalid_argument(
        "[gated_delta_update] g must have rank 3 [B, T, Hv] or rank 4 [B, T, Hv, Dk]");
  }
  if (g.ndim() == 4) {
    validate_gated_delta_shape(g, {B, T, Hv, Dk}, "g");
  } else {
    validate_gated_delta_shape(g, {B, T, Hv}, "g");
  }
  validate_gated_delta_shape(beta, {B, T, Hv}, "beta");
  if (h0) {
    validate_gated_delta_shape(*h0, {B, Hv, Dv, Dk}, "initial_state");
  }
  if (mask) {
    validate_gated_delta_shape(*mask, {B, T}, "mask");
  }
}

} // namespace mlx::core::gdn
