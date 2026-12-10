// Copyright © 2026 Apple Inc.
#pragma once

#include <metal_stdlib>

// Six low bits count negative gates. The upper bits count zero gates.
// Subtracting prefixes gives the decay on any interval, even across a reset.
struct GatedDeltaDecay {
  float log_product;
  uint gates;
};

METAL_FUNC float gated_delta_scale(float x, float scale) {
  return scale == 0.0f ? 0.0f : scale * x;
}

METAL_FUNC GatedDeltaDecay gated_delta_decay_prefix(float gate) {
  return {
      metal::simd_prefix_inclusive_sum(
          gate == 0.0f ? 0.0f : metal::fast::log(metal::abs(gate))),
      metal::simd_prefix_inclusive_sum(gate == 0.0f ? 64u : uint(gate < 0.0f))};
}

METAL_FUNC float gated_delta_decay(float log_product, uint gates) {
  if (gates >= 64) {
    return 0.0f;
  }
  const float magnitude = metal::fast::exp(log_product);
  return (gates & 1) ? -magnitude : magnitude;
}

METAL_FUNC float gated_delta_decay(
    GatedDeltaDecay end,
    GatedDeltaDecay start = {}) {
  return gated_delta_decay(
      end.log_product - start.log_product, end.gates - start.gates);
}
