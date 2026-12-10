// Copyright © 2026 Apple Inc.
#pragma once

namespace mlx::gdn {

enum NaxStage : unsigned short { Legacy, Prepare, Propagate };

template <int C>
struct GatedDeltaChunkData {
  static constexpr int matrix_size() {
    return C * (C + (C == 16 ? 4 : 16)) / 2;
  }

  static constexpr int rows_offset() {
    return 2 * matrix_size() + (C == 16 ? 4 : 0);
  }

  static constexpr int record_size() {
    return rows_offset() + 4 * C;
  }
};

} // namespace mlx::gdn
