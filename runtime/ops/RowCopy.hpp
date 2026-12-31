#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/Weights.hpp"

#include <cstdint>

namespace splash::ops {

// Rows of `stride` values from row `row` on, of which a copy takes the values from `column` on.
struct RowRegion final {
  uint32_t row = 0;
  uint32_t stride = 0;
  uint32_t column = 0;
  FloatOutput element = FloatOutput::BFloat16;
};

// Copies rows between two regions, rounding each value once where fp32 goes into bf16.
class RowCopy final {
public:
  static void add(metal::CommandGraph &graph, metal::MetalBuffer source,
                  RowRegion from, metal::MetalBuffer destination, RowRegion to,
                  uint32_t rows, uint32_t width);
  // 将分组主序 bf16 缓冲 [groups][groupRowStride][groupWidth] 的前 rows 行
  // 单次拼装为行主序 [rows][groups * groupWidth]（替代多组串行 RowCopy）。
  static void addJoinGroups(metal::CommandGraph &graph, metal::MetalBuffer source,
                            metal::MetalBuffer destination, uint32_t groups,
                            uint32_t rows, uint32_t groupRowStride,
                            uint32_t groupWidth);
};

} // namespace splash::ops
