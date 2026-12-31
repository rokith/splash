#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Widths, strides and columns are in bf16 values (ops::RowCopy).
struct RowCopyParams {
  uint32_t rows;
  uint32_t width;
  uint32_t source_row;
  uint32_t source_stride;
  uint32_t source_column;
  uint32_t destination_row;
  uint32_t destination_stride;
  uint32_t destination_column;
};

static_assert(sizeof(RowCopyParams) == 32,
              "Row copy parameters are 32 bytes on both sides");

// 将 [groups][group_row_stride][group_width] 分组主序 bf16 缓冲中的前 rows 行
// 单次拼装回 [rows][groups * group_width] 行主序缓冲（ops::RowCopy::addJoinGroups）。
struct JoinGroupsParams {
  uint32_t groups;
  uint32_t rows;
  uint32_t group_row_stride;
  uint32_t group_width;
};

static_assert(sizeof(JoinGroupsParams) == 16,
              "Join groups parameters are 16 bytes on both sides");
