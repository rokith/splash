#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/VerifyTree.h"

#include <atomic>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace splash::ops {

// A lane's rows among a command's packed rows, so lanes of different row counts share a dispatch.
using LaneRows = SplashLaneRows;
using TreeRow = SplashTreeRow;

// The rows of a lane the narrow GDN decode kernels hold.
inline constexpr uint32_t kNarrowLaneRows = SPLASH_GDN_NARROW_ROWS;
static_assert(kNarrowLaneRows == SPLASH_DRAFT_QUERY_ROWS && kNarrowLaneRows <= SPLASH_TARGET_VERIFY_ROWS,
              "the narrow cap's rows run on the narrow GDN kernels");

// The least lane cap a decode step of `rows` rows over `lanes` lanes needs:
// that of the narrow GDN decode kernels (SPLASH_GDN_NARROW_ROWS) while the
// step's rows give each lane no more, which took 13-19% less time than
// those of sixteen over a layer's 8-row chains (DRAM-cold, an M6); else a
// verify block's most. A forced step's cap, and --verify-rows all's; a
// cycle's own step takes the wide cap below it too where its allocation gives
// a lane more than the narrow cap (model::StepCosts::choose).
// 运行期宽 lane 上限：DeepSeek-V4.1 用满 SPLASH_TARGET_VERIFY_ROWS（宽 Copy Draft，长复制链一周期
// 最多接受 31 个 token），其余家族受 GDN / relative attention 宽 kernel 所限为 SPLASH_QWEN_VERIFY_ROWS。
// 模型创建时设定（Runtime::Impl）。
// ponytail: 进程级全局，一个进程只跑一个模型；同进程多模型时改为随 Runtime 传递。
inline std::atomic<uint32_t> gWideLaneCap{SPLASH_QWEN_VERIFY_ROWS};
// `lanes` 路时的宽上限：DS41 每 lane 按 laneCap 定距排布（deepSeek41LaneStride），一步占 lanes × laneCap 行，
// 不得超过 SPLASH_MAXIMUM_STEP_ROWS；超出时退回 SPLASH_QWEN_VERIFY_ROWS（8 × 16 = 128）。
[[nodiscard]] inline uint32_t wideLaneCap(uint32_t lanes = 1) noexcept {
  const uint32_t cap = gWideLaneCap.load(std::memory_order_relaxed);
  return uint64_t{lanes} * cap > SPLASH_MAXIMUM_STEP_ROWS ? SPLASH_QWEN_VERIFY_ROWS : cap;
}
inline void setWideLaneCap(uint32_t cap) {
  if (cap <= kNarrowLaneRows || cap > SPLASH_TARGET_VERIFY_ROWS) throw std::invalid_argument("invalid wide lane cap");
  gWideLaneCap.store(cap, std::memory_order_relaxed);
}

[[nodiscard]] inline uint32_t verifyLaneCap(uint32_t rows, uint32_t lanes) noexcept {
  return rows <= uint64_t{kNarrowLaneRows} * lanes ? kNarrowLaneRows : wideLaneCap(lanes);
}

// A decode step's rows, packed in lane order, each lane 1 to `laneCap` of them; a kernel's grid spans the cap.
struct StepRows final {
  uint32_t lanes = 0;
  uint32_t rows = 0;
  uint32_t laneCap = 0;
};

inline void requireStepRows(const StepRows &step) {
  if (!step.lanes || step.lanes > SPLASH_MAXIMUM_BATCH_WIDTH || !step.laneCap ||
      step.laneCap > SPLASH_TARGET_VERIFY_ROWS || step.rows < step.lanes ||
      step.rows > uint64_t{step.lanes} * step.laneCap)
    throw std::invalid_argument("invalid decode step rows");
// 注意：这里不校验 lanes × laneCap ≤ SPLASH_MAXIMUM_STEP_ROWS。1.9.3 的一步把各 lane 的行紧凑排布
// （packedRows），lanes × laneCap 只是每 lane 的上上限（64 × 16 = 1024），真正占用的行数 rows 才受
// 512 行的步骤上限约束；ds41 侧 8 × 32 = 256 的定距排布同样满足。arena 侧由 RuntimeArenas 单独校验。
}

// A command's rows as its layout on the device holds them, each sequence 1 to `bound` rows. A kernel's grid spans the
// bound; a row past its sequence's rows writes nothing.
struct LayoutRows final {
  uint32_t sequences = 0;
  uint32_t rows = 0;
  uint32_t bound = 0;
};

inline void requireLayoutRows(const LayoutRows &rows, uint32_t limit = std::numeric_limits<uint32_t>::max()) {
  if (!rows.sequences || rows.sequences > SPLASH_MAXIMUM_BATCH_WIDTH || !rows.bound || rows.bound > limit ||
      rows.rows < rows.sequences || rows.rows > uint64_t{rows.sequences} * rows.bound)
    throw std::invalid_argument("invalid layout rows");
}

} // namespace splash::ops
