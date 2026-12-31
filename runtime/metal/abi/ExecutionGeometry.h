#pragma once

// Constants shared by host and shader compilation.
// A draft's block beside other lanes, and the longest of a lane alone (ops::ExecutionPlans::draftBlockRows).
#define SPLASH_DRAFT_QUERY_ROWS 8u
#define SPLASH_DRAFT_LONG_QUERY_ROWS 16u
#define SPLASH_DRAFT_MOST_PROPOSAL_TOKENS (SPLASH_DRAFT_LONG_QUERY_ROWS - 1u)
#define SPLASH_DRAFT_PROPOSAL_TOKENS 7u
// The most rows of a lane's verify block: its anchor's and the rows proposed
// after it, a chain or a tree of them (metal/abi/VerifyTree.h), which may
// hold more rows than the draft's block: alternatives beside the draft's
// proposals, and chains deeper than them. Every target kernel of a verify
// takes blocks of 1 to this many rows a lane: a decode cycle's bounds follow
// it, the KV a lane's block writes past the context
// (SPLASH_SPECULATIVE_SCRATCH_TOKENS), the KV the engine holds for a lane's
// cycle and the decode arena's rows. Sixteen: a replay of 17,432 served
// cycles estimated trees of up to 16 rows a lane, the draft's proposals with
// lookup branches, to decode 28% faster than the draft's eight rows on
// Qwen3.8-27B. 32 为 ABI 上限与 lane 自有缓冲的步长（HNRow ds41-1.7.7：DeepSeek-V4.1
// 的宽 Copy Draft 用满 32 行）；各家族实际每 lane 行数见 QwenHybridLayout::verifyRows，
// 引擎预留、协议上限与解码步行数随之。
#define SPLASH_TARGET_VERIFY_ROWS 32u
// 带 GDN 或 relative attention 的家族（Qwen/Flint/Inkling）的 verify 块上限（HNRow ds41-1.7.7）：
// 其宽 kernel（gdn.metal 的 _r16、relative attention 的 _r16）按 16 行编排 threadgroup 内存，
// GDN 的 tape（abi/GDN.h）也按 16 行分配。运行期 lane 宽上限见 ops::wideLaneCap。
#define SPLASH_QWEN_VERIFY_ROWS 16u
// The rows of a lane's verify block and of its pending path that the narrow
// GDN decode kernels hold (kernels/decode/gdn.metal, those without _r16, which
// hold SPLASH_QWEN_VERIFY_ROWS): a draft's block, a chain or a tree. A step
// takes them when none of its lanes may hold more rows (ops::verifyLaneCap)
// and none of its pending paths holds more (ops::GDN::addDecode).
#define SPLASH_GDN_NARROW_ROWS 8u
// Four times the targets' native window, the most YaRN serves.
#define SPLASH_MAXIMUM_CONTEXT_TOKENS 1048576u
// The KV slots past the context a decode cycle writes: a lane's block at the
// context's last position stores its rows from there, at most 31 past it
// (a family's verifyRows - 1: 15 for Qwen, 31 for DeepSeek-V4.1).
#define SPLASH_SPECULATIVE_SCRATCH_TOKENS                                  \
  (SPLASH_TARGET_VERIFY_ROWS - 1u)
#define SPLASH_MAXIMUM_PHYSICAL_KV_TOKENS                                  \
  (SPLASH_MAXIMUM_CONTEXT_TOKENS + SPLASH_SPECULATIVE_SCRATCH_TOKENS)
// draft_verify_rows takes a thread a verify row (64 x 16 = 1,024, the most),
// and DraftTreeParams must fit in 4 KB inline.
#define SPLASH_MAXIMUM_BATCH_WIDTH 64u
#define SPLASH_MAXIMUM_STEP_ROWS 512u
#define SPLASH_DEFAULT_LANES 4u
#define SPLASH_PREFILL_TOKEN_BUDGET 2048u
// The most rows of a layer's run of expert passes: two chunks of a group.
#define SPLASH_PREFILL_EXPERT_ROWS (2u * SPLASH_PREFILL_TOKEN_BUDGET)
#define SPLASH_DRAFT_SLIDING_WINDOW 2048u
#define SPLASH_TARGET_KV_BLOCK_TOKENS 32u
// Attention runs a sequence's rows in tiles, each over at most SPLASH_ATTENTION_MAXIMUM_SPLITS history splits.
#define SPLASH_ATTENTION_TILE_ROWS 8u
#define SPLASH_ATTENTION_MAXIMUM_SPLITS 128u
#define SPLASH_TARGET_SAMPLING_SHARDS 16u
// Threads per group sampling a row over the whole vocabulary, and the most
// tokens a bracket orders in threadgroup memory.
#define SPLASH_TARGET_VOCABULARY_THREADS 1024u
// The most context tokens matched before an excluded token (ExcludedTokenParams, metal/abi/Sampling.h).
#define SPLASH_EXCLUSION_CONTEXT_TOKENS 6u
// A power of two: the merge's simdgroup holds each shard's sixteen in 32 / shards lanes.
#define SPLASH_DRAFT_SAMPLING_MOST_SHARDS 32u
// Candidates the draft selector keeps per proposal position.
#define SPLASH_DRAFT_CANDIDATES 16u
#define SPLASH_DRAFT_SELECTOR_RANK 256u
// Rows of a value head's state a scan threadgroup carries, 128 columns each; a thread owns 16 columns of two rows.
#define SPLASH_GDN_SCAN_STATE_ROWS 16u
#define SPLASH_GDN_SCAN_THREADS 64u
// Unsuffixed, so the host compares a configuration's double exactly and the kernels take a float.
#define SPLASH_RMS_EPSILON 1e-6
#define SPLASH_RMS_EPSILON_E5 1e-5
#define SPLASH_RMS_EPSILON_E8 1e-8
// X(epsilon, kernel Epsilon type (kernels/common/rms_inverse.h), kernel name suffix).
#define SPLASH_RMS_EPSILONS(X)                                                 \
  X(SPLASH_RMS_EPSILON, RmsEpsilon, )                                          \
  X(SPLASH_RMS_EPSILON_E5, RmsEpsilonE5, _e5)                                  \
  X(SPLASH_RMS_EPSILON_E8, RmsEpsilonE8, _e8)
// Norms within these bounds run norm_rms_staged, which holds a row in threadgroup memory.
#define SPLASH_STAGED_NORM_WIDTH 2048u
#define SPLASH_STAGED_NORM_ROWS 64u
#define SPLASH_STAGED_NORM_THREADS 1024u
