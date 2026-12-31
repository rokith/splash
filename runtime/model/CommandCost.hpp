#pragma once

// What a prefill command may hold and what a command or a pass of it does, in the model's units. No value is a time the
// model guesses.

#include "metal/abi/ExecutionGeometry.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>

namespace splash::model {

struct LayerRange final {
  uint32_t first = 0, end = 0;
  bool operator==(const LayerRange &) const = default;
};
// The layers a pass from layer `first` runs with `passesLeft` passes left, itself included: an even share.
[[nodiscard]] constexpr LayerRange passLayers(uint32_t first, uint32_t passesLeft, uint32_t layers) noexcept {
  return {first, first + (layers - first) / passesLeft};
}
// The first rows of a lone prompt's command, which in its first pass run the layers before `end` alone while the SSD
// reads the streamed table's rows of the others (1.9.3).
struct PrefillLead final {
  uint32_t rows = 0;  // none without a lead
  uint32_t end = 0;
  // A lead and the rows behind it in its chunk each hold more, so that they take the kernels of a chunk.
  static constexpr uint32_t kFewRows = 64;
  explicit operator bool() const noexcept { return rows != 0; }
  bool operator==(const PrefillLead &) const = default;
};

// The capabilities of one prefill command that differ between models; the scheduler takes them anew between commands.
// The fields are the union of upstream 1.9.3's (tableLayer, expertLoads: the streamed table's lead and the store's
// loads a pass may start) and feat/ds41-1.7.7's (maximumPasses, lanesPastChunk, verifyRows: GDN/ANE pass limits and
// the verify rows a decode cycle reserves). The order is the declaration order both sides' designated initializers
// need, so a reader may keep either side's list of field names.
struct CommandLimits final {
  uint32_t commandRows = 0;      // of one command, all lanes together
  uint32_t layers = 1;           // the target's layers, and the most passes
  uint32_t tableLayer = 0;       // the layer that reads a streamed table's rows, where a prompt may lead; else 0
  uint32_t maximumPasses = 1;    // the most passes of one command: a layer each, so `layers`; 1 with the Neural
                                  // Engine FFN split, which takes a chunk's layers whole (QwenTarget::requirePrefill)
  // The fewest rows the command's faster path takes; commands below it are priced apart.
  uint32_t minimumUnitRows = 1;
  uint32_t lanesPastChunk = 1;   // lanes whose rows may run past a chunk as the lanes fill the chunks in order: 1
                                  // with GDN state, whose prefill group has one scratch cell for the state between a
                                  // lane's parts (ExecutionLimits::prefillTokenBudget), else every lane
  uint32_t lanes = SPLASH_DEFAULT_LANES;  // the most requests the runtime runs at once
  uint32_t verifyRows = SPLASH_QWEN_VERIFY_ROWS;  // 每 lane 一轮最多验证的行数（ModelCapabilities::verifyRows）
  // Lanes whose history may hold pages of only an index while the command runs; 0 for K/V that does not spill.
  uint32_t indexPageLanes = 0;
  bool streamsWeights = false;   // commands then run in layer passes, each reading only its layers' weights
  uint32_t expertLoads = 0;      // the most a pass may hold (ExpertStore::commandLoads), 0 where none load
  // The most query-key pairs of one attention layer, which the GPU's wait limit binds and only fewer rows lower.
  // Planning keeps to it; the runtime does not refuse more.
  uint64_t attentionPairs = std::numeric_limits<uint64_t>::max();
  bool operator==(const CommandLimits &) const = default;
};

// The most layers before the end of a lead in a command of `rows` rows: the first pass's, never the last, whose output
// rows its chunks share. The lead, the rest of its chunk and each further chunk load a led layer's experts in turn.
[[nodiscard]] constexpr uint32_t leadLayers(uint32_t passes, const CommandLimits &limits, uint32_t rows) noexcept {
  const uint32_t pass = passLayers(0, passes, limits.layers).end, most = passes > 1 ? pass : pass - 1;
  if (!limits.expertLoads) return most;
  const uint32_t chunks = (rows + SPLASH_PREFILL_TOKEN_BUDGET - 1) / SPLASH_PREFILL_TOKEN_BUDGET;
  return std::min(most, limits.expertLoads > pass ? (limits.expertLoads - pass) / chunks : 0);
}

// One lane of a prefill command as the engine would run it.
struct PrefillLane final {
  uint32_t position = 0;    // rows already in its K/V (BatchItem::promptOffset)
  uint32_t rows = 0;        // rows this command adds
  uint32_t indexPages = 0;  // pages before the command's end holding only their index when it runs (ds41)
  bool operator==(const PrefillLane &) const = default;
};

// What a command or one pass of it does.
struct CommandWork final {
  uint64_t attentionPairs = 0;      // query-key pairs over the attention layers run
  // The pairs of the target's heaviest attention layer, whatever the pass.
  uint64_t layerAttentionPairs = 0;
  uint64_t weightReadBytes = 0;     // weights read from the SSD on demand
  uint64_t spilledKvReadBytes = 0;  // spilled K/V read from the SSD
  bool operator==(const CommandWork &) const = default;
};

// One completed command or pass.
struct CommandSample final {
  CommandWork work;                       // realized, not expected
  double wallMilliseconds = 0.0;
  double imageEncodeMilliseconds = 0.0;   // the encode command ahead of a prefill (Runtime::prefillAsync, ds41)
  bool representative = true;             // false when the completion added work of its own
};

// What planning asks a model, on the engine thread with no command in flight.
//
// Two entry points, one per generation of the cost model: upstream 1.9.3 asks for the work of a whole command
// (prefillWork(lanes)) and feat/ds41-1.7.7 for the work of one pass (prefillWork(lanes, first, passesLeft), (0, 1)
// being the whole command). Each default turns the other's answer into its own, so a model may override either one:
// a class that overrides only the whole-command form prices every pass as the whole command, which is what 1.9.3's
// bound (layerAttentionPairs "whatever the pass") assumes; a class that overrides only the pass form answers the
// whole command with its first pass. A model that overrides neither recurses, which no model does.
class PrefillWorkSource {
public:
  virtual ~PrefillWorkSource() = default;
  // Expected work of a whole command. The lanes fill its chunks in order.
  [[nodiscard]] virtual CommandWork prefillWork(std::span<const PrefillLane> lanes) const {
    return prefillWork(lanes, 0, 1);
  }
  // Expected work of a pass from layer `first` with `passesLeft` passes left (passLayers) of a prefill command
  // whose lanes fill its chunks in order, with the residency now.
  [[nodiscard]] virtual CommandWork prefillWork(std::span<const PrefillLane> lanes, uint32_t /*first*/,
                                               uint32_t /*passesLeft*/) const {
    return prefillWork(lanes);
  }
};

} // namespace splash::model
