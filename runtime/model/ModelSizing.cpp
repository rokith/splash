#include "model/ModelSizing.hpp"

#include "model/DSpark.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/ExpertStore.hpp"
#include "model/GgufPreparation.hpp"
#include "model/GgufTarget.hpp"
#include "model/LoraAdapter.hpp"
#include "model/ModelFactory.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "model/VisionLoader.hpp"
#include "model/WeightSource.hpp"

#include <span>
#include <type_traits>
#include <vector>

namespace splash::model {
namespace {

// The prompt whose table rows an automatic row cache holds.
constexpr uint64_t kTableShareTokens = 128 * 1024;

// The stores of a streamed table of rows of `rowBytes`: its smallest, and
// the share an automatic row cache takes at most.
void sizeTableStores(StreamableWeights &weights, uint64_t rowBytes, const SparseRowStoreOptions &rows) {
  const uint64_t working = SparseRowStore::workingBytes(rowBytes, rows.prefetchRows, rows.stageRows);
  weights.tableMinimumBytes = working + SparseRowStore::cacheBytesFor(1, rowBytes);
  // A stage takes a prefill chunk's ids (SparseRowStoreOptions::stageRows).
  weights.tableShareBytes =
      working + SparseRowStore::cacheBytesFor(kTableShareTokens / ExecutionLimits::prefillTokenBudget * rows.stageRows,
                                              rowBytes);
}

uint64_t loadedBytes(std::span<const gguf::Image> images) {
  uint64_t bytes = 0;
  for (const gguf::Image &image : images)
    bytes += gguf::loadedBytes(image);
  return bytes;
}

// What a target's weights take with every part `streams` lets stream, and what each such part adds where it loads.
template <class Layout, class Plan>
StreamableWeights targetWeights(const Layout &layout, const Plan &plan, gguf::PlanOptions streams,
                                uint32_t layerImages) {
  streams.streamExperts = streams.streamExperts && layout.ffnKind == QwenFfnKind::SparseMoe;
  StreamableWeights result{.tableName = layout.streamsTokenTable ? "token table" : "PLE table",
                           .tableLoads = layout.streamsTokenTable};
  std::vector<gguf::Image> streamed;
  try {
    streamed = plan(streams);
  } catch (const GgufError &error) {
    if (!streams.streamTable)
      throw;
    // A table that cannot stream loads with the weights; any other failure recurs in the plan without it.
    result.tableRefusal = error.what();
    streams.streamTable = false;
    streamed = plan(streams);
  }
  result.loadedBytes = loadedBytes(streamed);
  for (const gguf::Image &image : streamed)
    if (image.streamedRows) {
      result.tableBytes =
          loadedBytes(plan({.streamExperts = streams.streamExperts, .weights = streams.weights})) - result.loadedBytes;
      result.tableRowBytes = image.streamedRows->rowBytes;
      sizeTableStores(result, image.streamedRows->rowBytes, streamedTableRows(layout));
      // A token table loads where memory holds it, so an automatic row cache takes no more than its smallest.
      if (layout.streamsTokenTable) result.tableShareBytes = result.tableMinimumBytes;
    }
  if (streams.streamExperts) {
    result.expertBytes =
        loadedBytes(plan({.streamTable = result.tableBytes != 0, .weights = streams.weights})) - result.loadedBytes +
        residentExpertSlotsBytes(layout.experts);
    StreamedBlocks blocks;
    blocks.blocks = gguf::streamedExperts(std::span(streamed).first(layerImages));
    result.expertMinimumBytes = ExpertStore::minimumBytes(blocks, layout.moeBlockShape());
    result.expertWholeStoreBytes = ExpertStore::wholeBytes(blocks, layout.moeBlockShape());
  }
  return result;
}

// DeepSeek-V4.1's Engram tables, the last part of its split `target`
// (deepSeek41EngramTables): a table that only streams, through a row cache,
// or, where `streams` leaves it to load, more than a Mac holds. The hash's
// buffers, from the metadata, load with the weights.
// 原生 safetensors 检查点同样如此：行数取自各层 engram.embed，行宽为真 FP8 的 dim + dim/32 字节。
void addEngramTables(StreamableWeights &weights, const DeepSeek41Layout &layout, uint64_t rows, uint64_t rowBytes,
                     bool streams) {
  weights.tableStreamsOnly = true;
  weights.loadedBytes += deepSeek41EngramHashBytes(layout);
  const uint64_t bytes = rows * rowBytes;
  if (!streams) {
    weights.loadedBytes += bytes;
    return;
  }
  weights.tableBytes = bytes;
  weights.tableRowBytes = rowBytes;
  sizeTableStores(weights, rowBytes, streamedTableRows(layout));
}

// The bytes of the images of DSpark's GGUF in `root / "draft"`, its experts
// with its layers, plus its own quantized lm_head image when built from
// `root / "target"`.
uint64_t dsparkImageBytes(const std::filesystem::path &root, const ModelDescriptor &descriptor) {
  const auto *target = std::get_if<DeepSeek41Layout>(&descriptor.target);
  const std::optional<std::filesystem::path> path = findDSparkGguf(root / "draft");
  if (!target || !path) throw std::invalid_argument("a DSpark draft serves DeepSeek-V4.1 from its GGUF in draft/");
  const OpenGguf file(std::vector<std::filesystem::path>{*path});
  const DSparkLayout layout = readDSparkLayout(file.file(), *target);
  uint64_t bytes = 0;
  for (const gguf::Image &image :
       gguf::planDSparkImages(file.file(), layout.layers, layout.targetLayerCount, layout.markovRank))
    bytes += image.bytes;
  bytes += dsparkLmHeadImageBytes(root / "target", descriptor.targetSource == TargetSource::Gguf, layout);
  return bytes;
}

} // namespace

StreamableWeights streamableWeights(const std::filesystem::path &root, const ModelDescriptor &descriptor,
                                    gguf::PlanOptions streams) {
  StreamableWeights result = std::visit(
      [&](const auto &layout) {
        const std::filesystem::path directory = root / "target";
        if (descriptor.targetSource == TargetSource::Gguf) {
          const OpenGguf target(findTargetGgufs(directory));
          const GgufTargetPlan plan = ggufTargetPlan(layout);
          StreamableWeights weights = targetWeights(
              layout,
              [&](gguf::PlanOptions options) { return plan.images(target.file(), readingValues(options)); },
              streams, plan.layerImages);
          // DeepSeek-V4.1's Engram table, the last part of its split target: rows and a row of the encoder.
          if constexpr (std::is_same_v<std::decay_t<decltype(layout)>, DeepSeek41Layout>) {
            const DeepSeek41EngramTables tables = deepSeek41EngramTables(target.file(), layout);
            addEngramTables(weights, layout, tables.table.rows, tables.table.rowBytes, streams.streamTable);
          }
          return weights;
        }
        const SafetensorsCheckpoint checkpoint(directory, SourceContents::Files, &descriptor.oqh);
        const SafetensorsTargetPlan plan = safetensorsTargetPlan(layout, descriptor.integerSchemes);
        StreamableWeights weights = targetWeights(
            layout,
            [&](gguf::PlanOptions options) { return plan.images(checkpoint, readingValues(options)).images; },
            streams, plan.layerImages);
        if constexpr (std::is_same_v<std::decay_t<decltype(layout)>, DeepSeek41Layout>) {
          const uint64_t dim = layout.deepseek.engramHeadDimension;
          addEngramTables(weights, layout, deepSeek41SafetensorsEngramRows(checkpoint, layout), dim + dim / 32,
                           streams.streamTable);
        }
        return weights;
      },
      descriptor.target);
  // A DFlash's draft images load with the weights, a DSpark's count as the draft's bytes.
  if (descriptor.draft.dflash()) result.draftBytes = draftImageBytes(root / "draft", descriptor.draft);
  if (descriptor.draft.dspark()) result.draftBytes = dsparkImageBytes(root, descriptor);
  result.loadedBytes += result.draftBytes;
  if (descriptor.loopAdapter)
    result.loadedBytes += qwen4LoopImageBytes(*descriptor.loopAdapter, std::get<Qwen4ExpLayout>(descriptor.target));
  if (descriptor.lora)
    result.loadedBytes += loraAdapterBytes(
        root / "lora", *descriptor.lora,
        std::visit([](const auto &layout) { return loraTargetShapes(layout); }, descriptor.target));
  if (const auto vision = planVisionLoader(root, descriptor)) result.loadedBytes += vision->image().bytes;
  return result;
}

} // namespace splash::model
