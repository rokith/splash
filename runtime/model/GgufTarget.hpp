#pragma once

// Source adapter for a Qwen GGUF.

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "model/ExpertStore.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/QwenHybridLayout.hpp"
#include "model/TargetImages.hpp"

namespace splash::model {

// The one GGUF of a target directory, or every part of a split one
// (NAME-0000K-of-0000N.gguf, K = 1..N) in split order.
[[nodiscard]] std::vector<std::filesystem::path> findTargetGgufs(const std::filesystem::path &directory);

// The images, from a GGUF's metadata with what streams: the layers' first.
struct GgufTargetPlan final {
  uint32_t layerImages = 0;
  std::function<std::vector<gguf::Image>(const GgufFile &, gguf::PlanOptions)> images;
};
// For families gguf::planImages plans; a family that plans its own declares an overload beside its layout.
template <class Layout> [[nodiscard]] GgufTargetPlan ggufTargetPlan(const Layout &layout) {
  return {layout.layers, [layout](const GgufFile &file, gguf::PlanOptions options) {
            return gguf::planImages(file, Layout::ggufArchitecture, layout, options);
          }};
}

class GgufTargetLoader final : public TargetImages {
public:
  // table.cacheBytes streams the table's rows (streamTable()); experts.memoryBytes streams a MoE
  // target's routed experts (streamedExperts()).
  GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                   const std::vector<std::filesystem::path> &paths, const GgufTargetPlan &plan,
                   SparseRowStoreOptions table = {}, ExpertStoreOptions experts = {},
                   gguf::Float16Weights weights = gguf::Float16Weights::Published);
  GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                   const std::vector<std::filesystem::path> &paths, std::string_view architecture,
                   const QwenTargetDimensions &geometry, SparseRowStoreOptions table = {},
                   ExpertStoreOptions experts = {},
                   gguf::Float16Weights weights = gguf::Float16Weights::Published);
  // The images `plan` makes of the GGUF at `paths` instead (a DSpark draft's,
  // gguf::planDSparkImages): each of `layers` layers' image, then the head's
  // and the embedding's, every routed expert loading with its layer, each a
  // component of `directory` (draft/ for a draft's) of the model.
  GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                   const std::vector<std::filesystem::path> &paths,
                   const std::function<std::vector<gguf::Image>(const GgufFile &)> &plan, uint32_t layers,
                   std::string directory = "target/");

  [[nodiscard]] WeightFile layer(uint32_t index);
  [[nodiscard]] WeightFile head();
  [[nodiscard]] WeightFile embedding();
  [[nodiscard]] WeightFile table();

  // None when the table loads.
  [[nodiscard]] std::optional<StreamedTable> streamTable() const;
  [[nodiscard]] const GgufFile &file() const noexcept { return planned_->source.file(); }
  // The row store's options of a streamed table, its memory none where the
  // table loads: a family whose table lies in a file of its own
  // (DeepSeek-V4.1's Engram) streams it through them.
  [[nodiscard]] const SparseRowStoreOptions &tableOptions() const noexcept { return TargetImages::tableOptions(); }
  // The input rotation of a Prism ML GGUF, which planImages checked names
  // every quantized tensor of the target and its token table.
  [[nodiscard]] const std::optional<GgufRotation> &rotation() const noexcept { return file().rotation(); }

private:
  struct Planned {
    explicit Planned(const std::vector<std::filesystem::path> &paths) : source(paths) {}
    OpenGguf source;
    std::vector<gguf::Image> images;
  };
  GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images, std::shared_ptr<Planned> planned,
                   const GgufTargetPlan &plan, SparseRowStoreOptions table, ExpertStoreOptions experts,
                   gguf::Float16Weights weights);
  GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images, std::shared_ptr<Planned> planned,
                   const std::function<std::vector<gguf::Image>(const GgufFile &)> &plan, uint32_t layers,
                   std::string directory);
  [[nodiscard]] WeightFile open(size_t index);

  metal::MetalBackend &backend_;
  WeightImages &weightImages_;
  std::shared_ptr<Planned> planned_;
  uint32_t layers_ = 0;
  // The model's directory its images are components of.
  std::string directory_ = "target/";
};

} // namespace splash::model
