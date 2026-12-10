#include "model/Nanbeige.hpp"
#include "model/QwenTargetLoader.hpp"

#include <cstring>
#include <map>
#include <vector>

namespace splash::model {
namespace {

// Attaches a Prism ML GGUF's input rotation, as Qwen3.8-27B's does
// (Qwen3_8.cpp): every block projection multiplies H (D x), the token table
// gathers D (H r), and the signs come from the GGUF's metadata. Nanbeige's
// release holds no rotation; this serves one if a publisher ever ships it.
void rotateInputs(metal::MetalBackend &backend, NanbeigeWeights &weights, const GgufRotation &rotation) {
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  std::map<uint32_t, metal::MetalBuffer> signs;
  std::string identity = weights.manifestFingerprintSha256 + " input rotation";
  for (const auto &[width, values] : rotation.signs) {
    metal::MetalBuffer buffer = backend.allocateBuffer(width, metal::BufferStorage::Shared, "rotation-signs");
    std::memcpy(buffer.contents(), values.data(), width);
    identity += " " + std::to_string(width) + ":" +
                weightDigest(std::span(reinterpret_cast<const uint8_t *>(values.data()), values.size()));
    signs.emplace(width, std::move(buffer));
  }
  const auto signsOf = [&](uint32_t width) {
    const auto found = signs.find(width);
    if (found == signs.end()) throw WeightStoreError("the rotation has no signs of width " + std::to_string(width));
    return found->second;
  };
  const auto rotate = [&](ops::Projection &projection) { projection.rotation.signs = signsOf(projection.inputSize); };
  for (auto &layer : weights.layers)
    std::visit([&](auto &mixer) {
      rotate(mixer.inputProjection);
      rotate(mixer.outputProjection);
    }, layer.mixer);
  rotate(weights.logitsProjection);
  weights.tokenEmbedding.rotation.signs = signsOf(weights.tokenEmbedding.inputSize);
  weights.manifestFingerprintSha256 = weightDigest(identity);
  weights.actualAllocatedBytes += metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
}

// Its attention holds no q/k norms (NanbeigeLayout's attentionQkNorm), so
// readQwenAttention (QwenTargetLoader.cpp) leaves its norms out of every
// layer. The attention kernels bind them (PagedAttention.cpp
// projectionBindings) and normKernel (ops/Normalization.cpp) requires a
// buffer of the head's width, so each layer's norms load as the identity's
// F32 multipliers, which its plain qkv variant (kernels/shared/
// attention_qkv.metal) binds but reads none.
void identityQkNorms(metal::MetalBackend &backend, NanbeigeWeights &weights) {
  const std::vector<float> ones(weights.layout.attentionHeadDimension, 1.0F);
  const uint64_t bytes = uint64_t{weights.layout.attentionHeadDimension} * kFloat32Bytes;
  for (auto &layer : weights.layers) {
    auto *attention = std::get_if<QwenAttentionWeights>(&layer.mixer);
    if (!attention) continue;
    for (ops::NormWeights *norm : {&attention->queryNorm, &attention->keyNorm}) {
      norm->buffer = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "nanbeige-qk-norms");
      std::memcpy(norm->buffer.contents(), ones.data(), bytes);
      norm->float32 = true;
    }
  }
}

} // namespace

const ops::BlockMoeWeights *qwenMoeBlock(const NanbeigeLayerWeights &) noexcept { return nullptr; }
std::optional<ops::SwiGluProjections> denseFfn(const NanbeigeLayerWeights &layer) noexcept {
  return ops::SwiGluProjections{&layer.gateProjection, &layer.upProjection, &layer.downProjection};
}

NanbeigeWeights loadNanbeigeWeights(metal::MetalBackend &backend, NanbeigeLayout layout,
                                    const QwenTargetFiles &files) {
  const auto readFfn = [&](WeightFile &file, NanbeigeLayerWeights &layer, const BlockTargetFormat &format, uint32_t) {
    layer.gateProjection = format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-gate");
    layer.upProjection = format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-up");
    layer.downProjection = format.projection(file, layout.hiddenSize, layout.intermediateSize, "mlp-down");
  };
  NanbeigeWeights weights = loadQwenTarget<NanbeigeWeights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &) {
        NanbeigeWeights result = readQwenTargetWeights<NanbeigeWeights>(layout, loader, format, readFfn);
        identityQkNorms(backend, result);
        return result;
      });
  if (const auto *gguf = std::get_if<std::reference_wrapper<GgufTargetLoader>>(&files))
    if (const std::optional<GgufRotation> &rotation = gguf->get().rotation()) rotateInputs(backend, weights, *rotation);
  return weights;
}

} // namespace splash::model