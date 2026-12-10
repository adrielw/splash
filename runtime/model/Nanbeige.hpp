#pragma once

// Nanbeige (Nanbeige/Nanbeige4.3-3B; GGUF architecture nanbeige, model type
// nanbeige): a plain pre-norm dense decoder of the Qwen hybrid's blocks, as
// Flint's, over a config.json whose keys sit at its top level (flatConfig):
//  - Every layer attends (fullAttentionPeriod 1, no GDN): 48 query heads over
//    8 KV heads of 128, whole heads rotated (RoPE over 64 pairs, theta
//    1.2e8), with no output gate and no learned sinks (attentionGate,
//    attentionSinks false), whose queries alone the q projection holds.
//  - Its attention holds no q/k norms (attentionQkNorm false): its GGUFs hold
//    only attn_norm and ffn_norm per layer and output_norm at the head, so
//    its loader leaves the q/k norms out (QwenTargetLoader.cpp
//    readQwenAttention) and fills them with the identity's F32 multipliers
//    (Nanbeige.cpp), which its kernels bind but read none (kernels/shared/
//    attention_qkv.metal's plain variant). Its RMS epsilon is 1e-5
//    (rmsEpsilon), which its kernels compute SPLASH_RMS_EPSILON's -- below a
//    bf16's rounding at every row whose mean square is above it.
//  - Every FFN a dense SwiGLU (QwenFfnKind::Dense), gate, up and down.
//  - Its config states num_loops 2 (kNumLoops): the 22-layer stack runs twice
//    a token. This family's first cut runs it single-pass, its layers its
//    weight layers; the two-pass loop (LayerLoop{22, 0, 22, 2},
//    model/LayerLoop.hpp) is the follow-up, whose DFlash2 draft --
//    num_target_layers 44, reading the applications 1, 10, 22, 32 and 40 --
//    the looped target serves, and whose attention heads (48 over 8) the draft
//    kernels are not built for yet.
// Its target is the Qwen3.5 architecture's (model/QwenTarget.cpp) over its
// layers. Its weights load from a GGUF; its release holds none quantized, so
// an MLX checkpoint of it loads only once one is quantized.

#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <optional>
#include <string_view>

namespace splash::model {

struct NanbeigeLayout final : QwenHybridLayout {
  // Its config's model type, whose keys its config.json holds at its top
  // level, and its GGUFs' architecture.
  static constexpr std::string_view modelType = "nanbeige";
  static constexpr bool flatConfig = true;
  static constexpr std::string_view ggufArchitecture = "nanbeige";
  // The loop its config states (num_loops), which this family's first cut
  // runs single-pass (its layers its weight layers).
  static constexpr uint32_t kNumLoops = 2;

  // Nanbeige4.3-3B's, its first family (kFamilies): its window is the native
  // one, and its vocabulary's last token is the one its DFlash2 draft's mask
  // rows read (dflash_config mask_token_id).
  constexpr NanbeigeLayout()
      : QwenHybridLayout{{.nativeContextTokens = 524'288,
                          .layers = 22,
                          .hiddenSize = 3072,
                          .vocabularySize = 166'144,
                          // The q projection holds its queries alone: 48 heads
                          // of 128, then the 8 KV heads' keys and values.
                          .packedFullWidth = 8192,
                          .attentionWidth = 6144,
                          .attentionQueryHeads = 48,
                          .attentionKvHeads = 8,
                          .attentionHeadDimension = 128,
                          .attentionGate = false,
                          .attentionSinks = false,
                          .attentionQkNorm = false,
                          // Its GGUFs keep their norms F32, as Flint's.
                          .float32NormsOnly = true,
                          // No q/k norms to measure: the identity's.
                          .attentionNormMean = 1.0F,
                          .rmsEpsilon = 1e-5,
                          // Whole heads rotate (rope.dimension_count 128).
                          .rotaryPairs = 64,
                          .rotaryTheta = 120'000'000.0F,
                          .fullAttentionPeriod = 1,
                          .maskToken = 166'143,
                          // <|endoftext|> and the turn end <|im_end|>.
                          .stopTokens = {166'102, 166'101},
                          .ffnKind = QwenFfnKind::Dense,
                          .intermediateSize = 10'752},
                         "Nanbeige-3B"} {}
  bool operator==(const NanbeigeLayout &) const = default;
};

// A layer: its norms before its attention and before its FFN, its attention
// (QwenAttentionWeights, whose q/k norms load as the identity's), and its
// dense FFN's projections.
struct NanbeigeLayerWeights final {
  ops::NormWeights inputNorm;
  QwenMixerWeights mixer;
  ops::NormWeights postAttentionNorm;
  ops::Projection gateProjection;
  ops::Projection upProjection;
  ops::Projection downProjection;
};

using NanbeigeWeights = QwenTargetWeights<NanbeigeLayout, NanbeigeLayerWeights>;

[[nodiscard]] NanbeigeWeights loadNanbeigeWeights(metal::MetalBackend &backend, NanbeigeLayout layout,
                                                 const QwenTargetFiles &files);

// Its every layer's FFN is dense (QwenTarget.hpp's qwenMoeBlock).
[[nodiscard]] const ops::BlockMoeWeights *qwenMoeBlock(const NanbeigeLayerWeights &layer) noexcept;
[[nodiscard]] std::optional<ops::SwiGluProjections> denseFfn(const NanbeigeLayerWeights &layer) noexcept;

} // namespace splash::model