#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// LayerNorm epsilons, unsuffixed as SPLASH_RMS_EPSILON.
#define SPLASH_VISION_NORM_EPSILON 1e-6
#define SPLASH_INKLING_VISION_NORM_EPSILON 1e-5
#define SPLASH_MUSE_GLIMMER_VISION_NORM_EPSILON 1e-5
// The bases of the axial RoPE.
#define SPLASH_INKLING_VISION_ROPE_THETA 10000.0
#define SPLASH_MUSE_GLIMMER_VISION_ROPE_THETA 10000.0
#define SPLASH_PIXTRAL_VISION_ROPE_THETA 10000.0
// CLIP's normalization of pixels in [0, 1], by channel.
#define SPLASH_PIXTRAL_VISION_MEAN {0.48145466, 0.4578275, 0.40821073}
#define SPLASH_PIXTRAL_VISION_DEVIATION {0.26862954, 0.26130258, 0.27577711}

struct VisionGridParams {
  uint32_t grid_height;
  uint32_t grid_width;
};

static_assert(sizeof(VisionGridParams) == 8,
              "Vision grid parameters are 8 bytes on both sides");

// Grid in patches; frames: 1 for an image, which fills both temporal slots, or
// 2; pool x pool patches are averaged before the merge.
struct MuseGlimmerGridParams {
  uint32_t grid_height;
  uint32_t grid_width;
  uint32_t frames;
  uint32_t pool;
};

static_assert(sizeof(MuseGlimmerGridParams) == 16,
              "Muse Glimmer grid parameters are 16 bytes on both sides");

// Grid in patches; the content's pixels lie at its top left and the rest is padding, -1 on the 0-255 scale.
struct InklingPatchifyParams {
  uint32_t grid_width;
  uint32_t content_height;
  uint32_t content_width;
};

static_assert(sizeof(InklingPatchifyParams) == 12,
              "Inkling patchify parameters are 12 bytes on both sides");

// DeepSeek-V4.1 视觉编码器 RMSNorm 平滑项与 2D RoPE 频基（vision.py 常量）。
#define SPLASH_DEEPSEEK41_VISION_NORM_EPSILON 1e-6f
#define SPLASH_DEEPSEEK41_VISION_ROPE_THETA 10000.0f

struct DeepSeek41VisionRmsParams {
  uint32_t rows;
  uint32_t padded_rows;
  uint32_t width;
  float epsilon;
};

static_assert(sizeof(DeepSeek41VisionRmsParams) == 16,
              "DeepSeek-V4.1 vision RMSNorm parameters are 16 bytes on both sides");

struct DeepSeek41VisionSwigluParams {
  uint32_t rows;
  uint32_t padded_rows;
  uint32_t inter_dim;
  uint32_t reserved;
};

static_assert(sizeof(DeepSeek41VisionSwigluParams) == 16,
              "DeepSeek-V4.1 vision SwiGLU parameters are 16 bytes on both sides");

struct DeepSeek41VisionUnfoldParams {
  uint32_t grid_height;
  uint32_t grid_width;
  uint32_t out_rows;
  uint32_t padded_out_rows;
};

static_assert(sizeof(DeepSeek41VisionUnfoldParams) == 16,
              "DeepSeek-V4.1 vision unfold parameters are 16 bytes on both sides");

struct DeepSeek41VisionAssembleParams {
  uint32_t llm_height;
  uint32_t llm_width;
  uint32_t hidden_size;
  uint32_t reserved;
};

static_assert(sizeof(DeepSeek41VisionAssembleParams) == 16,
              "DeepSeek-V4.1 vision assemble parameters are 16 bytes on both sides");

struct VisionQkvParams {
  uint32_t tokens;
  uint32_t padded_tokens;
};

static_assert(sizeof(VisionQkvParams) == 8,
              "Vision QKV parameters are 8 bytes on both sides");
