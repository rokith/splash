// The GDN decode kernels of sixteen simdgroups a threadgroup, apart so that gdn.metal's compile unchanged.
#include "metal/kernels/common/gdn_decode.h"

// As gdn.metal: the wide (_r16) entries hold SPLASH_QWEN_VERIFY_ROWS rows, not
// the family's SPLASH_TARGET_VERIFY_ROWS, which DeepSeek-V4.1 raised to 32 (a
// GDN tape and its decode threadgroups are laid out for the Qwen verify block).
#define GDN_DECODE_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, W) \
  GDN_DECODE_KERNEL(Name##_sg16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_GDN_NARROW_ROWS, W, \
                     float, 16) \
  GDN_DECODE_KERNEL(Name##_sg16_bf16_state, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, \
                     SPLASH_GDN_NARROW_ROWS, W, bfloat, 16) \
  GDN_DECODE_KERNEL(Name##_sg16_r16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_QWEN_VERIFY_ROWS, W, \
                     float, 16) \
  GDN_DECODE_KERNEL(Name##_sg16_bf16_state_r16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, \
                     SPLASH_QWEN_VERIFY_ROWS, W, bfloat, 16)
#define GDN_DECODE_TABLE_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Layout, W) \
  GDN_DECODE_TABLE_KERNEL(Name##_sg16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_GDN_NARROW_ROWS, \
                           Layout, W, float, 16) \
  GDN_DECODE_TABLE_KERNEL(Name##_sg16_bf16_state, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, \
                           SPLASH_GDN_NARROW_ROWS, Layout, W, bfloat, 16) \
  GDN_DECODE_TABLE_KERNEL(Name##_sg16_r16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, \
                           SPLASH_QWEN_VERIFY_ROWS, Layout, W, float, 16) \
  GDN_DECODE_TABLE_KERNEL(Name##_sg16_bf16_state_r16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, \
                           SPLASH_QWEN_VERIFY_ROWS, Layout, W, bfloat, 16)
GDN_DECODE_SHAPES(GDN_DECODE_ENTRY, GDN_DECODE_TABLE_ENTRY)

#undef GDN_DECODE_ENTRY
#undef GDN_DECODE_TABLE_ENTRY
#undef GDN_DECODE_SHAPES
#undef GDN_DECODE_STATES
#undef GDN_DECODE_KERNEL
#undef GDN_DECODE_TABLE_KERNEL
#undef GDN_DECODE_BODY
#undef GDN_DECODE_THREADS
#undef GDN_DECODE_BUFFERS
