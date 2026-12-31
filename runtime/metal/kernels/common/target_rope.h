#pragma once

#include <metal_stdlib>

using namespace metal;

// The cosine and sine of the target's RoPE: interleaved M-RoPE takes frequency `pair` on axis pair % 3; `scale` is
// YaRN's attention factor.
inline float2 target_rope_pair(uint3 position, device const float *inverse_frequencies, uint pair,
                               float scale) {
  const float angle = float(position[pair % 3]) * inverse_frequencies[pair];
  const float turns = round(angle * 0.15915493667125702f);
  float reduced = fma(-turns, 6.28125f, angle);
  reduced = fma(-turns, 0.0019353071693331003f, reduced);
  reduced = fma(-turns, 1.0253131677018246e-11f, reduced);
  return float2(cos(reduced), sin(reduced)) * scale;
}
