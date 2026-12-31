#pragma once
// The int8-activation prefill tile, for the dense GEMMs and the MoE experts.
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/matmul_lanes.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;

// `storage_rows` are the rows the codes and scales hold; `plane_input_size` the inputs a row of the planes holds.
struct PrefillInt8Shape {
  uint input_size, rows, storage_rows, out_stride, out_offset, plane_input_size;
};

// 256 项两半字节查找表（512 字节常驻常量缓存）：单次查表将 MXFP4 单字节的低/高 4 位 E2M1 编码同时无损解码为 signed int8（2*E2M1，范围 -12..12）。
#define SPLASH_E2M1_ROW(hi)                                                                                            \
  char2(0, hi), char2(1, hi), char2(2, hi), char2(3, hi), char2(4, hi), char2(6, hi), char2(8, hi), char2(12, hi),    \
  char2(0, hi), char2(-1, hi), char2(-2, hi), char2(-3, hi), char2(-4, hi), char2(-6, hi), char2(-8, hi), char2(-12, hi)
constant constexpr char2 kE2M1x2[256] = {
    SPLASH_E2M1_ROW(0),   SPLASH_E2M1_ROW(1),  SPLASH_E2M1_ROW(2),  SPLASH_E2M1_ROW(3),
    SPLASH_E2M1_ROW(4),   SPLASH_E2M1_ROW(6),  SPLASH_E2M1_ROW(8),  SPLASH_E2M1_ROW(12),
    SPLASH_E2M1_ROW(0),   SPLASH_E2M1_ROW(-1), SPLASH_E2M1_ROW(-2), SPLASH_E2M1_ROW(-3),
    SPLASH_E2M1_ROW(-4),  SPLASH_E2M1_ROW(-6), SPLASH_E2M1_ROW(-8), SPLASH_E2M1_ROW(-12),
};
#undef SPLASH_E2M1_ROW

// 4 档 E8M0 指数差左移查表（2 KiB 常驻常量缓存）：sh ∈ {0, 1, 2, 3} 对应 (2*E2M1) << sh（范围 -96..96，int8 无损），
// 消除运行时标量左移指令，配合 64 组 E8M0 合并折叠使 MXFP4 与 af4g64 同频单次折叠。
#define SPLASH_E2M1_ROW_S(s, hi)                                                                                       \
  char2(0 * (1 << (s)), (hi) * (1 << (s))), char2(1 * (1 << (s)), (hi) * (1 << (s))),                                  \
      char2(2 * (1 << (s)), (hi) * (1 << (s))), char2(3 * (1 << (s)), (hi) * (1 << (s))),                              \
      char2(4 * (1 << (s)), (hi) * (1 << (s))), char2(6 * (1 << (s)), (hi) * (1 << (s))),                              \
      char2(8 * (1 << (s)), (hi) * (1 << (s))), char2(12 * (1 << (s)), (hi) * (1 << (s))),                             \
      char2(0 * (1 << (s)), (hi) * (1 << (s))), char2(-1 * (1 << (s)), (hi) * (1 << (s))),                             \
      char2(-2 * (1 << (s)), (hi) * (1 << (s))), char2(-3 * (1 << (s)), (hi) * (1 << (s))),                            \
      char2(-4 * (1 << (s)), (hi) * (1 << (s))), char2(-6 * (1 << (s)), (hi) * (1 << (s))),                            \
      char2(-8 * (1 << (s)), (hi) * (1 << (s))), char2(-12 * (1 << (s)), (hi) * (1 << (s)))
#define SPLASH_E2M1_TABLE_S(s)                                                                                         \
  {                                                                                                                    \
      SPLASH_E2M1_ROW_S(s, 0),   SPLASH_E2M1_ROW_S(s, 1),   SPLASH_E2M1_ROW_S(s, 2),   SPLASH_E2M1_ROW_S(s, 3),       \
      SPLASH_E2M1_ROW_S(s, 4),   SPLASH_E2M1_ROW_S(s, 6),   SPLASH_E2M1_ROW_S(s, 8),   SPLASH_E2M1_ROW_S(s, 12),      \
      SPLASH_E2M1_ROW_S(s, 0),   SPLASH_E2M1_ROW_S(s, -1),  SPLASH_E2M1_ROW_S(s, -2),  SPLASH_E2M1_ROW_S(s, -3),      \
      SPLASH_E2M1_ROW_S(s, -4),  SPLASH_E2M1_ROW_S(s, -6),  SPLASH_E2M1_ROW_S(s, -8),  SPLASH_E2M1_ROW_S(s, -12),     \
  }
constant constexpr char2 kE2M1x2Shifted[4][256] = {
    SPLASH_E2M1_TABLE_S(0),
    SPLASH_E2M1_TABLE_S(1),
    SPLASH_E2M1_TABLE_S(2),
    SPLASH_E2M1_TABLE_S(3),
};
#undef SPLASH_E2M1_TABLE_S
#undef SPLASH_E2M1_ROW_S

// 功能：使用 32 位寄存器常量位图无查表将 4 位 E2M1 编码精确解码为 (2*E2M1) << sh（无常量缓存随机访存，支持 0..3 位左移合并折叠）。
// 参数：n 低 4 位为 MXFP4 编码（bit3 为符号位，bit0..2 为幅值索引 0..7）；sh 左移位数（0..3，结果范围 -96..96）。
// 返回值：等价于 kFP4Values[n & 15] << sh 的有符号 int8 值。
inline char mxfp4_int8(uint n, uint sh = 0u) {
  const int mag = int((0xC8643210u >> ((n & 7u) << 2)) & 0xFu);
  return char(((n & 8u) ? -mag : mag) << sh);
}

// 功能：四路向量化将 MXFP4 的 E8M0 指数解码为半倍 FP32 缩放因子 2^(e - 128)，与 2*E2M1 相乘精确还原原始权重。
// 参数：e 4 个 8 位无符号 E8M0 指数（含 0/1 次正规数与 2..255 正规指数，与 FmtMXFP4::coef 逐位一致）。
// 返回值：对应的 4 通道 FP32 缩放因子向量。
inline float4 mxfp4_e8m0_half_scale4(uchar4 e) {
  const uint4 eu = uint4(e);
  const uint4 bits = select((eu - 1u) << 23u, uint4(0x00200000u) << eu, eu < 2u);
  return as_type<float4>(bits);
}

constant constexpr int kInt8FragM = 16;  // HNRow ds41-1.7.7: MXFP4/NAX tile 的 M 面碎片行数

// This lane's (column, row) in matmul2d's int8 16x16 fragment layout, the operands' and the destination's, which
// gguf-projection checks on each family. Taking the destination's from get_multidimensional_index instead loads each
// element's scales alone: up to 25% more time (16-core M5 Pro, measured).
inline short2 prefill_int8_coord(ushort lane) {
  const short qid = lane >> 2;
  return short2(((qid & 2) | (lane & 1)) * 4, (qid & 4) | ((lane >> 1) & 3));
}

// Four 5-bit codes: the step's nibbles and the fifth bits of chunk byte `b` at slots {0, 4, 1, 5} (or, shifted by
// two, {2, 6, 3, 7}) moved to bit 4 of each byte.
inline uint prefill_int8_fifth(uint b) {
  return ((b & 1u) | ((b & 0x10u) << 4) | ((b & 2u) << 15) | ((b & 0x20u) << 19)) << 4;
}


constant uint kInt8Parts [[function_constant(GGUF_CONSTANT_PREFILL_INT8_PARTS)]];
constant uint kInt8Pair [[function_constant(GGUF_CONSTANT_PREFILL_INT8_PAIR)]];
constant uint kInt8Halves [[function_constant(GGUF_CONSTANT_PREFILL_INT8_HALVES)]];
constant uint kInt8Team = kInt8Pair ? 2 : kInt8Parts;
constant constexpr int kInt8FragN = 32, kInt8FragK = 16, kInt8RowFrags = 2, kInt8Elements = 16;
// Runs of four columns that a row of a fragment's sums holds in a lane.
constant constexpr ushort kInt8Runs = kInt8FragN / MatmulLaneQuads::Stride;

// An array in its place would stay in memory, several times slower.
template <class T> struct Int8Pair {
  T first, second;
  T operator[](int i) const { return i ? second : first; }
};

// Both nibbles' fifth bits, placed for prefill_int8_fifth.
inline uint prefill_int8_fifths(uint b) { return b | (b << 4); }
// The fifth bits of slots {0, 4, 1, 5}, or {2, 6, 3, 7} where `odd`, at bit 4 of each byte.
inline uint prefill_int8_fifth(uint fifths, int odd) {
  return ((fifths << (4 - 2 * odd)) | (fifths << (19 - 2 * odd))) & 0x10101010u;
}

// Int8 rows in device memory. A row past `last` reads row `last`, which the tile never writes.
struct Int8DeviceRows {
  device const char *codes;
  device const float2 *scales;
  uint input_size, storage_rows, last;
  uint quad(uint m, uint at) const {
    return *((device const uint *)(codes + ulong(min(m, last)) * input_size + at));
  }
  float2 scale(uint m, uint g) const { return scales[ulong(g) * storage_rows + min(m, last)]; }
};

// The fragment schedule and the activations' slot order are adapted from oMLX's oQ A8 kernel (Apache-2.0 notice in
// THIRD_PARTY_NOTICES). In fragment step t (0-3) of a group, lane column x supplies inputs 16x + 4t to 16x + 4t + 3.

// Sums a simdgroup's 32 columns over groups g_begin, g_begin + stride, ... in the destination's layout. Early loads a
// group's scales before the matmuls; else uniform Q4_K's weights' load beside the last of them, the others' after.
template <uint F, bool Early, ushort Fragments, class Rows>
__attribute__((always_inline)) inline void int8_group_sums(device const uchar *w0, device const uchar *w1,
                                                           device const uchar *meta, uint plane_input_size,
                                                           uint column0, Rows rows, uint row0, uint g_begin,
                                                           uint g_end, uint stride, ushort lane,
                                                           thread float (&sums)[Fragments][kInt8Elements]) {
  using namespace mpp::tensor_ops;
  static_assert(Fragments <= 2, "a fragment's int32 sums are acc0 or acc1");
  constexpr bool kAffine = quant_affine_format(F), kUniform = F == GGUF_FMT_Q4K_UNIFORM;
  constexpr int BITS = kUniform ? 4 : int(quant_affine_bits(F));
  static_assert(BITS == 4 || (kAffine && BITS == 5), "codes of 4 bits, or an affine format's of 5");
  constexpr uint T = QUANT_TILE_ROWS;
  const uint plane_groups32 = plane_input_size / 32, plane_units = plane_input_size / GGUF_PREFILL_INT8_GROUP;
  // Taken here rather than from get_multidimensional_index, which would load each element's scales alone.
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const int cx = coord.x >> 2;

  constexpr auto desc = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, kInt8FragN, kInt8FragK, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, kInt8FragN, kInt8FragK, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  matmul2d<desc_set, execution_simdgroup> op_set;
  auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

#pragma unroll
  for (int f = 0; f < Fragments; ++f)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) sums[f][e] = 0.0f;

  // A column tile never straddles two plane tiles, so all of the lane's weight columns lie in one.
  const uint n_lane = column0 + coord.y;
  const ulong record = ulong(n_lane / T) * plane_groups32 * T + n_lane % T + ulong(cx >> 1) * T;
  device const uchar *wl0 = w0 + record * 16 + 8 * (cx & 1);
  device const uchar *wl1 = w1 + record * 4 + 2 * (cx & 1);
  // s and z as two bf16 in one uint.
  const uint n_run = column0 + coord.x;
  device const uint *ml = (device const uint *)(meta) + ulong(n_run / T) * plane_units * T + n_run % T;
  const uint m_base = row0 + coord.y;
  // `first` sets the fragment's sums instead of adding to them.
  const auto step = [&](int f, uint at, bool first) __attribute__((always_inline)) {
#pragma unroll
    for (int r = 0; r < 2; ++r) int8_put(ct_a, r * 4, rows.quad(m_base + f * GGUF_FRAGMENT_ROWS + r * 8, at));
    if (first) {
      if (f == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1);
    } else {
      if (f == 0) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1);
    }
  };
  // Not in arrays, which the GPU compiler would keep in memory, several times slower.
  struct Coefficients {
    uint4 sz0, sz1;                    // an affine format's
    half4 pair0, pair1, pair2, pair3;  // uniform Q4_K's, two columns each
    float2 sa[Fragments][2];
  };
  device const half2 *pairs =
      reinterpret_cast<device const half2 *>(meta) + quant_tile_index(n_run, 0, plane_input_size / 256);
  const auto weight_scales = [&](uint g, thread Coefficients &c) __attribute__((always_inline)) {
    if constexpr (kAffine) {
      c.sz0 = *((device const uint4 *)(ml + ulong(g) * T));
      c.sz1 = *((device const uint4 *)(ml + ulong(g) * T + 16));
    } else {
      device const half4 *at = reinterpret_cast<device const half4 *>(pairs + ulong(g / 4) * T);
      c.pair0 = at[0], c.pair1 = at[1], c.pair2 = at[8], c.pair3 = at[9];
    }
  };
  const auto row_scales = [&](uint g, thread Coefficients &c) __attribute__((always_inline)) {
#pragma unroll
    for (int f = 0; f < Fragments; ++f)
#pragma unroll
      for (int r = 0; r < 2; ++r) c.sa[f][r] = rows.scale(m_base + f * GGUF_FRAGMENT_ROWS + r * 8, g);
  };
  const auto scale = [&](thread const Coefficients &c, int e) __attribute__((always_inline)) {
    if constexpr (kUniform) {
      const half4 of = e >> 3 ? (e & 2 ? c.pair3 : c.pair2) : (e & 2 ? c.pair1 : c.pair0);
      const float2 sz = float2(e & 1 ? of.zw : of.xy);
      return float2(sz.x, sz.x * sz.y);
    } else return float2(as_type<bfloat2>((e >> 3) ? c.sz1[e & 3] : c.sz0[e & 3]));
  };
  const auto group_fold = [&](thread const Coefficients &c) __attribute__((always_inline)) {
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) {
      const float2 sz = scale(c, e);
#pragma unroll
      for (int f = 0; f < Fragments; ++f) {
        const float2 sa = c.sa[f][(e & 7) >> 2];
        sums[f][e] = fma(sa.x * sz.x, float(f ? acc1[e] : acc0[e]), fma(sz.y, sa.y, sums[f][e]));
      }
    }
  };

  for (uint g = g_begin; g < g_end; g += stride) {
    const ulong g32 = ulong(2 * g) * T;
    uint2 wv[4];
    uint2 hb[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int off = (q & 1) * 8 + (q >> 1) * 16;
      wv[q] = *((device const uint2 *)(wl0 + (g32 + off) * 16));
      if (BITS == 5) {
        const ushort b = *((device const ushort *)(wl1 + (g32 + off) * 4));
        hb[q] = uint2(prefill_int8_fifths(b & 0xFF), prefill_int8_fifths(b >> 8));
      }
    }
    Coefficients c;
    if constexpr (Early || kUniform) row_scales(g, c);
    if constexpr (Early) weight_scales(g, c);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint bits = (wv[q][t >> 1] >> (4 * (t & 1))) & 0x0f0f0f0fu;
        if (BITS == 5) bits |= prefill_int8_fifth(hb[q][t >> 1], t & 1);
        int8_put(ct_b, (q >> 1) * 8 + (q & 1) * 4, bits);
      }
      if constexpr (kUniform && !Early)
        if (t == 3) weight_scales(g, c);
#pragma unroll
      for (int f = 0; f < Fragments; ++f) step(f, g * GGUF_PREFILL_INT8_GROUP + cx * 16 + t * 4, t == 0);
    }
    if constexpr (!Early && !kUniform) weight_scales(g, c), row_scales(g, c);
    group_fold(c);
  }
}

// The simdgroups that share a tile: the first stores its sums plus the other parts', or times its gate's.
struct Int8Team {
  uint member;
  threadgroup float *sums;  // the others', each [32 rows][32 columns] in the lanes' order

  template <int Fragments> void join(thread float (&own)[Fragments][kInt8Elements], ushort lane) const {
    const auto at = [&](uint other, int f, int e) { return ((other * 32 + f * kInt8Elements) + e) * 32 + lane; };
    if (member)
#pragma unroll
      for (int f = 0; f < Fragments; ++f)
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e) sums[at(member - 1, f, e)] = own[f][e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (member) return;
    for (uint other = 0; other + 1 < kInt8Team; ++other)
#pragma unroll
      for (int f = 0; f < Fragments; ++f)
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e) {
          const float theirs = sums[at(other, f, e)];
          own[f][e] = kInt8Pair ? float(bfloat(own[f][e])) * splash_silu(float(bfloat(theirs))) : own[f][e] + theirs;
        }
  }
};

// A simdgroup's `Fragments` 16-row fragments at (column tile, row tile) `tile`.
template <uint F, GgufEpilogue Ep, int Fragments, class Out>
inline void prefill_int8_fragments(device const char *codes, device const float2 *scales, device const uchar *w0,
                                   device const uchar *w1, device const uchar *meta, device Out *output,
                                   device const bfloat *aux, PrefillInt8Shape p, uint2 tile, Int8Team team,
                                   ushort lane) {
  // Only for 4 bits: wider codes leave too few registers to hold the coefficients over the matmuls.
  constexpr bool Early = quant_affine_format(F) && quant_affine_bits(F) == 4;
  static_assert(GGUF_TILE_COLUMNS == kInt8FragN * GGUF_PREFILL_INT8_SIMDGROUPS, "the simdgroups cover a column tile");
  const uint row_base = tile.y * GGUF_PREFILL_INT8_ROWS, col_base = tile.x * kInt8FragN;
  float cf[Fragments][kInt8Elements];
  int8_group_sums<F, Early>(w0, w1, meta, p.plane_input_size, col_base,
                            Int8DeviceRows{codes, scales, p.input_size, p.storage_rows, p.rows - 1}, row_base,
                            kInt8Pair ? 0 : team.member, p.input_size / GGUF_PREFILL_INT8_GROUP, kInt8Parts, lane, cf);
  if (kInt8Team > 1) {
    team.join(cf, lane);
    if (team.member) return;
  }
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const uint m_base = row_base + coord.y, n_run = col_base + coord.x;
#pragma unroll
  for (int i = 0; i < Fragments; ++i)
#pragma unroll
    for (ushort e = 0; e < kInt8Elements; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
      const uint m = m_base + i * GGUF_FRAGMENT_ROWS + offset.y;
      if (m >= p.rows) continue;
      const ulong o = ulong(m) * p.out_stride + p.out_offset + n_run + offset.x;
      output[o] = gguf_epilogue<Ep, Out>(cf[i][e], aux, o);
    }
}

template <uint F, GgufEpilogue Ep, class Out>
inline void prefill_int8_tile(device const char *codes, device const float2 *scales, device const uchar *w0,
                              device const uchar *w1, device const uchar *meta, device Out *output,
                              device const bfloat *aux, PrefillInt8Shape p, uint2 tile, Int8Team team, ushort lane) {
  static_assert(kInt8RowFrags * GGUF_FRAGMENT_ROWS == GGUF_PREFILL_INT8_ROWS, "a simdgroup holds the tile's rows");
  if (kInt8Halves && tile.y * GGUF_PREFILL_INT8_ROWS + GGUF_FRAGMENT_ROWS >= p.rows)
    prefill_int8_fragments<F, Ep, 1>(codes, scales, w0, w1, meta, output, aux, p, tile, team, lane);
  else
    prefill_int8_fragments<F, Ep, kInt8RowFrags>(codes, scales, w0, w1, meta, output, aux, p, tile, team, lane);
}

// 功能：执行单瓦片 INT8 激活 × 量化权重的 Metal 4 NAX 矩阵乘（支持 MLX affine 4/5/8-bit、Q8_0 与 MXFP4），并融合专家缩放与尾声算子。
// 参数：codes/scales 量化激活与行组缩放；w0/w1/meta 权重平面与元数据；output/aux 输出与残差/门控缓冲；
//      p 瓦片形状；tile 瓦片二维坐标；lane/simd_group 线程索引；scale 专家缩放因子；swiglu_limit SwiGLU 截断上限（0 表示不截断）。
// 返回值：无（结果直接写入 output）。
template <uint F, GgufEpilogue Ep>
inline void prefill_int8_tile(device const char *codes, device const float2 *scales, device const uchar *w0,
                              device const uchar *w1, device const uchar *meta, device bfloat *output,
                              device const bfloat *aux, PrefillInt8Shape p, uint2 tile, ushort lane,
                              ushort simd_group, float scale = 1.0f, float swiglu_limit = 0.0f) {
  using namespace mpp::tensor_ops;
  // The codes' width; an affine format's group of 64 holds one s and z, Q8_0's and MXFP4's 32-groups hold one scale each.
  constexpr bool kAffine = quant_affine_format(F);
  constexpr bool kMxfp4 = F == GGUF_FMT_MXFP4;
  constexpr int BITS = kAffine ? int(quant_affine_bits(F)) : (kMxfp4 ? 4 : 8);
  constexpr int BM = kInt8RowFrags * kInt8FragM, BN = GGUF_TILE_COLUMNS;
  static_assert(BN == kInt8FragN * GGUF_PREFILL_INT8_SIMDGROUPS, "the simdgroups cover the column tile");
  static_assert(BM == GGUF_PREFILL_INT8_ROWS, "a simdgroup holds the tile's rows");
  constexpr uint T = QUANT_TILE_ROWS;
  const int K = int(p.input_size), M = int(p.rows), groups = K / GGUF_PREFILL_INT8_GROUP;
  const uint plane_groups32 = p.plane_input_size / 32, plane_units = p.plane_input_size / GGUF_PREFILL_INT8_GROUP;
  const int row_base = int(tile.y) * BM, col_base = int(tile.x) * BN + simd_group * kInt8FragN;
  const short2 coord = prefill_int8_coord(lane);
  const int cx = coord.x >> 2;

  constexpr auto desc = matmul2d_descriptor(kInt8FragM, kInt8FragN, kInt8FragK, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = matmul2d_descriptor(kInt8FragM, kInt8FragN, kInt8FragK, false, true, false,
                                                matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  matmul2d<desc_set, execution_simdgroup> op_set;
  auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

  float cf[kInt8RowFrags][kInt8Elements];
#pragma unroll
  for (int i = 0; i < kInt8RowFrags; ++i)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) cf[i][e] = 0.0f;

  // The lane's weight column n_lane + 8 (q & 1) + 16 (q >> 1) for right-operand run q, all in one plane tile (a
  // 64-column tile never straddles one), its record record0 of 32-group 0, a 32-group T records further on. MLX
  // affine: plane0 records of 16 bytes, plane1 of 4; the lane reads bytes 8 (x & 1) .. +7 of 32-group 2g + (x >> 1).
  const uint n_lane = uint(col_base + coord.y);
  const ulong record0 = ulong(n_lane / T) * plane_groups32 * T + n_lane % T;
  device const uchar *wl0 = w0 + record0 * 16 + 8 * (cx & 1);
  device const uchar *wl1 = w1 + record0 * 4 + 2 * (cx & 1);
  const int h32 = cx >> 1;
  // Meta (s, z as bf16 in one uint) of the lane's destination columns n_run + 16h + j: 4 consecutive records (an
  // affine format's; Q8_0's d are halves).
  const uint n_run = uint(col_base + coord.x);
  device const uint *ml = (device const uint *)(meta) + ulong(n_run / T) * plane_units * T + n_run % T;
  const int m_base = row_base + coord.y;
  // An affine format's fold of group g: its int32 sums times s and the scales of the lane's four rows, plus z times
  // their scales times their codes' sums, with the s, z of the lane's two runs of four columns. The tile multiplies
  // 8-bit codes q as q - 128, so theirs take z + 128 s: s q + z = s (q - 128) + (z + 128 s).
  const auto affine_fold = [&](int g) __attribute__((always_inline)) {
    const uint4 mv0 = *((device const uint4 *)(ml + ulong(g) * T));
    const uint4 mv1 = *((device const uint4 *)(ml + ulong(g) * T + 16));
    float2 sa[kInt8RowFrags][2];
#pragma unroll
    for (int i = 0; i < kInt8RowFrags; ++i)
#pragma unroll
      for (int r = 0; r < 2; ++r)
        sa[i][r] = scales[ulong(g) * p.storage_rows + min(m_base + i * kInt8FragM + r * 8, M - 1)];
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) {
      const int r = (e & 7) >> 2;
      const uint mt = (e >> 3) ? mv1[e & 3] : mv0[e & 3];
      const float s = float(as_type<bfloat>(ushort(mt & 0xFFFF))), bias = float(as_type<bfloat>(ushort(mt >> 16)));
      const float z = BITS == 8 ? fma(128.0f, s, bias) : bias;
      cf[0][e] = fma(sa[0][r].x * s, float(acc0[e]), fma(z, sa[0][r].y, cf[0][e]));
      cf[1][e] = fma(sa[1][r].x * s, float(acc1[e]), fma(z, sa[1][r].y, cf[1][e]));
    }
  };

  if constexpr (kMxfp4) {
    // MXFP4 平面：每 32 组 16 字节（4 个 uint，chunk cx 对应 8 个 4-bit E2M1 槽位），元数据为每 32 组 1 字节 E8M0 指数。
    // 当相邻两 32 组的 E8M0 指数差 <= 3 且非零（真实 764B 权重命中率 100.00%）时，将较大半组无损左移后合并为每 64 组单次 FP32 折叠，
    // 并采用纯寄存器位运算 mxfp4_int8 解码以消除常量缓存发散查表。
    device const uchar *wm = w0 + record0 * 16 + 4 * cx;
    device const uchar *mm = meta + ulong(n_run / T) * plane_groups32 * T + n_run % T;
    device const uchar *ml = meta + record0;
    for (int g = 0; g < groups; ++g) {
      float sa[kInt8RowFrags][2];
#pragma unroll
      for (int i = 0; i < kInt8RowFrags; ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          sa[i][r] = scales[ulong(g) * p.storage_rows + min(m_base + i * kInt8FragM + r * 8, M - 1)].x;
      const ulong g32_0 = ulong(2 * g) * T;
      const ulong g32_1 = ulong(2 * g + 1) * T;
      uint sh_packed = 0u;
      bool can_fuse = true;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint off = uint((q & 1) * 8 + (q >> 1) * 16);
        const uint a = uint(ml[g32_0 + off]), b = uint(ml[g32_1 + off]);
        const uint mn = min(a, b), mx = max(a, b);
        can_fuse = can_fuse && (mn >= 1u) && (mx <= 254u) && (mx - mn <= 3u);
        sh_packed |= ((a - mn) << (2 * q)) | ((b - mn) << (8 + 2 * q));
      }
      if (simd_all(can_fuse)) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const ulong g32 = h ? g32_1 : g32_0;
          uint wv[4];
#pragma unroll
          for (int q = 0; q < 4; ++q)
            wv[q] = *((device const uint *)(wm + (g32 + (q & 1) * 8 + (q >> 1) * 16) * 16));
#pragma unroll
          for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const uint w = t ? (wv[q] >> 8) : wv[q];
              const uint sh = (sh_packed >> (h * 8 + 2 * q)) & 3u;
              const char2 p0 = kE2M1x2Shifted[sh][w & 0xFFu];
              const char2 p1 = kE2M1x2Shifted[sh][(w >> 16) & 0xFFu];
              const int base = (q >> 1) * 8 + (q & 1) * 4;
              ct_b[base + 0] = p0.x;
              ct_b[base + 1] = p1.x;
              ct_b[base + 2] = p0.y;
              ct_b[base + 3] = p1.y;
            }
#pragma unroll
            for (int hf = 0; hf < kInt8RowFrags; ++hf) {
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                const int m = min(m_base + hf * kInt8FragM + r * 8, M - 1);
                const ulong at = ulong(m) * K + g * GGUF_PREFILL_INT8_GROUP + 32 * h + cx * 8 + t * 4;
                const char4 quad = as_type<char4>(*((device const uint *)(codes + at)));
                ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
              }
              if (h == 0 && t == 0) {
                if (hf == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1);
              } else {
                if (hf == 0) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1);
              }
            }
          }
        }
        const uchar4 m0 = min(*((device const uchar4 *)(mm + g32_0)), *((device const uchar4 *)(mm + g32_1)));
        const uchar4 m1 = min(*((device const uchar4 *)(mm + g32_0 + 16)), *((device const uchar4 *)(mm + g32_1 + 16)));
        const float4 d0 = mxfp4_e8m0_half_scale4(m0);
        const float4 d1 = mxfp4_e8m0_half_scale4(m1);
#pragma unroll
        for (int e = 0; e < kInt8Elements; ++e) {
          const int r = (e & 7) >> 2;
          const float d = (e >> 3) ? d1[e & 3] : d0[e & 3];
          cf[0][e] = fma(sa[0][r] * d, float(acc0[e]), cf[0][e]);
          cf[1][e] = fma(sa[1][r] * d, float(acc1[e]), cf[1][e]);
        }
      } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const ulong g32 = h ? g32_1 : g32_0;
          uint wv[4];
#pragma unroll
          for (int q = 0; q < 4; ++q)
            wv[q] = *((device const uint *)(wm + (g32 + (q & 1) * 8 + (q >> 1) * 16) * 16));
#pragma unroll
          for (int t = 0; t < 2; ++t) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const uint w = t ? (wv[q] >> 8) : wv[q];
              const char2 p0 = kE2M1x2[w & 0xFFu];
              const char2 p1 = kE2M1x2[(w >> 16) & 0xFFu];
              const int base = (q >> 1) * 8 + (q & 1) * 4;
              ct_b[base + 0] = p0.x;
              ct_b[base + 1] = p1.x;
              ct_b[base + 2] = p0.y;
              ct_b[base + 3] = p1.y;
            }
#pragma unroll
            for (int hf = 0; hf < kInt8RowFrags; ++hf) {
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                const int m = min(m_base + hf * kInt8FragM + r * 8, M - 1);
                const ulong at = ulong(m) * K + g * GGUF_PREFILL_INT8_GROUP + 32 * h + cx * 8 + t * 4;
                const char4 quad = as_type<char4>(*((device const uint *)(codes + at)));
                ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
              }
              if (t == 0) {
                if (hf == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1);
              } else {
                if (hf == 0) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1);
              }
            }
          }
          const float4 d0 = mxfp4_e8m0_half_scale4(*((device const uchar4 *)(mm + g32)));
          const float4 d1 = mxfp4_e8m0_half_scale4(*((device const uchar4 *)(mm + g32 + 16)));
#pragma unroll
          for (int e = 0; e < kInt8Elements; ++e) {
            const int r = (e & 7) >> 2;
            const float d = (e >> 3) ? d1[e & 3] : d0[e & 3];
            cf[0][e] = fma(sa[0][r] * d, float(acc0[e]), cf[0][e]);
            cf[1][e] = fma(sa[1][r] * d, float(acc1[e]), cf[1][e]);
          }
        }
      }
    }
  } else if constexpr (BITS == 8) {
    // Q8_0's planes, which af8g64 keeps its codes in: records of 32 codes, chunk c at bytes 8c .. 8c + 7 (slots
    // 8c .. 8c + 7). Steps 2h and 2h + 1 of a 64-input group take its 32-group h alone, lane column x its chunk x,
    // chunk slots {0, 4, 1, 5} in the even step and {2, 6, 3, 7} in the odd one, which the quantizer's order holds at
    // 32h + 8x + 4 (t & 1) (prefill_int8_position). Q8_0's codes are int8, and each 32-group's int32 sums fold into
    // fp32 with its half d; af8g64's are unsigned, run as q - 128 (their top bit flipped), and the group's four steps
    // sum before its affine fold.
    device const uchar *wq = w0 + record0 * 32 + 8 * cx;
    device const half *mq = (device const half *)(meta) + ulong(n_run / T) * plane_groups32 * T + n_run % T;
    constexpr uint flip = kAffine ? 0x80808080u : 0u;
    for (int g = 0; g < groups; ++g) {
      float sa[kInt8RowFrags][2];
      if constexpr (!kAffine) {
#pragma unroll
        for (int i = 0; i < kInt8RowFrags; ++i)
#pragma unroll
          for (int r = 0; r < 2; ++r)
            sa[i][r] = scales[ulong(g) * p.storage_rows + min(m_base + i * kInt8FragM + r * 8, M - 1)].x;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const ulong g32 = ulong(2 * g + h) * T;
        uint2 wv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          wv[q] = *((device const uint2 *)(wq + (g32 + (q & 1) * 8 + (q >> 1) * 16) * 32)) ^ flip;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const char4 lo = as_type<char4>(wv[q].x), hi = as_type<char4>(wv[q].y);
            const int base = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[base + 0] = t ? lo.z : lo.x; ct_b[base + 1] = t ? hi.z : hi.x;
            ct_b[base + 2] = t ? lo.w : lo.y; ct_b[base + 3] = t ? hi.w : hi.y;
          }
#pragma unroll
          for (int hf = 0; hf < kInt8RowFrags; ++hf) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const int m = min(m_base + hf * kInt8FragM + r * 8, M - 1);
              const ulong at = ulong(m) * K + g * GGUF_PREFILL_INT8_GROUP + 32 * h + cx * 8 + t * 4;
              const char4 quad = as_type<char4>(*((device const uint *)(codes + at)));
              ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
            }
            // A fold's first step sets its sums: each Q8_0 32-group's, an affine group's first.
            if (t == 0 && (!kAffine || h == 0)) {
              if (hf == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1);
            } else {
              if (hf == 0) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1);
            }
          }
        }
        if constexpr (!kAffine) {
          // The 32-group's d of the lane's two runs of four columns.
          const half4 d0 = *((device const half4 *)(mq + g32)), d1 = *((device const half4 *)(mq + g32 + 16));
#pragma unroll
          for (int e = 0; e < kInt8Elements; ++e) {
            const int r = (e & 7) >> 2;
            const float d = float((e >> 3) ? d1[e & 3] : d0[e & 3]);
            cf[0][e] = fma(sa[0][r] * d, float(acc0[e]), cf[0][e]);
            cf[1][e] = fma(sa[1][r] * d, float(acc1[e]), cf[1][e]);
          }
        }
      }
      if constexpr (kAffine) affine_fold(g);
    }
  } else {
    for (int g = 0; g < groups; ++g) {
      const ulong g32 = ulong(2 * g + h32) * T;
      uint2 wv[4];
      uint hb[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int off = (q & 1) * 8 + (q >> 1) * 16;
        wv[q] = *((device const uint2 *)(wl0 + (g32 + off) * 16));
        if (BITS == 5) hb[q] = *((device const ushort *)(wl1 + (g32 + off) * 4));
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          uint bits = (wv[q][t >> 1] >> (4 * (t & 1))) & 0x0f0f0f0fu;
          if (BITS == 5) bits |= prefill_int8_fifth((hb[q] >> (8 * (t >> 1) + 2 * (t & 1))) & 0xFFu);
          const char4 quad = as_type<char4>(bits);
          const int base = (q >> 1) * 8 + (q & 1) * 4;
          ct_b[base + 0] = quad.x; ct_b[base + 1] = quad.y; ct_b[base + 2] = quad.z; ct_b[base + 3] = quad.w;
        }
#pragma unroll
        for (int hf = 0; hf < kInt8RowFrags; ++hf) {
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int m = min(m_base + hf * kInt8FragM + r * 8, M - 1);
            const ulong at = ulong(m) * K + g * GGUF_PREFILL_INT8_GROUP + cx * 16 + t * 4;
            const char4 quad = as_type<char4>(*((device const uint *)(codes + at)));
            ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
          }
          if (t == 0) { if (hf == 0) op_set.run(ct_a, ct_b, acc0); else op_set.run(ct_a, ct_b, acc1); }
          else { if (hf == 0) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1); }
        }
      }
      affine_fold(g);
    }
  }
#pragma unroll
  for (int i = 0; i < kInt8RowFrags; ++i)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) {
      const int m = m_base + i * kInt8FragM + ((e & 7) >> 2) * 8;
      if (m >= M) continue;
      const ulong o = ulong(m) * p.out_stride + p.out_offset + n_run + (e & 3) + 16 * (e >> 3);
      output[o] = gguf_epilogue<Ep>(cf[i][e] * scale, aux, o, swiglu_limit);
    }
}
