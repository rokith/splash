// The MoE experts' prefill passes on int8 activations. A chunk's rows are quantized once for all the experts that
// read them; for an int8 down pass the gate/up pass quantizes its own product in the threadgroup.
//
// Two families of kernels share this file: the 1.9.x block and group passes over a chunk's rows, and the
// DeepSeek-V4.1 dense-tile passes, which reach a grouped tile's expert as the staged passes do
// (moe_gguf_segment), in af4g64 or af5g64 (quant_moe_int8_format).
#include "metal/abi/MoE.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/clamped_square.h"
#include "metal/kernels/common/gguf_prefill_int8_tile.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/moe_expert_slab.h"
#include "metal/kernels/common/moe_formats.h"
#include "metal/kernels/common/moe_int8_blocks.h"
#include "metal/kernels/common/moe_int8_groups.h"
#include "metal/kernels/common/moe_int8_walk.h"
#include "metal/kernels/common/softcapped_swiglu.h"

#include <metal_stdlib>
using namespace metal;

#ifndef MOE_INT8_TG_LUT
#define MOE_INT8_TG_LUT 1
#endif
#if MOE_INT8_TG_LUT
#define MOE_LUT_PARAMS , threadgroup const char2 *tg_lut, threadgroup const char2 *tg_lut_sh
#define MOE_LUT_ARGS , tg_lut, tg_lut_sh
#define MOE_LUT(i) tg_lut[(i)]
#define MOE_LUT_SH(s, i) tg_lut_sh[(s) * 256u + (i)]
// 入口处（线程组内统一返回之后、任何按 simdgroup 分歧返回之前）填表并同步；shifted 为真时同时填 4×256 移位表。
#define MOE_LUT_SETUP(shifted)                                                                                         \
  threadgroup char2 tg_lut[256];                                                                                       \
  threadgroup char2 tg_lut_sh[(shifted) ? 1024 : 1];                                                                  \
  {                                                                                                                    \
    const uint tid = uint(simd_group) * 32u + uint(lane);                                                              \
    for (uint i = tid; i < 256u; i += 128u) tg_lut[i] = kE2M1x2[i];                                                    \
    if (shifted)                                                                                                       \
      for (uint i = tid; i < 1024u; i += 128u) tg_lut_sh[i] = kE2M1x2Shifted[i >> 8][i & 255u];                        \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                                   \
  }
#else
#define MOE_LUT_PARAMS
#define MOE_LUT_ARGS
#define MOE_LUT(i) kE2M1x2[(i)]
#define MOE_LUT_SH(s, i) kE2M1x2Shifted[(s)][(i)]
#define MOE_LUT_SETUP(shifted)
#endif
// 下投影 64 元素合并折叠开关（默认开启；M5 Ultra 8192 行 INT8 层 40.6→37.6 ms，=0 回到逐 32 块折叠）。
#ifndef MOE_INT8_DOWN_FOLD
#define MOE_INT8_DOWN_FOLD 1
#endif


// Calls fn(row, column, sum) for the tile's live rows. Up to 16 rows run one fragment and more run two, padded with the
// last live row. `stage`: 256 floats.
template <class F, class Fn>
inline void moe_int8_sums(MoeInt8Rows x, uint rows, MoeGgufSegment s, uint column0, threadgroup float *stage,
                          ushort lane, Fn fn) {
  const auto run = [&](auto fragments) __attribute__((always_inline)) {
    constexpr ushort Fragments = decltype(fragments)::value;
    float sums[Fragments][kInt8Elements];
    if constexpr (quant_affine_format(F::Id))
      int8_group_sums<F::Id, false, Fragments>(s.w0, s.w1, s.meta, x.input_size, column0, x, 0, 0,
                                               x.input_size / GGUF_PREFILL_INT8_GROUP, 1, lane, sums);
    else moe_int8_walk<F, Fragments>(x, s, column0, stage, lane, sums);
#pragma unroll
    for (ushort f = 0; f < Fragments; ++f)
#pragma unroll
      for (ushort e = 0; e < kInt8Elements; ++e) {
        const uint2 offset = MatmulLaneQuads::offset(e, kInt8Runs);
        const uint row = x.y + GGUF_FRAGMENT_ROWS * f + offset.y;
        if (row < rows) fn(row, uint(MatmulLaneQuads::at(lane).x + offset.x), sums[f][e]);
      }
  };
  if (rows <= GGUF_FRAGMENT_ROWS) run(integral_constant<ushort, 1>());
  else run(integral_constant<ushort, 2>());
}
template <bool ByRow, class RowAt>
inline MoeInt8Rows moe_int8_rows(device const char *codes, device const float2 *scales, uint input_size, uint stored,
                                 uint rows, ushort lane, RowAt row_at) {
  MoeInt8Rows x{codes, scales, 0, input_size, stored, MatmulLaneQuads::at(lane).y,
                ByRow ? input_size / GGUF_PREFILL_INT8_GROUP : 1, ByRow ? 1 : stored};
#pragma unroll
  for (ushort i = 0; i < 4; ++i) x.rows[i] = row_at(min(x.y + 8 * i, rows - 1));
  return x;
}

// Threadgroup (x, y): columns 64 x to 64 x + 63 of tile y, the gate in simdgroups 0 and 1 and the up in 2 and 3. Both
// are rounded to bf16 as the bf16 passes round them.
template <uint Shared, class Activation>
kernel void moe_expert_int8_gate_up(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
                                    device const MoeTileDescriptor *tiles [[buffer(2)]],
                                    device const uint *tile_count [[buffer(3)]], device uchar *gsw0 [[buffer(4)]],
                                    device uchar *gsw1 [[buffer(5)]], device uchar *gsmeta [[buffer(6)]],
                                    device uchar *usw0 [[buffer(7)]], device uchar *usw1 [[buffer(8)]],
                                    device uchar *usmeta [[buffer(9)]], device char *output [[buffer(10)]],
                                    device const uint *slots [[buffer(11)]],
                                    device const float *expert_scales [[buffer(12)]],
                                    device const uint *grouped_routes [[buffer(13)]],
                                    constant MoeInt8GateUpParams &params [[buffer(14)]],
                                    constant ulong *chunks [[buffer(15)]], uint2 group [[threadgroup_position_in_grid]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat parked[2][GGUF_PREFILL_INT8_ROWS][GGUF_PREFILL_INT8_GROUP];
  alignas(16) threadgroup float stage[2 * GGUF_PREFILL_INT8_SIMDGROUPS][8 * kInt8FragN];
  constant MoeGgufGateUpParams &p = params.gate_up;
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const ushort up = simd_group / GGUF_PREFILL_INT8_SIMDGROUPS, half_tile = simd_group % GGUF_PREFILL_INT8_SIMDGROUPS;
  const MoeGgufSegment s =
      moe_gate_up_segment<Shared>(up, tile.expert, p, slots, chunks, gsw0, gsw1, gsmeta, usw0, usw1, usmeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.experts, up);
  const MoeInt8Rows x = moe_int8_rows<true>(codes, scales, p.input_size, p.input_rows, tile.rows, lane, [&](uint row) {
    return grouped_routes[tile.first_row + row] / p.routes_per_row;
  });
  moe_formats<4>()(s.format, [&](auto f) {
    if constexpr (quant_moe_int8_format(decltype(f)::Id))
      moe_int8_sums<decltype(f)>(x, tile.rows, s, group.x * GGUF_TILE_COLUMNS + half_tile * kInt8FragN,
                                 stage[simd_group], lane, [&](uint row, uint column, float v) {
                                   parked[up][row][half_tile * kInt8FragN + column] = bfloat(v * scale);
                                 });
  });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const auto value = [&](uint row, uint i) {
    return bfloat(Activation::value(float(parked[1][row][i]), float(parked[0][row][i])));
  };
  const ulong first = ulong(tile.first_row) * p.output_size + group.x * GGUF_PREFILL_INT8_GROUP;
  if (!params.coded) {
    for (uint i = simd_group * 32 + lane; i < tile.rows * GGUF_PREFILL_INT8_GROUP; i += 2 * GGUF_PREFILL_INT8_THREADS)
      reinterpret_cast<device bfloat *>(output)[first + ulong(i / GGUF_PREFILL_INT8_GROUP) * p.output_size +
                                                i % GGUF_PREFILL_INT8_GROUP] =
          value(i / GGUF_PREFILL_INT8_GROUP, i % GGUF_PREFILL_INT8_GROUP);
    return;
  }
  const uint routes = p.input_rows * p.routes_per_row;
  device uint2 *output_scales = reinterpret_cast<device uint2 *>(output + ulong(routes) * p.output_size);
  for (uint pair = simd_group; 2 * pair < tile.rows; pair += 2 * GGUF_PREFILL_INT8_SIMDGROUPS) {
    const uint row = 2 * pair + lane / 16;
    Int8Rows::write([&](uint i) { return value(row, i); }, row < tile.rows,
                    reinterpret_cast<device uint *>(output + first + ulong(row) * p.output_size),
                    output_scales + ulong(group.x) * routes + tile.first_row + row, lane);
  }
}

// Threadgroup (x, y): column tile x of tile y; on a grid of fewer threadgroups, each runs several column tiles in turn.
template <uint Shared>
kernel void moe_expert_int8_down(device const char *codes [[buffer(0)]],
                                 device const MoeTileDescriptor *tiles [[buffer(1)]],
                                 device const uint *tile_count [[buffer(2)]], device uchar *sw0 [[buffer(3)]],
                                 device uchar *sw1 [[buffer(4)]], device uchar *smeta [[buffer(5)]],
                                 device bfloat *output [[buffer(6)]], device const uint *slots [[buffer(7)]],
                                 device const float *expert_scales [[buffer(8)]],
                                 constant MoeInt8ExpertParams &p [[buffer(9)]], constant ulong *chunks [[buffer(10)]],
                                 uint2 group [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.down.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.down.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s = moe_gguf_segment<Shared>(
      tile.expert, p.down.experts, p.down.input_size, p.down.output_size, p.down.routed_format, p.down.shared_format,
      p.down.routed_slot_bytes, slots, chunks, p.down.floor_slots, p.down.chunk_slots, 2, sw0, sw1, smeta);
  const float scale = moe_expert_scale(expert_scales, tile.expert, p.down.experts, 2);
  const MoeInt8Rows x =
      moe_int8_rows<false>(codes, reinterpret_cast<device const float2 *>(codes + ulong(p.routes) * p.down.input_size),
                    p.down.input_size, p.routes, tile.rows, lane, [&](uint row) { return tile.first_row + row; });
  const uint across = p.down.output_size / GGUF_TILE_COLUMNS / grid.x;
  for (uint i = 0; i < across; ++i) {
    const uint column0 = (group.x * across + i) * GGUF_TILE_COLUMNS + simd_group * kInt8FragN;
    moe_formats<2>()(s.format, [&](auto f) {
      if constexpr (quant_moe_int8_down_format(decltype(f)::Id))
        moe_int8_sums<decltype(f)>(x, tile.rows, s, column0, nullptr, lane, [&](uint row, uint column, float v) {
          output[ulong(tile.first_row + row) * p.down.output_size + column0 + column] = bfloat(v * scale);
        });
    });
  }
}

using MoeExpertInt8GateUpKernel = decltype(moe_expert_int8_gate_up<1, MoeSiluGate>);
using MoeExpertInt8DownKernel = decltype(moe_expert_int8_down<1>);
template [[host_name("moe_expert_int8_gate_up")]] kernel MoeExpertInt8GateUpKernel
    moe_expert_int8_gate_up<1, MoeSiluGate>;
template [[host_name("moe_expert_int8_gate_up_s2")]] kernel MoeExpertInt8GateUpKernel
    moe_expert_int8_gate_up<2, MoeSiluGate>;
template [[host_name("moe_expert_int8_gate_up_s0_softcap4_25")]] kernel MoeExpertInt8GateUpKernel
    moe_expert_int8_gate_up<0, SoftcappedSwiglu<4, 25>>;
template [[host_name("moe_expert_int8_down")]] kernel MoeExpertInt8DownKernel moe_expert_int8_down<1>;
template [[host_name("moe_expert_int8_down_s2")]] kernel MoeExpertInt8DownKernel moe_expert_int8_down<2>;
template [[host_name("moe_expert_int8_down_s0")]] kernel MoeExpertInt8DownKernel moe_expert_int8_down<0>;

// ---- Ungated experts: rows and grid weights with one scale a block of inputs (moe_int8_blocks.h) ----

// Threadgroup (b, row): block b of a chunk's row.
kernel void moe_int8_block_rows(device const bfloat *input [[buffer(0)]], device char *codes [[buffer(1)]],
                                device MoeInt8Block *blocks [[buffer(2)]], constant uint &input_size [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  const ulong first = ulong(group.y) * input_size + group.x * MOE_INT8_BLOCK;
  float4 values[kMoeBlockWords];
  uint faults = 0;
#pragma unroll
  for (ushort i = 0; i < kMoeBlockWords; ++i) {
    const bfloat4 x = reinterpret_cast<device const bfloat4 *>(input + first)[lane + 32 * i];
    values[i] = float4(x);
    faults |= int8_activation_not_finite(x);
  }
  faults = simd_or(faults);
  MoeInt8Block block = moe_int8_code_block<MoeSignedRows>(values, codes + first, lane);
  block.scale = as_type<float>(int8_activation_bits(block.scale, !faults));
  if (lane == 0) blocks[ulong(group.y) * (input_size / MOE_INT8_BLOCK) + group.x] = block;
}

// Calls fn(fragments, sums) with the tile's sums of 32 columns, rows past the live ones repeating the last.
template <uint F, class Rows, class RowAt, class Fn>
inline void moe_int8_block_tile(device const char *codes, device const MoeInt8Block *blocks, uint input_size, uint rows,
                                MoeGgufSegment s, uint column0, ushort lane, RowAt row_at, Fn fn) {
  const auto run = [&](auto fragments) __attribute__((always_inline)) {
    constexpr ushort Fragments = decltype(fragments)::value;
    const ushort2 coord = MatmulLaneQuads::at(lane);
    MoeInt8Tile<Fragments> x{reinterpret_cast<device const uint4 *>(codes),
                             reinterpret_cast<device const float2 *>(blocks), {}};
#pragma unroll
    for (ushort i = 0; i < 2 * Fragments; ++i)
      x.places[i / 2][i % 2] = row_at(min(coord.y + 8u * i, rows - 1)) * (input_size / 16) + coord.x / 4;
    float sums[Fragments][kMoeBlockElements];
    moe_int8_block_sums<typename QuantFormatOf<F>::type, Rows, Fragments>(x, input_size, s, column0, lane, sums);
    fn(fragments, sums);
  };
  if (rows <= GGUF_FRAGMENT_ROWS) run(integral_constant<ushort, 1>());
  else run(integral_constant<ushort, 2>());
}

// Threadgroup (x, y): block x of tile y's outputs.
template <uint F, class Activation>
kernel void moe_expert_int8_up(device const char *codes [[buffer(0)]], device const MoeInt8Block *blocks [[buffer(1)]],
                               device const MoeTileDescriptor *tiles [[buffer(2)]],
                               device const uint *tile_count [[buffer(3)]], device char *output [[buffer(4)]],
                               device const uint *slots [[buffer(5)]], device const float *expert_scales [[buffer(6)]],
                               device const uint *grouped_routes [[buffer(7)]],
                               constant MoeInt8UpParams &p [[buffer(8)]], constant ulong *chunks [[buffer(9)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  static_assert(Activation::Unsigned, "the down pass takes unsigned rows");
  threadgroup float4 values[GGUF_PREFILL_INT8_ROWS][MOE_INT8_BLOCK / 4];
  constant MoeGgufExpertParams &up = p.up.up;
  const uint t = moe_first_tile(tile_count, up.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, up.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<0>(tile.expert, up.experts, up.input_size, up.output_size, up.routed_format, up.shared_format,
                          up.routed_slot_bytes, slots, chunks, up.floor_slots, up.chunk_slots, 1, nullptr, nullptr, nullptr);
  const float scale = moe_expert_scale(expert_scales, tile.expert, up.experts, 1);
  const uint column0 = group.x * MOE_INT8_BLOCK + simd_group * kMoeBlockColumns;
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const auto row_at = [&](uint row) { return grouped_routes[tile.first_row + row] / p.up.routes_per_row; };
  const auto store = [&](auto fragments, thread auto &sums) __attribute__((always_inline)) {
    // Elements 8 j + 4 i to 8 j + 4 i + 3 of a fragment are of row y + 8 i and the columns from x + 16 j on.
#pragma unroll
    for (ushort q = 0; q < decltype(fragments)::value * kMoeBlockElements / 4; ++q) {
      const uint2 offset = MatmulLaneQuads::offset(4 * q, kMoeBlockColumns / MatmulLaneQuads::Stride);
      float4 v;
#pragma unroll
      for (ushort k = 0; k < 4; ++k)
        v[k] = Activation::value(sums[q / (kMoeBlockElements / 4)][4 * q % kMoeBlockElements + k] * scale);
      values[coord.y + offset.y][(simd_group * kMoeBlockColumns + coord.x + offset.x) / 4] = v;
    }
  };
  if constexpr (quant_moe_int8_group_format(F))
    // The table takes the simdgroup's own columns, which the tile fills last: the room of both would not fit.
    moe_int8_group_tile<typename QuantFormatOf<F>::type, MoeSignedRows>(
        codes, blocks, up.input_size, tile.rows, s, column0, lane,
        reinterpret_cast<threadgroup float *>(values[0]) + simd_group * kMoeBlockColumns, MOE_INT8_BLOCK, row_at,
        [&](uint row, uint column, float v) {
          reinterpret_cast<threadgroup float *>(values[row])[simd_group * kMoeBlockColumns + column] =
              Activation::value(v * scale);
        });
  else
    moe_int8_block_tile<F, MoeSignedRows>(codes, blocks, up.input_size, tile.rows, s, column0, lane, row_at, store);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint row = simd_group; row < tile.rows; row += MOE_INT8_BLOCK / kMoeBlockColumns)
    moe_store_block([&](ushort q) { return values[row][q]; }, p, output, tile.first_row + row, group.x, lane);
}

// Threadgroup (x, y): column tile x of tile y.
template <uint F>
kernel void moe_expert_int8_block_down(device const char *codes [[buffer(0)]],
                                       device const MoeTileDescriptor *tiles [[buffer(1)]],
                                       device const uint *tile_count [[buffer(2)]],
                                       device bfloat *output [[buffer(3)]], device const uint *slots [[buffer(4)]],
                                       device const float *expert_scales [[buffer(5)]],
                                       constant MoeInt8ExpertParams &p [[buffer(6)]],
                                       constant ulong *chunks [[buffer(7)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       ushort lane [[thread_index_in_simdgroup]],
                                       ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tables[GGUF_TILE_COLUMNS / kMoeBlockColumns][MOE_INT8_MOST_INPUTS / MOE_INT8_BLOCK + 2]
                          [kMoeBlockColumns];
  constant MoeGgufExpertParams &down = p.down;
  const uint t = moe_first_tile(tile_count, down.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, down.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s = moe_gguf_segment<0>(tile.expert, down.experts, down.input_size, down.output_size,
                                               down.routed_format, down.shared_format, down.routed_slot_bytes, slots, chunks, down.floor_slots,
                                               down.chunk_slots, 2, nullptr, nullptr, nullptr);
  const float scale = moe_expert_scale(expert_scales, tile.expert, down.experts, 2);
  const uint column0 = group.x * GGUF_TILE_COLUMNS + simd_group * kMoeBlockColumns;
  const ushort2 coord = MatmulLaneQuads::at(lane);
  device const MoeInt8Block *blocks =
      reinterpret_cast<device const MoeInt8Block *>(codes + ulong(p.routes) * down.input_size);
  device bfloat *out = output + ulong(tile.first_row) * down.output_size + column0 + coord.x;
  const auto row_at = [&](uint row) { return tile.first_row + row; };
  const auto store = [&](auto fragments, thread auto &sums) __attribute__((always_inline)) {
#pragma unroll
    for (ushort e = 0; e < decltype(fragments)::value * kMoeBlockElements; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kMoeBlockColumns / MatmulLaneQuads::Stride);
      const uint row = coord.y + offset.y;
      if (row < tile.rows)
        out[ulong(row) * down.output_size + offset.x] =
            bfloat(sums[e / kMoeBlockElements][e % kMoeBlockElements] * scale);
    }
  };
  if constexpr (quant_moe_int8_group_format(F)) {
    moe_int8_group_tile<typename QuantFormatOf<F>::type, MoeUnsignedRows>(
        codes, blocks, down.input_size, tile.rows, s, column0, lane, tables[simd_group][0], kMoeBlockColumns,
        row_at,
        [&](uint row, uint column, float v) {
          (output + ulong(tile.first_row + row) * down.output_size + column0)[column] = bfloat(v * scale);
        });
  } else {
    moe_int8_block_tile<F, MoeUnsignedRows>(codes, blocks, down.input_size, tile.rows, s, column0, lane, row_at, store);
  }
}
#define MOE_INT8_BLOCK_KERNELS(F, f)                                                                             \
  template [[host_name("moe_expert_int8_" #f "_up_s0_relu2c16")]] kernel                                         \
      decltype(moe_expert_int8_up<F, ClampedSquare>) moe_expert_int8_up<F, ClampedSquare>;                       \
  template [[host_name("moe_expert_int8_" #f "_down_s0")]] kernel decltype(moe_expert_int8_block_down<F>)        \
      moe_expert_int8_block_down<F>;
QUANT_MOE_INT8_BLOCK_FORMATS(MOE_INT8_BLOCK_KERNELS)
QUANT_MOE_INT8_GROUP_FORMATS(MOE_INT8_BLOCK_KERNELS)
#undef MOE_INT8_BLOCK_KERNELS


// 功能：MXFP4 解码查找表的存放位置开关。MOE_INT8_TG_LUT=1（默认）时每个线程组在入口把表拷入线程组内存，
//      避免常量地址空间的分歧索引串行化（M5 Ultra 8192 行 INT8 层 -3.3%）；=0 时直接查常量表。两者数值逐比特一致。
#ifndef MOE_INT8_TG_LUT
#define MOE_INT8_TG_LUT 1
#endif
#if MOE_INT8_TG_LUT
#define MOE_LUT_PARAMS , threadgroup const char2 *tg_lut, threadgroup const char2 *tg_lut_sh
#define MOE_LUT_ARGS , tg_lut, tg_lut_sh
#define MOE_LUT(i) tg_lut[(i)]
#define MOE_LUT_SH(s, i) tg_lut_sh[(s) * 256u + (i)]
// 入口处（线程组内统一返回之后、任何按 simdgroup 分歧返回之前）填表并同步；shifted 为真时同时填 4×256 移位表。
#define MOE_LUT_SETUP(shifted)                                                                                         \
  threadgroup char2 tg_lut[256];                                                                                       \
  threadgroup char2 tg_lut_sh[(shifted) ? 1024 : 1];                                                                  \
  {                                                                                                                    \
    const uint tid = uint(simd_group) * 32u + uint(lane);                                                              \
    for (uint i = tid; i < 256u; i += 128u) tg_lut[i] = kE2M1x2[i];                                                    \
    if (shifted)                                                                                                       \
      for (uint i = tid; i < 1024u; i += 128u) tg_lut_sh[i] = kE2M1x2Shifted[i >> 8][i & 255u];                        \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                                                   \
  }
#else
#define MOE_LUT_PARAMS
#define MOE_LUT_ARGS
#define MOE_LUT(i) kE2M1x2[(i)]
#define MOE_LUT_SH(s, i) kE2M1x2Shifted[(s)][(i)]
#define MOE_LUT_SETUP(shifted)
#endif
// 下投影 64 元素合并折叠开关（默认开启；M5 Ultra 8192 行 INT8 层 40.6→37.6 ms，=0 回到逐 32 块折叠）。
#ifndef MOE_INT8_DOWN_FOLD
#define MOE_INT8_DOWN_FOLD 1
#endif

// Copies each grouped row's codes and scales from its chunk row's, so every expert tile is a dense matrix of its
// live rows. Threadgroup (tile, part) copies the part's 256 codes of the tile's rows, sixteen rows at once, each
// thread sixteen codes of one row, and its four 64-input groups' scales.
kernel void moe_gather_int8(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
                            device const uint *grouped_routes [[buffer(2)]],
                            device const MoeTileDescriptor *tiles [[buffer(3)]],
                            device const uint *tile_count [[buffer(4)]], device char *grouped_codes [[buffer(5)]],
                            device float2 *grouped_scales [[buffer(6)]],
                            constant MoeGatherInt8Params &p [[buffer(7)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint thread_index [[thread_index_in_threadgroup]]) {
  if (group.x >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[group.x];
  const uint lane = thread_index % 16, column = group.y * 256 + lane * 16;
  for (uint row = tile.first_row + thread_index / 16; row < tile.first_row + tile.rows; row += 16) {
    const uint source = grouped_routes[row] / p.routes_per_row;
    *reinterpret_cast<device uint4 *>(grouped_codes + ulong(row) * p.input_size + column) =
        *reinterpret_cast<device const uint4 *>(codes + ulong(source) * p.input_size + column);
    if (lane < 4) {
      const uint g = group.y * 4 + lane;
      grouped_scales[ulong(g) * p.routes + row] = scales[ulong(g) * p.rows + source];
    }
  }
}

// 功能：仅将路由专家瓦片（排除单共享切片尾路由）的 INT8 激活与缩放聚拢到连续缓冲，
//      供 MXFP4(INT8 路由) + MXFP8(BF16 共享) 混合预填充跳过 14.3% 共享专家无效拷贝。
// 参数：同 moe_gather_int8。
// 返回值：无。
kernel void moe_gather_int8_routed(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
                                   device const uint *grouped_routes [[buffer(2)]],
                                   device const MoeTileDescriptor *tiles [[buffer(3)]],
                                   device const uint *tile_count [[buffer(4)]], device char *grouped_codes [[buffer(5)]],
                                   device float2 *grouped_scales [[buffer(6)]],
                                   constant MoeGatherInt8Params &p [[buffer(7)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint thread_index [[thread_index_in_threadgroup]]) {
  if (group.x >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[group.x];
  if (tile.rows == 0u || grouped_routes[tile.first_row] % p.routes_per_row == p.routes_per_row - 1u) return;
  const uint lane = thread_index % 16, column = group.y * 256 + lane * 16;
  for (uint row = tile.first_row + thread_index / 16; row < tile.first_row + tile.rows; row += 16) {
    const uint source = grouped_routes[row] / p.routes_per_row;
    *reinterpret_cast<device uint4 *>(grouped_codes + ulong(row) * p.input_size + column) =
        *reinterpret_cast<device const uint4 *>(codes + ulong(source) * p.input_size + column);
    if (lane < 4) {
      const uint g = group.y * 4 + lane;
      grouped_scales[ulong(g) * p.routes + row] = scales[ulong(g) * p.rows + source];
    }
  }
}

// An expert pass of the grouping's tiles: threadgroup (x, y) computes column tile x of tile moe_first_tile + y with
// its expert's weights, the tile's rows (at most GGUF_PREFILL_INT8_ROWS, the grouping's tile_rows) as the dense tile's
// one row tile, its sums times its expert's scale of the projection (moe_expert_scale). The up pass (EpUpWithGate)
// multiplies by the gate the gate pass wrote to `output`, each element in place: the thread that writes an element
// has read its gate there.
// 功能：执行 MoE 分组专家瓦片的 INT8 激活矩阵乘，支持同构（如 af4g64/af5g64/mxfp4）及异构（MXFP4 路由 + Q8_0 共享专家）混合精度派发。
// 参数：RoutedF 路由专家量化格式；SharedF 共享专家量化格式；Ep 尾声类型；Shared 共享专家切片数；Projection 投影索引（0=gate,1=up,2=down）。
// 返回值：无（输出写入 output 对应分组行）。
template <uint RoutedF, uint SharedF, GgufEpilogue Ep, uint Shared, uint Projection>
kernel void moe_expert_int8(device const char *codes [[buffer(0)]], device const float2 *scales [[buffer(1)]],
                            device const MoeTileDescriptor *tiles [[buffer(2)]],
                            device const uint *tile_count [[buffer(3)]], device uchar *sw0 [[buffer(4)]],
                            device uchar *sw1 [[buffer(5)]], device uchar *smeta [[buffer(6)]],
                            device bfloat *output [[buffer(7)]], device const uint *slots [[buffer(8)]],
                            device const float *expert_scales [[buffer(9)]],
                            constant MoeInt8ExpertParams &p [[buffer(10)]], constant ulong *chunks [[buffer(11)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.down.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.down.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  const MoeGgufSegment s =
      moe_gguf_segment<Shared>(tile.expert, p.down.experts, p.down.input_size, p.down.output_size, p.down.routed_format, p.down.shared_format,
                               p.down.routed_slot_bytes, slots, chunks, p.down.floor_slots, p.down.chunk_slots, Projection, sw0, sw1,
                               smeta);
  const ulong out = ulong(tile.first_row) * p.down.output_size;
  const float expert_scale = moe_expert_scale(expert_scales, tile.expert, p.down.experts, Projection);
  const PrefillInt8Shape shape{p.down.input_size, tile.rows, p.routes, p.down.output_size, 0, p.down.input_size};
  if constexpr (RoutedF == SharedF) {
    prefill_int8_tile<RoutedF, Ep>(codes + ulong(tile.first_row) * p.down.input_size, scales + tile.first_row, s.w0, s.w1,
                                   s.meta, output + out, output + out, shape, uint2(group.x, 0), lane, simd_group,
                                   expert_scale, p.down.swiglu_limit);
  } else if (tile.expert >= p.down.experts) {
    // 同一 threadgroup 共享同一个 tile.expert，整组均匀走共享专家分支（零分歧）。
    prefill_int8_tile<SharedF, Ep>(codes + ulong(tile.first_row) * p.down.input_size, scales + tile.first_row, s.w0, s.w1,
                                   s.meta, output + out, output + out, shape, uint2(group.x, 0), lane, simd_group,
                                   expert_scale, p.down.swiglu_limit);
  } else {
    prefill_int8_tile<RoutedF, Ep>(codes + ulong(tile.first_row) * p.down.input_size, scales + tile.first_row, s.w0, s.w1,
                                   s.meta, output + out, output + out, shape, uint2(group.x, 0), lane, simd_group,
                                   expert_scale, p.down.swiglu_limit);
  }
}

using MoeExpertInt8Kernel = void(device const char *, device const float2 *, device const MoeTileDescriptor *,
                                 device const uint *, device uchar *, device uchar *, device uchar *, device bfloat *,
                                 device const uint *, device const float *, constant MoeInt8ExpertParams &,
                                 constant ulong *, uint2, ushort, ushort);
// moe_expert_int8_<format>_<pass><slices suffix>: the gate (plain), up (times the gate's SiLU) and down passes.
#define MOE_EXPERT_INT8(RF, SF, name, Shared, suffix)                                                                  \
  template [[host_name("moe_expert_int8_" #name "_gate" suffix)]] kernel MoeExpertInt8Kernel                           \
      moe_expert_int8<RF, SF, EpNone, Shared, 0>;                                                                      \
  template [[host_name("moe_expert_int8_" #name "_up" suffix)]] kernel MoeExpertInt8Kernel                             \
      moe_expert_int8<RF, SF, EpUpWithGate, Shared, 1>;                                                                \
  template [[host_name("moe_expert_int8_" #name "_down" suffix)]] kernel MoeExpertInt8Kernel                           \
      moe_expert_int8<RF, SF, EpNone, Shared, 2>;
MOE_EXPERT_INT8(GGUF_FMT_AF4G64, GGUF_FMT_AF4G64, af4g64, 1, "")
MOE_EXPERT_INT8(GGUF_FMT_AF5G64, GGUF_FMT_AF5G64, af5g64, 1, "")
MOE_EXPERT_INT8(GGUF_FMT_MXFP4, GGUF_FMT_MXFP4, mxfp4, 1, "")
MOE_EXPERT_INT8(GGUF_FMT_MXFP4, GGUF_FMT_Q80, mxfp4_q80, 1, "")
MOE_EXPERT_INT8(GGUF_FMT_AF4G64, GGUF_FMT_AF4G64, af4g64, 2, "_s2")
MOE_EXPERT_INT8(GGUF_FMT_AF5G64, GGUF_FMT_AF5G64, af5g64, 2, "_s2")
MOE_EXPERT_INT8(GGUF_FMT_MXFP4, GGUF_FMT_MXFP4, mxfp4, 2, "_s2")
#undef MOE_EXPERT_INT8

// 功能：单指令快速将 4 路 MXFP4 E8M0 指数解码为 2^(e - 127)（半倍因子 0.5 合并至尾声专家缩放，减少内层循环 5 条向量指令）。
// 参数：e 4 个 8 位无符号 E8M0 指数。
// 返回值：4 路 FP32 缩放因子向量（e==0 返回 0.0f，e>=1 精确返回 2^(e - 127)）。
inline float4 mxfp4_e8m0_scale4_fast(uchar4 e) {
  return as_type<float4>(uint4(e) << 23u);
}

// 功能：单瓦片 BM=64 融合 INT8 Gate+Up+ClampedSwiGLU 内核主体（模板化 TwoFrags 消除内层全部条件分支，4 simdgroup = 128 线程）。
//      通过 grouped_routes 直接就地索引输入 INT8 激活与行组缩放，彻底跳过 moe_gather_int8，
//      在单个 matmul2d(16x32x16) 寄存器内同时产出同一 16 输出列的 gate 与 up，零线程组内存与零屏障完成 SwiGLU 融合写回。
// 参数：F 权重格式（GGUF_FMT_MXFP4 或 GGUF_FMT_Q80）；TwoFrags 编译期指示是否运行第二组 16 行片段；
//      codes/scales 输入激活编码与缩放；gs/us 门控与上投影权重段；output 专家中间结果缓冲；
//      grouped_routes 分组行到原路由映射；tile 当前专家瓦片描述；p 融合门控参数；
//      gate_scale/up_scale 专家缩放因子；group/lane/simd_group 线程坐标。
// 返回值：无（结果写入 output[tile.first_row + ms][col]）。
template <uint F, bool TwoFrags, bool Gathered>
inline void moe_int8_gate_up_m64_body(device const char *codes, device const float2 *scales, MoeGgufSegment gs,
                                      MoeGgufSegment us, device bfloat *output, device const uint *grouped_routes,
                                      MoeTileDescriptor tile, constant MoeGgufGateUpParams &p, float gate_scale,
                                      float up_scale, uint2 group, ushort lane, ushort simd_group MOE_LUT_PARAMS) {
  using namespace mpp::tensor_ops;
  constexpr bool kMxfp4 = F == GGUF_FMT_MXFP4;
  constexpr uint T = QUANT_TILE_ROWS;
  const uint sg_m = uint(simd_group) >> 1u;
  const uint sg_n = uint(simd_group) & 1u;
  const uint row_base = sg_m * 32u;
  const uint col_base = group.x * 32u + sg_n * 16u;
  const short2 coord = prefill_int8_coord(lane);
  const int cx = coord.x >> 2;
  const uint K = p.input_size, groups = K / GGUF_PREFILL_INT8_GROUP, groups32 = K / 32u;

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

  float cf[TwoFrags ? 2 : 1][kInt8Elements];
#pragma unroll
  for (int i = 0; i < (TwoFrags ? 2 : 1); ++i)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) cf[i][e] = 0.0f;

  // 在 K 循环前一次性缓存本线程负责的行号（Gathered 路径为瓦片内连续行，非 Gathered 为原 token 行）。
  uint mt_row[TwoFrags ? 2 : 1][2];
#pragma unroll
  for (int i = 0; i < (TwoFrags ? 2 : 1); ++i) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint ms = min(row_base + uint(i * 16 + r * 8 + coord.y), tile.rows - 1u);
      mt_row[i][r] = Gathered ? (tile.first_row + ms) : (grouped_routes[tile.first_row + ms] / p.routes_per_row);
    }
  }

  const uint n_lane = col_base + uint(coord.y);
  const ulong record0 = ulong(n_lane / T) * groups32 * T + n_lane % T;
  const uint n_run = col_base + uint(coord.x);
  const ulong meta0 = ulong(n_run / T) * groups32 * T + n_run % T;

  if constexpr (kMxfp4) {
    device const uchar *gw = gs.w0 + record0 * 16u + 4u * uint(cx);
    device const uchar *uw = us.w0 + record0 * 16u + 4u * uint(cx);
    device const uchar *gmm = gs.meta + meta0;
    device const uchar *umm = us.meta + meta0;
    device const uchar *gml = gs.meta + record0;
    device const uchar *uml = us.meta + record0;
    for (uint g = 0; g < groups; ++g) {
      float sa[TwoFrags ? 2 : 1][2];
#pragma unroll
      for (int i = 0; i < (TwoFrags ? 2 : 1); ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          sa[i][r] = scales[ulong(g) * p.input_rows + mt_row[i][r]].x;
      const ulong g32_0 = ulong(2u * g) * T;
      const ulong g32_1 = ulong(2u * g + 1u) * T;
      const uchar e0[4] = {gml[g32_0 + 0u], gml[g32_0 + 8u], uml[g32_0 + 0u], uml[g32_0 + 8u]};
      const uchar e1[4] = {gml[g32_1 + 0u], gml[g32_1 + 8u], uml[g32_1 + 0u], uml[g32_1 + 8u]};
      uint sh_packed = 0u;
      bool can_fuse = true;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint a = uint(e0[q]), b = uint(e1[q]);
        const uint mn = min(a, b), mx = max(a, b);
        can_fuse = can_fuse && (mn >= 1u) && (mx <= 254u) && (mx - mn <= 3u);
        sh_packed |= ((a - mn) << (2 * q)) | ((b - mn) << (8 + 2 * q));
      }
      if (simd_all(can_fuse)) {
        // 64 组 E8M0 合并折叠快速路径（真实 764B 权重命中率 100.00%）：
        // 1 个 uint 紧缩 8 组移位 + kE2M1x2Shifted 无损左移查表，连续 4 次 NAX 乘加后单次 FP32 折叠。
#pragma unroll
        for (uint h = 0; h < 2; ++h) {
          const ulong g32 = h ? g32_1 : g32_0;
          uint wv[4];
          wv[0] = *((device const uint *)(gw + (g32 + 0u) * 16u));
          wv[1] = *((device const uint *)(gw + (g32 + 8u) * 16u));
          wv[2] = *((device const uint *)(uw + (g32 + 0u) * 16u));
          wv[3] = *((device const uint *)(uw + (g32 + 8u) * 16u));
#pragma unroll
          for (uint t = 0; t < 2; ++t) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const uint w = t ? (wv[q] >> 8) : wv[q];
              const uint sh = (sh_packed >> (h * 8u + uint(2 * q))) & 3u;
              const char2 p0 = MOE_LUT_SH(sh, w & 0xFFu);
              const char2 p1 = MOE_LUT_SH(sh, (w >> 16) & 0xFFu);
              const int base = (q >> 1) * 8 + (q & 1) * 4;
              ct_b[base + 0] = p0.x;
              ct_b[base + 1] = p1.x;
              ct_b[base + 2] = p0.y;
              ct_b[base + 3] = p1.y;
            }
            const ulong k_off = ulong(g) * GGUF_PREFILL_INT8_GROUP + 32u * h + uint(cx) * 8u + t * 4u;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const char4 quad = as_type<char4>(*((device const uint *)(codes + ulong(mt_row[0][r]) * K + k_off)));
              ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
            }
            if (h == 0 && t == 0) op_set.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc0);
            if constexpr (TwoFrags) {
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                const char4 quad = as_type<char4>(*((device const uint *)(codes + ulong(mt_row[1][r]) * K + k_off)));
                ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
              }
              if (h == 0 && t == 0) op_set.run(ct_a, ct_b, acc1); else op.run(ct_a, ct_b, acc1);
            }
          }
        }
        const uchar4 ge = min(*((device const uchar4 *)(gmm + g32_0)), *((device const uchar4 *)(gmm + g32_1)));
        const uchar4 ue = min(*((device const uchar4 *)(umm + g32_0)), *((device const uchar4 *)(umm + g32_1)));
        const float4 d0 = mxfp4_e8m0_scale4_fast(ge);
        const float4 d1 = mxfp4_e8m0_scale4_fast(ue);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          cf[0][j]      = fma(sa[0][0] * d0[j], float(acc0[j]),      cf[0][j]);
          cf[0][4 + j]  = fma(sa[0][1] * d0[j], float(acc0[4 + j]),  cf[0][4 + j]);
          cf[0][8 + j]  = fma(sa[0][0] * d1[j], float(acc0[8 + j]),  cf[0][8 + j]);
          cf[0][12 + j] = fma(sa[0][1] * d1[j], float(acc0[12 + j]), cf[0][12 + j]);
          if constexpr (TwoFrags) {
            cf[1][j]      = fma(sa[1][0] * d0[j], float(acc1[j]),      cf[1][j]);
            cf[1][4 + j]  = fma(sa[1][1] * d0[j], float(acc1[4 + j]),  cf[1][4 + j]);
            cf[1][8 + j]  = fma(sa[1][0] * d1[j], float(acc1[8 + j]),  cf[1][8 + j]);
            cf[1][12 + j] = fma(sa[1][1] * d1[j], float(acc1[12 + j]), cf[1][12 + j]);
          }
        }
      } else {
#pragma unroll
        for (uint h = 0; h < 2; ++h) {
          const ulong g32 = h ? g32_1 : g32_0;
          uint wv[4];
          wv[0] = *((device const uint *)(gw + (g32 + 0u) * 16u));
          wv[1] = *((device const uint *)(gw + (g32 + 8u) * 16u));
          wv[2] = *((device const uint *)(uw + (g32 + 0u) * 16u));
          wv[3] = *((device const uint *)(uw + (g32 + 8u) * 16u));
          const uchar4 ge = *((device const uchar4 *)(gmm + g32));
          const uchar4 ue = *((device const uchar4 *)(umm + g32));
#pragma unroll
          for (uint t = 0; t < 2; ++t) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const uint w = t ? (wv[q] >> 8) : wv[q];
              const char2 p0 = MOE_LUT(w & 0xFFu);
              const char2 p1 = MOE_LUT((w >> 16) & 0xFFu);
              const int base = (q >> 1) * 8 + (q & 1) * 4;
              ct_b[base + 0] = p0.x;
              ct_b[base + 1] = p1.x;
              ct_b[base + 2] = p0.y;
              ct_b[base + 3] = p1.y;
            }
            const ulong k_off = ulong(g) * GGUF_PREFILL_INT8_GROUP + 32u * h + uint(cx) * 8u + t * 4u;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const char4 quad = as_type<char4>(*((device const uint *)(codes + ulong(mt_row[0][r]) * K + k_off)));
              ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
            }
            if (t == 0) op_set.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc0);
            if constexpr (TwoFrags) {
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                const char4 quad = as_type<char4>(*((device const uint *)(codes + ulong(mt_row[1][r]) * K + k_off)));
                ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
              }
              if (t == 0) op_set.run(ct_a, ct_b, acc1); else op.run(ct_a, ct_b, acc1);
            }
          }
          const float4 d0 = mxfp4_e8m0_scale4_fast(ge);
          const float4 d1 = mxfp4_e8m0_scale4_fast(ue);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            cf[0][j]      = fma(sa[0][0] * d0[j], float(acc0[j]),      cf[0][j]);
            cf[0][4 + j]  = fma(sa[0][1] * d0[j], float(acc0[4 + j]),  cf[0][4 + j]);
            cf[0][8 + j]  = fma(sa[0][0] * d1[j], float(acc0[8 + j]),  cf[0][8 + j]);
            cf[0][12 + j] = fma(sa[0][1] * d1[j], float(acc0[12 + j]), cf[0][12 + j]);
            if constexpr (TwoFrags) {
              cf[1][j]      = fma(sa[1][0] * d0[j], float(acc1[j]),      cf[1][j]);
              cf[1][4 + j]  = fma(sa[1][1] * d0[j], float(acc1[4 + j]),  cf[1][4 + j]);
              cf[1][8 + j]  = fma(sa[1][0] * d1[j], float(acc1[8 + j]),  cf[1][8 + j]);
              cf[1][12 + j] = fma(sa[1][1] * d1[j], float(acc1[12 + j]), cf[1][12 + j]);
            }
          }
        }
      }
    }
  } else {
    device const uchar *gw = gs.w0 + record0 * 32u + 8u * uint(cx);
    device const uchar *uw = us.w0 + record0 * 32u + 8u * uint(cx);
    device const half *gmq = (device const half *)(gs.meta) + meta0;
    device const half *umq = (device const half *)(us.meta) + meta0;
    for (uint g = 0; g < groups; ++g) {
      float sa[TwoFrags ? 2 : 1][2];
#pragma unroll
      for (int i = 0; i < (TwoFrags ? 2 : 1); ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          sa[i][r] = scales[ulong(g) * p.input_rows + mt_row[i][r]].x;
#pragma unroll
      for (uint h = 0; h < 2; ++h) {
        const ulong g32 = ulong(2u * g + h) * T;
        uint2 wv[4];
        wv[0] = *((device const uint2 *)(gw + (g32 + 0u) * 32u));
        wv[1] = *((device const uint2 *)(gw + (g32 + 8u) * 32u));
        wv[2] = *((device const uint2 *)(uw + (g32 + 0u) * 32u));
        wv[3] = *((device const uint2 *)(uw + (g32 + 8u) * 32u));
        const float4 d0 = float4(*((device const half4 *)(gmq + g32)));
        const float4 d1 = float4(*((device const half4 *)(umq + g32)));
#pragma unroll
        for (uint t = 0; t < 2; ++t) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const char4 lo = as_type<char4>(wv[q].x), hi = as_type<char4>(wv[q].y);
            const int base = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[base + 0] = t ? lo.z : lo.x; ct_b[base + 1] = t ? hi.z : hi.x;
            ct_b[base + 2] = t ? lo.w : lo.y; ct_b[base + 3] = t ? hi.w : hi.y;
          }
          const ulong k_off = ulong(g) * GGUF_PREFILL_INT8_GROUP + 32u * h + uint(cx) * 8u + t * 4u;
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const char4 quad = as_type<char4>(*((device const uint *)(codes + ulong(mt_row[0][r]) * K + k_off)));
            ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
          }
          if (t == 0) op_set.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc0);
          if constexpr (TwoFrags) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const char4 quad = as_type<char4>(*((device const uint *)(codes + ulong(mt_row[1][r]) * K + k_off)));
              ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
            }
            if (t == 0) op_set.run(ct_a, ct_b, acc1); else op.run(ct_a, ct_b, acc1);
          }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          cf[0][j]      = fma(sa[0][0] * d0[j], float(acc0[j]),      cf[0][j]);
          cf[0][4 + j]  = fma(sa[0][1] * d0[j], float(acc0[4 + j]),  cf[0][4 + j]);
          cf[0][8 + j]  = fma(sa[0][0] * d1[j], float(acc0[8 + j]),  cf[0][8 + j]);
          cf[0][12 + j] = fma(sa[0][1] * d1[j], float(acc0[12 + j]), cf[0][12 + j]);
          if constexpr (TwoFrags) {
            cf[1][j]      = fma(sa[1][0] * d0[j], float(acc1[j]),      cf[1][j]);
            cf[1][4 + j]  = fma(sa[1][1] * d0[j], float(acc1[4 + j]),  cf[1][4 + j]);
            cf[1][8 + j]  = fma(sa[1][0] * d1[j], float(acc1[8 + j]),  cf[1][8 + j]);
            cf[1][12 + j] = fma(sa[1][1] * d1[j], float(acc1[12 + j]), cf[1][12 + j]);
          }
        }
      }
    }
  }

  // MXFP4 编码值为 2*E2M1，半倍因子 0.5 在尾声一次性乘入专家缩放。
  const float gs_final = kMxfp4 ? gate_scale * 0.5f : gate_scale;
  const float us_final = kMxfp4 ? up_scale * 0.5f : up_scale;
  const ulong out_base = ulong(tile.first_row) * p.output_size;
#pragma unroll
  for (int i = 0; i < (TwoFrags ? 2 : 1); ++i) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const uint ms = row_base + uint(i * 16 + (e >> 2) * 8 + coord.y);
      if (ms >= tile.rows) continue;
      const uint col = n_run + uint(e & 3);
      const float gval = float(bfloat(cf[i][e] * gs_final));
      const float uval = float(bfloat(cf[i][e + 8] * us_final));
      output[out_base + ulong(ms) * p.output_size + col] = bfloat(splash_swiglu(uval, gval, p.swiglu_limit));
    }
  }
}

// 功能：按行数均匀派发 TwoFrags（true/false）模板分支，避免内层 K 循环中出现任何运行时条件判断。
// 参数：F 权重格式；其余参数透传至 moe_int8_gate_up_m64_body。
// 返回值：无。
template <uint F, bool Gathered>
inline void moe_int8_gate_up_m64_dispatch(device const char *codes, device const float2 *scales, MoeGgufSegment gs,
                                          MoeGgufSegment us, device bfloat *output, device const uint *grouped_routes,
                                          MoeTileDescriptor tile, constant MoeGgufGateUpParams &p, float gate_scale,
                                          float up_scale, uint2 group, ushort lane, ushort simd_group MOE_LUT_PARAMS) {
  const uint row_base = (uint(simd_group) >> 1u) * 32u;
  if (row_base >= tile.rows) return;
  if (row_base + 16u < tile.rows)
    moe_int8_gate_up_m64_body<F, true, Gathered>(codes, scales, gs, us, output, grouped_routes, tile, p, gate_scale,
                                                 up_scale, group, lane, simd_group MOE_LUT_ARGS);
  else
    moe_int8_gate_up_m64_body<F, false, Gathered>(codes, scales, gs, us, output, grouped_routes, tile, p, gate_scale,
                                                  up_scale, group, lane, simd_group MOE_LUT_ARGS);
}

// 功能：BM=64 融合 INT8 Gate+Up+SwiGLU 入口内核，按专家类型均匀分派路由格式或共享格式（支持就地与预聚拢两种激活布局）。
// 参数：RoutedF 路由专家格式；SharedF 共享专家格式；Shared 共享切片数；Gathered 是否读取已聚拢的连续激活缓冲。
// 返回值：无。
template <uint RoutedF, uint SharedF, uint Shared, bool Gathered>
kernel void moe_expert_int8_gate_up_m64(device const char *codes [[buffer(0)]],
                                        device const float2 *scales [[buffer(1)]],
                                        device const MoeTileDescriptor *tiles [[buffer(2)]],
                                        device const uint *tile_count [[buffer(3)]],
                                        device uchar *gsw0 [[buffer(4)]], device uchar *gsw1 [[buffer(5)]],
                                        device uchar *gsmeta [[buffer(6)]],
                                        device uchar *usw0 [[buffer(7)]], device uchar *usw1 [[buffer(8)]],
                                        device uchar *usmeta [[buffer(9)]],
                                        device bfloat *output [[buffer(10)]],
                                        device const uint *slots [[buffer(11)]],
                                        device const float *expert_scales [[buffer(12)]],
                                        device const uint *grouped_routes [[buffer(13)]],
                                        constant MoeGgufGateUpParams &p [[buffer(14)]],
                                        constant ulong *chunks [[buffer(15)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        ushort lane [[thread_index_in_simdgroup]],
                                        ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  if (p.tiles == MOE_TILES_ROUTED && tile.expert >= p.experts) return;
  const MoeGgufSegment gs =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.gate_routed_format,
                               p.gate_shared_format, p.routed_slot_bytes, slots, chunks, p.floor_slots, p.chunk_slots,
                               0, gsw0, gsw1, gsmeta);
  const MoeGgufSegment us =
      moe_gguf_segment<Shared>(tile.expert, p.experts, p.input_size, p.output_size, p.up_routed_format,
                               p.up_shared_format, p.routed_slot_bytes, slots, chunks, p.floor_slots, p.chunk_slots,
                               1, usw0, usw1, usmeta);
  const float gate_scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 0);
  const float up_scale = moe_expert_scale(expert_scales, tile.expert, p.experts, 1);
  MOE_LUT_SETUP(true)
  if constexpr (RoutedF == SharedF) {
    moe_int8_gate_up_m64_dispatch<RoutedF, Gathered>(codes, scales, gs, us, output, grouped_routes, tile, p, gate_scale,
                                                     up_scale, group, lane, simd_group MOE_LUT_ARGS);
  } else if (tile.expert >= p.experts) {
    moe_int8_gate_up_m64_dispatch<SharedF, Gathered>(codes, scales, gs, us, output, grouped_routes, tile, p, gate_scale,
                                                     up_scale, group, lane, simd_group MOE_LUT_ARGS);
  } else {
    moe_int8_gate_up_m64_dispatch<RoutedF, Gathered>(codes, scales, gs, us, output, grouped_routes, tile, p, gate_scale,
                                                     up_scale, group, lane, simd_group MOE_LUT_ARGS);
  }
}

// 功能：单瓦片 BM=64×BN=64 INT8 专家投影内核主体（模板化 TwoFrags 与尾声 Ep，统一支撑 gate/up+SwiGLU/down，4 simdgroup = 128 线程）。
// 参数：F 权重格式（MXFP4 或 Q8_0）；TwoFrags 是否执行第二组 16 行片段；Ep 尾声类型（EpNone 写结果，EpUpWithGate 原地融合 SwiGLU）；
//      codes/scales 分组激活编码与缩放；s 投影权重段；output 专家输出/中间缓冲；tile 瓦片描述；p 参数结构；expert_scale 专家缩放因子；group/lane/simd_group 线程坐标。
// 返回值：无。
template <uint F, bool TwoFrags, GgufEpilogue Ep = EpNone>
inline void moe_int8_down_m64_body(device const char *codes, device const float2 *scales, MoeGgufSegment s,
                                   device bfloat *output, MoeTileDescriptor tile, constant MoeInt8ExpertParams &p,
                                   float expert_scale, uint2 group, ushort lane, ushort simd_group MOE_LUT_PARAMS) {
  using namespace mpp::tensor_ops;
#if MOE_INT8_TG_LUT
  (void)tg_lut_sh;  // 未开合并折叠时下投影不走移位表。
#endif
  constexpr bool kMxfp4 = F == GGUF_FMT_MXFP4;
  constexpr uint T = QUANT_TILE_ROWS;
  const uint sg_m = uint(simd_group) >> 1u;
  const uint sg_n = uint(simd_group) & 1u;
  const uint row_base = sg_m * 32u;
  const uint col_base = group.x * GGUF_TILE_COLUMNS + sg_n * kInt8FragN;
  const short2 coord = prefill_int8_coord(lane);
  const int cx = coord.x >> 2;
  const uint K = p.down.input_size, groups = K / GGUF_PREFILL_INT8_GROUP, groups32 = K / 32u;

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

  float cf[TwoFrags ? 2 : 1][kInt8Elements];
#pragma unroll
  for (int i = 0; i < (TwoFrags ? 2 : 1); ++i)
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) cf[i][e] = 0.0f;

  device const char *tile_codes = codes + ulong(tile.first_row) * K;
  device const float2 *tile_scales = scales + tile.first_row;
  const uint n_lane = col_base + uint(coord.y);
  const ulong record0 = ulong(n_lane / T) * groups32 * T + n_lane % T;
  const uint n_run = col_base + uint(coord.x);
  const ulong meta0 = ulong(n_run / T) * groups32 * T + n_run % T;
  const uint m_base = row_base + uint(coord.y);

  if constexpr (kMxfp4) {
#if MOE_INT8_DOWN_FOLD
    // 64 元素 E8M0 合并折叠（同 gate_up 快速路径）：两块指数差 <= 3 时用移位表把两块并入一次 int32 累加，
    // 每 64 个 K 只做一次 FP32 折叠；否则逐 32 块折叠。数值与逐块路径有舍入差异（非逐比特），需 KL 验证。
    device const uchar *wm = s.w0 + record0 * 16u + 4u * uint(cx);
    device const uchar *mm = s.meta + meta0;
    device const uchar *ml = s.meta + record0;
    for (uint g = 0; g < groups; ++g) {
      float sa[TwoFrags ? 2 : 1][2];
#pragma unroll
      for (int i = 0; i < (TwoFrags ? 2 : 1); ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          sa[i][r] = tile_scales[ulong(g) * p.routes + min(m_base + uint(i * 16 + r * 8), tile.rows - 1u)].x;
      const ulong g32_0 = ulong(2u * g) * T;
      const ulong g32_1 = ulong(2u * g + 1u) * T;
      const uchar e0[4] = {ml[g32_0 + 0u], ml[g32_0 + 8u], ml[g32_0 + 16u], ml[g32_0 + 24u]};
      const uchar e1[4] = {ml[g32_1 + 0u], ml[g32_1 + 8u], ml[g32_1 + 16u], ml[g32_1 + 24u]};
      uint sh_packed = 0u;
      bool can_fuse = true;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint a = uint(e0[q]), b = uint(e1[q]);
        const uint mn = min(a, b), mx = max(a, b);
        can_fuse = can_fuse && (mn >= 1u) && (mx <= 254u) && (mx - mn <= 3u);
        sh_packed |= ((a - mn) << (2 * q)) | ((b - mn) << (8 + 2 * q));
      }
      if (simd_all(can_fuse)) {
#pragma unroll
        for (uint h = 0; h < 2; ++h) {
          const ulong g32 = h ? g32_1 : g32_0;
          uint wv[4];
#pragma unroll
          for (int q = 0; q < 4; ++q)
            wv[q] = *((device const uint *)(wm + (g32 + uint((q & 1) * 8 + (q >> 1) * 16)) * 16u));
#pragma unroll
          for (uint t = 0; t < 2; ++t) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const uint w = t ? (wv[q] >> 8) : wv[q];
              const uint sh = (sh_packed >> (h * 8u + uint(2 * q))) & 3u;
              const char2 p0 = MOE_LUT_SH(sh, w & 0xFFu);
              const char2 p1 = MOE_LUT_SH(sh, (w >> 16) & 0xFFu);
              const int base = (q >> 1) * 8 + (q & 1) * 4;
              ct_b[base + 0] = p0.x;
              ct_b[base + 1] = p1.x;
              ct_b[base + 2] = p0.y;
              ct_b[base + 3] = p1.y;
            }
            const ulong k_off = ulong(g) * GGUF_PREFILL_INT8_GROUP + 32u * h + uint(cx) * 8u + t * 4u;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const uint m = min(m_base + uint(r * 8), tile.rows - 1u);
              const char4 quad = as_type<char4>(*((device const uint *)(tile_codes + ulong(m) * K + k_off)));
              ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
            }
            if (h == 0 && t == 0) op_set.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc0);
            if constexpr (TwoFrags) {
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                const uint m = min(m_base + uint(16 + r * 8), tile.rows - 1u);
                const char4 quad = as_type<char4>(*((device const uint *)(tile_codes + ulong(m) * K + k_off)));
                ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
              }
              if (h == 0 && t == 0) op_set.run(ct_a, ct_b, acc1); else op.run(ct_a, ct_b, acc1);
            }
          }
        }
        const uchar4 m0 = min(*((device const uchar4 *)(mm + g32_0)), *((device const uchar4 *)(mm + g32_1)));
        const uchar4 m1 = min(*((device const uchar4 *)(mm + g32_0 + 16u)), *((device const uchar4 *)(mm + g32_1 + 16u)));
        const float4 d0 = mxfp4_e8m0_scale4_fast(m0);
        const float4 d1 = mxfp4_e8m0_scale4_fast(m1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          cf[0][j]      = fma(sa[0][0] * d0[j], float(acc0[j]),      cf[0][j]);
          cf[0][4 + j]  = fma(sa[0][1] * d0[j], float(acc0[4 + j]),  cf[0][4 + j]);
          cf[0][8 + j]  = fma(sa[0][0] * d1[j], float(acc0[8 + j]),  cf[0][8 + j]);
          cf[0][12 + j] = fma(sa[0][1] * d1[j], float(acc0[12 + j]), cf[0][12 + j]);
          if constexpr (TwoFrags) {
            cf[1][j]      = fma(sa[1][0] * d0[j], float(acc1[j]),      cf[1][j]);
            cf[1][4 + j]  = fma(sa[1][1] * d0[j], float(acc1[4 + j]),  cf[1][4 + j]);
            cf[1][8 + j]  = fma(sa[1][0] * d1[j], float(acc1[8 + j]),  cf[1][8 + j]);
            cf[1][12 + j] = fma(sa[1][1] * d1[j], float(acc1[12 + j]), cf[1][12 + j]);
          }
        }
      } else {
#pragma unroll
        for (uint h = 0; h < 2; ++h) {
          const ulong g32 = h ? g32_1 : g32_0;
          uint wv[4];
#pragma unroll
          for (int q = 0; q < 4; ++q)
            wv[q] = *((device const uint *)(wm + (g32 + uint((q & 1) * 8 + (q >> 1) * 16)) * 16u));
          const uchar4 me0 = *((device const uchar4 *)(mm + g32));
          const uchar4 me1 = *((device const uchar4 *)(mm + g32 + 16u));
#pragma unroll
          for (uint t = 0; t < 2; ++t) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const uint w = t ? (wv[q] >> 8) : wv[q];
              const char2 p0 = MOE_LUT(w & 0xFFu);
              const char2 p1 = MOE_LUT((w >> 16) & 0xFFu);
              const int base = (q >> 1) * 8 + (q & 1) * 4;
              ct_b[base + 0] = p0.x;
              ct_b[base + 1] = p1.x;
              ct_b[base + 2] = p0.y;
              ct_b[base + 3] = p1.y;
            }
            const ulong k_off = ulong(g) * GGUF_PREFILL_INT8_GROUP + 32u * h + uint(cx) * 8u + t * 4u;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const uint m = min(m_base + uint(r * 8), tile.rows - 1u);
              const char4 quad = as_type<char4>(*((device const uint *)(tile_codes + ulong(m) * K + k_off)));
              ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
            }
            if (t == 0) op_set.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc0);
            if constexpr (TwoFrags) {
#pragma unroll
              for (int r = 0; r < 2; ++r) {
                const uint m = min(m_base + uint(16 + r * 8), tile.rows - 1u);
                const char4 quad = as_type<char4>(*((device const uint *)(tile_codes + ulong(m) * K + k_off)));
                ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
              }
              if (t == 0) op_set.run(ct_a, ct_b, acc1); else op.run(ct_a, ct_b, acc1);
            }
          }
          const float4 d0 = mxfp4_e8m0_scale4_fast(me0);
          const float4 d1 = mxfp4_e8m0_scale4_fast(me1);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            cf[0][j]      = fma(sa[0][0] * d0[j], float(acc0[j]),      cf[0][j]);
            cf[0][4 + j]  = fma(sa[0][1] * d0[j], float(acc0[4 + j]),  cf[0][4 + j]);
            cf[0][8 + j]  = fma(sa[0][0] * d1[j], float(acc0[8 + j]),  cf[0][8 + j]);
            cf[0][12 + j] = fma(sa[0][1] * d1[j], float(acc0[12 + j]), cf[0][12 + j]);
            if constexpr (TwoFrags) {
              cf[1][j]      = fma(sa[1][0] * d0[j], float(acc1[j]),      cf[1][j]);
              cf[1][4 + j]  = fma(sa[1][1] * d0[j], float(acc1[4 + j]),  cf[1][4 + j]);
              cf[1][8 + j]  = fma(sa[1][0] * d1[j], float(acc1[8 + j]),  cf[1][8 + j]);
              cf[1][12 + j] = fma(sa[1][1] * d1[j], float(acc1[12 + j]), cf[1][12 + j]);
            }
          }
        }
      }
    }
#else
    device const uchar *wm = s.w0 + record0 * 16u + 4u * uint(cx);
    // Accumulate each MXFP4 block with its own E8M0 scale. The combined
    // 64-element fold produced unstable down outputs under shader validation.
    device const uchar *mm = s.meta + meta0;
    for (uint g = 0; g < groups; ++g) {
      float sa[TwoFrags ? 2 : 1][2];
#pragma unroll
      for (int i = 0; i < (TwoFrags ? 2 : 1); ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          sa[i][r] = tile_scales[ulong(g) * p.routes + min(m_base + uint(i * 16 + r * 8), tile.rows - 1u)].x;
#pragma unroll
      for (uint h = 0; h < 2; ++h) {
        const ulong g32 = ulong(2u * g + h) * T;
        uint wv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          wv[q] = *((device const uint *)(wm + (g32 + uint((q & 1) * 8 + (q >> 1) * 16)) * 16u));
        const uchar4 me0 = *((device const uchar4 *)(mm + g32));
        const uchar4 me1 = *((device const uchar4 *)(mm + g32 + 16u));
#pragma unroll
        for (uint t = 0; t < 2; ++t) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const uint w = t ? (wv[q] >> 8) : wv[q];
            const char2 p0 = MOE_LUT(w & 0xFFu);
            const char2 p1 = MOE_LUT((w >> 16) & 0xFFu);
            const int base = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[base + 0] = p0.x;
            ct_b[base + 1] = p1.x;
            ct_b[base + 2] = p0.y;
            ct_b[base + 3] = p1.y;
          }
          const ulong k_off = ulong(g) * GGUF_PREFILL_INT8_GROUP + 32u * h + uint(cx) * 8u + t * 4u;
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint m = min(m_base + uint(r * 8), tile.rows - 1u);
            const char4 quad = as_type<char4>(*((device const uint *)(tile_codes + ulong(m) * K + k_off)));
            ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
          }
          if (t == 0) op_set.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc0);
          if constexpr (TwoFrags) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const uint m = min(m_base + uint(16 + r * 8), tile.rows - 1u);
              const char4 quad = as_type<char4>(*((device const uint *)(tile_codes + ulong(m) * K + k_off)));
              ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
            }
            if (t == 0) op_set.run(ct_a, ct_b, acc1); else op.run(ct_a, ct_b, acc1);
          }
        }
        const float4 d0 = mxfp4_e8m0_scale4_fast(me0);
        const float4 d1 = mxfp4_e8m0_scale4_fast(me1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          cf[0][j]      = fma(sa[0][0] * d0[j], float(acc0[j]),      cf[0][j]);
          cf[0][4 + j]  = fma(sa[0][1] * d0[j], float(acc0[4 + j]),  cf[0][4 + j]);
          cf[0][8 + j]  = fma(sa[0][0] * d1[j], float(acc0[8 + j]),  cf[0][8 + j]);
          cf[0][12 + j] = fma(sa[0][1] * d1[j], float(acc0[12 + j]), cf[0][12 + j]);
          if constexpr (TwoFrags) {
            cf[1][j]      = fma(sa[1][0] * d0[j], float(acc1[j]),      cf[1][j]);
            cf[1][4 + j]  = fma(sa[1][1] * d0[j], float(acc1[4 + j]),  cf[1][4 + j]);
            cf[1][8 + j]  = fma(sa[1][0] * d1[j], float(acc1[8 + j]),  cf[1][8 + j]);
            cf[1][12 + j] = fma(sa[1][1] * d1[j], float(acc1[12 + j]), cf[1][12 + j]);
          }
        }
      }
    }
#endif
  } else {
    device const uchar *wq = s.w0 + record0 * 32u + 8u * uint(cx);
    device const half *mq = (device const half *)(s.meta) + meta0;
    for (uint g = 0; g < groups; ++g) {
      float sa[TwoFrags ? 2 : 1][2];
#pragma unroll
      for (int i = 0; i < (TwoFrags ? 2 : 1); ++i)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          sa[i][r] = tile_scales[ulong(g) * p.routes + min(m_base + uint(i * 16 + r * 8), tile.rows - 1u)].x;
#pragma unroll
      for (uint h = 0; h < 2; ++h) {
        const ulong g32 = ulong(2u * g + h) * T;
        uint2 wv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          wv[q] = *((device const uint2 *)(wq + (g32 + uint((q & 1) * 8 + (q >> 1) * 16)) * 32u));
        const float4 d0 = float4(*((device const half4 *)(mq + g32)));
        const float4 d1 = float4(*((device const half4 *)(mq + g32 + 16u)));
#pragma unroll
        for (uint t = 0; t < 2; ++t) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const char4 lo = as_type<char4>(wv[q].x), hi = as_type<char4>(wv[q].y);
            const int base = (q >> 1) * 8 + (q & 1) * 4;
            ct_b[base + 0] = t ? lo.z : lo.x; ct_b[base + 1] = t ? hi.z : hi.x;
            ct_b[base + 2] = t ? lo.w : lo.y; ct_b[base + 3] = t ? hi.w : hi.y;
          }
          const ulong k_off = ulong(g) * GGUF_PREFILL_INT8_GROUP + 32u * h + uint(cx) * 8u + t * 4u;
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint m = min(m_base + uint(r * 8), tile.rows - 1u);
            const char4 quad = as_type<char4>(*((device const uint *)(tile_codes + ulong(m) * K + k_off)));
            ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
          }
          if (t == 0) op_set.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc0);
          if constexpr (TwoFrags) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
              const uint m = min(m_base + uint(16 + r * 8), tile.rows - 1u);
              const char4 quad = as_type<char4>(*((device const uint *)(tile_codes + ulong(m) * K + k_off)));
              ct_a[r * 4 + 0] = quad.x; ct_a[r * 4 + 1] = quad.y; ct_a[r * 4 + 2] = quad.z; ct_a[r * 4 + 3] = quad.w;
            }
            if (t == 0) op_set.run(ct_a, ct_b, acc1); else op.run(ct_a, ct_b, acc1);
          }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          cf[0][j]      = fma(sa[0][0] * d0[j], float(acc0[j]),      cf[0][j]);
          cf[0][4 + j]  = fma(sa[0][1] * d0[j], float(acc0[4 + j]),  cf[0][4 + j]);
          cf[0][8 + j]  = fma(sa[0][0] * d1[j], float(acc0[8 + j]),  cf[0][8 + j]);
          cf[0][12 + j] = fma(sa[0][1] * d1[j], float(acc0[12 + j]), cf[0][12 + j]);
          if constexpr (TwoFrags) {
            cf[1][j]      = fma(sa[1][0] * d0[j], float(acc1[j]),      cf[1][j]);
            cf[1][4 + j]  = fma(sa[1][1] * d0[j], float(acc1[4 + j]),  cf[1][4 + j]);
            cf[1][8 + j]  = fma(sa[1][0] * d1[j], float(acc1[8 + j]),  cf[1][8 + j]);
            cf[1][12 + j] = fma(sa[1][1] * d1[j], float(acc1[12 + j]), cf[1][12 + j]);
          }
        }
      }
    }
  }

  const float final_scale = kMxfp4 ? expert_scale * 0.5f : expert_scale;
  const ulong out_base = ulong(tile.first_row) * p.down.output_size;
#pragma unroll
  for (int i = 0; i < (TwoFrags ? 2 : 1); ++i) {
#pragma unroll
    for (int e = 0; e < kInt8Elements; ++e) {
      const uint ms = row_base + uint(i * 16 + ((e & 7) >> 2) * 8 + coord.y);
      if (ms >= tile.rows) continue;
      const uint col = n_run + uint(e & 3) + 16u * uint(e >> 3);
      const ulong at = out_base + ulong(ms) * p.down.output_size + col;
      const bfloat val = bfloat(cf[i][e] * final_scale);
      if constexpr (Ep == EpUpWithGate) {
        const float gval = float(output[at]);
        output[at] = bfloat(splash_swiglu(float(val), gval, p.down.swiglu_limit));
      } else {
        output[at] = val;
      }
    }
  }
}

// 功能：按行数均匀派发 BM=64×BN=64 INT8 专家投影的 TwoFrags（true/false）模板分支。
// 参数：F 权重格式；Ep 尾声类型；其余参数透传至 moe_int8_down_m64_body。
// 返回值：无。
template <uint F, GgufEpilogue Ep = EpNone>
inline void moe_int8_down_m64_dispatch(device const char *codes, device const float2 *scales, MoeGgufSegment s,
                                       device bfloat *output, MoeTileDescriptor tile, constant MoeInt8ExpertParams &p,
                                       float expert_scale, uint2 group, ushort lane, ushort simd_group MOE_LUT_PARAMS) {
  const uint row_base = (uint(simd_group) >> 1u) * 32u;
  if (row_base >= tile.rows) return;
  if (row_base + 16u < tile.rows)
    moe_int8_down_m64_body<F, true, Ep>(codes, scales, s, output, tile, p, expert_scale, group, lane,
                                        simd_group MOE_LUT_ARGS);
  else
    moe_int8_down_m64_body<F, false, Ep>(codes, scales, s, output, tile, p, expert_scale, group, lane,
                                         simd_group MOE_LUT_ARGS);
}

// 功能：BM=64×BN=64 INT8 专家投影入口内核（支持 gate/up+SwiGLU/down 与同构/异构 MXFP4+Q8_0）。
// 参数：RoutedF 路由专家格式；SharedF 共享专家格式；Shared 共享切片数；Projection 投影索引（0=gate,1=up,2=down）；Ep 尾声类型。
// 返回值：无。
template <uint RoutedF, uint SharedF, uint Shared, uint Projection = 2, GgufEpilogue Ep = EpNone>
kernel void moe_expert_int8_down_m64(device const char *codes [[buffer(0)]],
                                     device const float2 *scales [[buffer(1)]],
                                     device const MoeTileDescriptor *tiles [[buffer(2)]],
                                     device const uint *tile_count [[buffer(3)]],
                                     device uchar *sw0 [[buffer(4)]], device uchar *sw1 [[buffer(5)]],
                                     device uchar *smeta [[buffer(6)]],
                                     device bfloat *output [[buffer(7)]],
                                     device const uint *slots [[buffer(8)]],
                                     device const float *expert_scales [[buffer(9)]],
                                     constant MoeInt8ExpertParams &p [[buffer(10)]],
                                     constant ulong *chunks [[buffer(11)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     ushort lane [[thread_index_in_simdgroup]],
                                     ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint t = moe_first_tile(tile_count, p.down.tiles) + group.y;
  if (t >= moe_end_tile(tile_count, p.down.tiles)) return;
  const MoeTileDescriptor tile = tiles[t];
  if (p.down.tiles == MOE_TILES_ROUTED && tile.expert >= p.down.experts) return;
  const MoeGgufSegment s =
      moe_gguf_segment<Shared>(tile.expert, p.down.experts, p.down.input_size, p.down.output_size, p.down.routed_format, p.down.shared_format,
                               p.down.routed_slot_bytes, slots, chunks, p.down.floor_slots, p.down.chunk_slots, Projection, sw0, sw1,
                               smeta);
  const float expert_scale = moe_expert_scale(expert_scales, tile.expert, p.down.experts, Projection);
  MOE_LUT_SETUP(MOE_INT8_DOWN_FOLD)
  if constexpr (RoutedF == SharedF) {
    moe_int8_down_m64_dispatch<RoutedF, Ep>(codes, scales, s, output, tile, p, expert_scale, group, lane,
                                            simd_group MOE_LUT_ARGS);
  } else if (tile.expert >= p.down.experts) {
    moe_int8_down_m64_dispatch<SharedF, Ep>(codes, scales, s, output, tile, p, expert_scale, group, lane,
                                            simd_group MOE_LUT_ARGS);
  } else {
    moe_int8_down_m64_dispatch<RoutedF, Ep>(codes, scales, s, output, tile, p, expert_scale, group, lane,
                                            simd_group MOE_LUT_ARGS);
  }
}

using MoeExpertInt8GateUpM64Kernel = void(device const char *, device const float2 *, device const MoeTileDescriptor *,
                                          device const uint *, device uchar *, device uchar *, device uchar *,
                                          device uchar *, device uchar *, device uchar *, device bfloat *,
                                          device const uint *, device const float *, device const uint *,
                                          constant MoeGgufGateUpParams &, constant ulong *, uint2, ushort, ushort);
template [[host_name("moe_expert_int8_mxfp4_gate_up_m64")]] kernel MoeExpertInt8GateUpM64Kernel
    moe_expert_int8_gate_up_m64<GGUF_FMT_MXFP4, GGUF_FMT_MXFP4, 1, false>;
template [[host_name("moe_expert_int8_mxfp4_q80_gate_up_m64")]] kernel MoeExpertInt8GateUpM64Kernel
    moe_expert_int8_gate_up_m64<GGUF_FMT_MXFP4, GGUF_FMT_Q80, 1, false>;
template [[host_name("moe_expert_int8_mxfp4_gate_up_m64_gathered")]] kernel MoeExpertInt8GateUpM64Kernel
    moe_expert_int8_gate_up_m64<GGUF_FMT_MXFP4, GGUF_FMT_MXFP4, 1, true>;
template [[host_name("moe_expert_int8_mxfp4_q80_gate_up_m64_gathered")]] kernel MoeExpertInt8GateUpM64Kernel
    moe_expert_int8_gate_up_m64<GGUF_FMT_MXFP4, GGUF_FMT_Q80, 1, true>;
template [[host_name("moe_expert_int8_mxfp4_gate_m64")]] kernel MoeExpertInt8Kernel
    moe_expert_int8_down_m64<GGUF_FMT_MXFP4, GGUF_FMT_MXFP4, 1, 0, EpNone>;
template [[host_name("moe_expert_int8_mxfp4_q80_gate_m64")]] kernel MoeExpertInt8Kernel
    moe_expert_int8_down_m64<GGUF_FMT_MXFP4, GGUF_FMT_Q80, 1, 0, EpNone>;
template [[host_name("moe_expert_int8_mxfp4_up_m64")]] kernel MoeExpertInt8Kernel
    moe_expert_int8_down_m64<GGUF_FMT_MXFP4, GGUF_FMT_MXFP4, 1, 1, EpUpWithGate>;
template [[host_name("moe_expert_int8_mxfp4_q80_up_m64")]] kernel MoeExpertInt8Kernel
    moe_expert_int8_down_m64<GGUF_FMT_MXFP4, GGUF_FMT_Q80, 1, 1, EpUpWithGate>;
template [[host_name("moe_expert_int8_mxfp4_down_m64")]] kernel MoeExpertInt8Kernel
    moe_expert_int8_down_m64<GGUF_FMT_MXFP4, GGUF_FMT_MXFP4, 1, 2, EpNone>;
template [[host_name("moe_expert_int8_mxfp4_q80_down_m64")]] kernel MoeExpertInt8Kernel
    moe_expert_int8_down_m64<GGUF_FMT_MXFP4, GGUF_FMT_Q80, 1, 2, EpNone>;
