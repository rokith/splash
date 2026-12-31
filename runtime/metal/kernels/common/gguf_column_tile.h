#pragma once
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_staged.h"

#include <metal_stdlib>
using namespace metal;

// The column tile: a GEMV of few rows in registers, a lane an output column. Includers set
// `#pragma clang fp reassociate(off)` first.

// Each row's sum over groups [g_begin, g_end) of K, of the first `rows` rows; row r lies at row_at(r). Written as
// multiplies and adds since `reassociate(off)` does not bind Metal's fma(); a row's bits do not depend on the others.
// The sums run in registers: in a function that is not inlined, `sums` is the caller's memory. SumScales multiplies a
// grid's scales, of elements 0..15 and 16..31, into their sums, not into each weight: Apple9 may lose by it.
template <class F, ushort Rows, bool SumScales = false, class RowAt>
inline void column_dot_rows(RowAt row_at, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                            device uchar *meta, uint column, uint g_begin, uint g_end, threadgroup half2 *tl,
                            thread float (&sums)[Rows]) {
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  device uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  float totals[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) totals[r] = 0.0f;
  typename F::Payload w =
      F::load(tw0 + ulong(g_begin) * QUANT_TILE_ROWS * F::P0, tw1 + ulong(g_begin) * QUANT_TILE_ROWS * F::P1);
  typename F::Meta m = F::loadMeta(tmeta + ulong(g_begin / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
  constexpr bool Grid = SumScales && F::Kind == QuantGrid;
  for (uint g = g_begin; g < g_end; ++g) {
    half4 v[8];   // v[i]: elements 4i..4i+3 of the group
    float2 scales;
    if constexpr (Grid) {
      scales = F::coef(m, F::chunk(w, 0)).s;
#pragma unroll
      for (ushort c = 0; c < 4; ++c) {
        const typename F::Chunk q = F::chunk(w, c);
        const uint2 words = F::words(q);
        v[c] = as_type<half4>(F::halves(words.x));
        v[4 + c] = as_type<half4>(F::halves(words.y));
        quant_grid_signs<F>(q, v[c], v[4 + c]);
      }
    } else {
      dequant32_chunks<F>(w, m, ushort(g % F::MetaGroups), tl,
                          [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                            v[c] = lo;
                            v[4 + c] = hi;
                          });
    }
    if (g + 1 < g_end) {
      w = F::load(tw0 + ulong(g + 1) * QUANT_TILE_ROWS * F::P0, tw1 + ulong(g + 1) * QUANT_TILE_ROWS * F::P1);
      if ((g + 1) / F::MetaGroups != g / F::MetaGroups)
        m = F::loadMeta(tmeta + ulong((g + 1) / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= rows) break;
      const auto xr = input_cast<uint4>(row_at(r) + g * 32);
      float sum = 0.0f, first = 0.0f;
#pragma unroll
      for (ushort i = 0; i < 8; ++i) {
        if (Grid && i == 4) {
          first = sum;
          sum = 0.0f;
        }
        const uint4 q = xr[i / 2];
        const float4 xv = float4(as_type<bfloat4>(i % 2 ? q.zw : q.xy)), wv = float4(v[i]);
        sum = sum + wv.x * xv.x;
        sum = sum + wv.y * xv.y;
        sum = sum + wv.z * xv.z;
        sum = sum + wv.w * xv.w;
      }
      // As fma(): of two products in one sum the compiler would fuse either, and a row's bits would hang on r.
      totals[r] = Grid ? fma(sum, scales.y, fma(first, scales.x, totals[r])) : totals[r] + sum;
    }
  }
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) sums[r] = totals[r];
}
template <class F, ushort Rows, class Input>
inline void column_dot(Input x, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                       device uchar *meta, uint column, uint g_begin, uint g_end, threadgroup half2 *tl,
                       thread float (&sums)[Rows]) {
  column_dot_rows<F, Rows>([&](uint r) { return x + ulong(r) * input_size; }, rows, input_size, w0, w1, meta, column,
                           g_begin, g_end, tl, sums);
}

// 功能：QuantFloat16（BF16/F16）专用合并访存列点积，4 线程协作读取单列 64 字节（每 simdgroup 32 线程单次连续读 512 字节），避免 64B 跨步访问与寄存器溢出。
// 参数：x 输入激活矩阵；rows 有效行数；input_size 输入维 K；w0/meta 权重平面；column0 线程组起始列；col_group 组内 8 列块号（0..3）；k_part 奇偶 K 分组（0..1）；g_begin/g_end K 组区间；c_local 局部列号（0..7）；chunk 16B 块号（0..3）；sums 输出部分和。
// 返回值：无（每线程持有其 chunk 在 k_part 上的部分和）。
template <class F, ushort Rows>
inline void column_dot_float16(device const bfloat *x, uint rows, uint input_size, device uchar *w0, device uchar *meta,
                               uint column0, uint col_group, uint k_part, uint g_begin, uint g_end, uint c_local,
                               uint chunk, thread float (&sums)[Rows]) {
  static_assert(F::Kind == QuantFloat16, "column_dot_float16 requires QuantFloat16 format");
  typedef vec<typename F::Value, 2> V2;
  const uint groups = input_size / 32u, units = groups / F::MetaGroups;
  const uint column = column0 + col_group * 8u + c_local;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  device uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0 + ulong(chunk) * 16u;
  device uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) sums[r] = 0.0f;
  const uint g0 = g_begin + k_part;
  if (g0 >= g_end) return;
  uint4 q = *reinterpret_cast<device const uint4 *>(tw0 + ulong(g0) * QUANT_TILE_ROWS * F::P0);
  typename F::Meta m = F::loadMeta(tmeta + ulong(g0 / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
  for (uint g = g0; g < g_end; g += 2u) {
    const float scale = F::coef(m, ushort(g % F::MetaGroups)).s.x;
    const half4 lo = half4(float4(float2(as_type<V2>(q.x)), float2(as_type<V2>(q.y))) * scale);
    const half4 hi = half4(float4(float2(as_type<V2>(q.z)), float2(as_type<V2>(q.w))) * scale);
    const uint gn = g + 2u;
    if (gn < g_end) {
      q = *reinterpret_cast<device const uint4 *>(tw0 + ulong(gn) * QUANT_TILE_ROWS * F::P0);
      if (gn / F::MetaGroups != g / F::MetaGroups)
        m = F::loadMeta(tmeta + ulong(gn / F::MetaGroups) * QUANT_TILE_ROWS * F::MetaBytes);
    }
    const float4 wlo = float4(lo), whi = float4(hi);
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= rows) break;
      device const bfloat *xr = x + ulong(r) * input_size + ulong(g) * 32u + ulong(chunk) * 4u;
      const uint2 xq0 = *reinterpret_cast<device const uint2 *>(xr);
      const uint2 xq1 = *reinterpret_cast<device const uint2 *>(xr + 16u);
      const float4 xlo = float4(as_type<bfloat4>(xq0)), xhi = float4(as_type<bfloat4>(xq1));
      float sum = 0.0f;
      sum = sum + wlo.x * xlo.x;
      sum = sum + wlo.y * xlo.y;
      sum = sum + wlo.z * xlo.z;
      sum = sum + wlo.w * xlo.w;
      sum = sum + whi.x * xhi.x;
      sum = sum + whi.y * xhi.y;
      sum = sum + whi.z * xhi.z;
      sum = sum + whi.w * xhi.w;
      sums[r] += sum;
    }
  }
}

// column_dot in the run-time format `format` (uniform per threadgroup), for each format `formats` switches to, after
// its pair table, which every thread of the threadgroup fills.
template <ushort Rows, class Formats>
inline void column_dot_any(uint format, device const bfloat *x, uint rows, uint input_size, device uchar *w0,
                           device uchar *w1, device uchar *meta, uint column, uint g_begin, uint g_end,
                           threadgroup half2 *tl, uint thread_index, uint threads, thread float (&sums)[Rows],
                           Formats formats) {
  formats(format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(tl, thread_index, threads);
    column_dot<F, Rows>(x, rows, input_size, w0, w1, meta, column, g_begin, g_end, tl, sums);
  });
}
