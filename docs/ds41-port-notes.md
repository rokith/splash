# HNRow/splash feat/ds41-1.7.7 剖析与向 1.9.3 的移植

> 本文分析 `HNRow/splash` 分支 `feat/ds41-1.7.7`（tip `9edee7c8`）相对 upstream splash 的改动，
> 并把其中**真正提升推理效率**的部分移植到 upstream 1.9.3（`incoai/splash` @ `0f6074d4`）的合并树中。
> 部署目标机：Mac Studio M5 Ultra 512G；验证机：M1 Max 36G（本机，编译 + kernel 测试）。

## 0. 一句话结论

这个分支不是「1.7.7 上打几个补丁」，而是**把 DeepSeek-V4.1-Flash（510GB MXFP4，40 层，5120 隐宽，
384 路由专家 top-6，稀疏隐注意力 + mHC + Engram）作为一等家族接进 splash，并围绕它重写了
GPU 侧的预填充/解码几何**。效率提升主要来自三件事：

1. **新硬件路径（Metal 4 张量核 / NAX）**：预填充的 float 投影、隐注意力、索引器从 simdgroup MAC
   换成 matmul2d 大瓦片；这是 M5 上最大的单项收益，也是 1.9.3 **完全没有**的东西。
2. **几何重排**：预填充 tile 从 128 行抬到 1024 行（注意力）/ 8192 行（grouped MoE）/ 2048 行（mHC）；
   解码每路从 64 行查表降到 16 行（32 行反而更慢，有实测）。
3. **派发/屏障削减**：解码小内核融合（mHC post + pre-norm 融合、rotation 融合、Split-K 隐注意力）、
   预填充去掉 host drain、grouped 单派发、Engram 流式与层计算重叠。

其余是正确性修复（`f45c9b37` 53 项 validation、`37ca154d` 等）和家族/服务端接线，不直接产生 tok/s。

## 1. 版本关系

| 事实 | 值 |
|---|---|
| upstream tag 1.7.7 | `987ffe1f` |
| 分支 tip | `9edee7c8` |
| 分支与 1.9.3 的 merge-base | `26e237fd`（"Bound the greedy chains' tokens…", PR #987, 2026-12-05） |
| 1.7.7..分支 tip | **72 个提交**（Thomas Zenkel 24 + HNRow 48） |
| merge-base..1.9.3 | 176 个提交 / 1101 文件 / +189,613 −146,108 |
| 分支相对 merge-base | 75 个新增文件 + 195 个修改文件（runtime/server/install 占 134） |

要点：**分支并不是停在 1.7.7**。作者先合了 main（到 12-05 的 `26e237fd`），再在 12-06/12-08 做了
后面那批内核优化，最后只把 upstream 1.7.7 又合了一次（`f7172192`）。所以「基于 1.7.7」是文档说法，
代码基线更接近 1.7.5 + 部分 main。这也解释了为什么移植到 1.9.3 需要逐文件三方合并。

## 2. 效率改动的数字（作者在 README / 部署文档里记录，M5 Ultra 512G 实测）

API 端到端解码（8 道 Go 题，tok/s）：

| 并发 × 生成长度 | 本分支 | 12-04 GGUF 版 | oMLX |
|---|---|---|---|
| 1 × 256 | **114.8** | 82.4 | 70.6 |
| 1 × 512 | **121.1** | 93.4 | 81.0 |
| 4 × 256 | **237.9** | 158.0 | 120.2 |
| 4 × 512 | **238.3** | 159.0 | 142.9 |
| 8 × 256 | **286.3** | 144.7 | 147.9 |
| 8 × 512 | **306.0** | 146.2 | 153.3 |

引擎内单项（e7301b4a vs 7d44f0c3）：8K 上下文单路 43.0→41.5 ms/周期（−3.4%），每周期接受 token
2.32→2.38，解码 54.0→57.1 tok/s（+5.7%）。预填充 128K：31.4s→30.4s（≈4310 tok/s）；209K 冷预填充
56.15s，内存缓存命中 1.84–2.07s，重启后 SSD 持久缓存恢复 1.92s。并发 8 路新写代码 + OEA 4,12,9：
246.1→278.1 tok/s（+13.0%）。

带宽账（M5 Ultra 顺序读 930–975 GB/s）：单路 8K 每周期读权重 27.4GB / 42.6ms，其中读权重内核 32.4ms
（846 GB/s，MoE 881 GB/s ≈ 峰值的 93%），不读权重的小内核 6.6ms（mHC/注意力/索引/旋转/路由），
另有约 **1379 次串行派发屏障 + 升频损失 ≈ 3.7ms**。→ 解码侧优化就是打这 3.7ms 和那 6.6ms。

## 3. 改动分类（按影响面）

### A. 新家族（DeepSeek-V4.1-Flash + DSpark），~60% 的代码量
`cfc429f7` 一次 122 文件 / +18.7k 行：家族注册、DeepSeek41Target（2041 行）、隐注意力/旋转/索引器/
mHC/Engram 的 ops 与 kernel、DSpark 草稿（Markov 头 + 树选择）、safetensors/GGUF 双载入、vision tower、
服务端模板（DSML/thinking/工具名）。

### B. 预填充几何（M5 专属收益最大）
- `3b0b7d6f` 注意力 tile 128→1024 行 + NAX float 投影；`d76382c7` NAX float tile 128 行。
- `266d9ca2` grouped MoE 预填充 8192 行（`gguf_prefill_grouped_*`，一次派发吃多组）。
- `2150dfec`/`1c9a5c23` MXFP4 / 混合 MXFP4+Q8_0 的 INT8 预填充与 BM=64 INT8 MoE。
- `2c891a82` CED（bounded decoder replay）+ `ea011cdb`/`c3efc8fb` 边界修正。
- `dfe47cda` 去掉 NAX 预填充的 host drain，融合 outputA rotation/join。
- `50efab12` mHC/rotation/Engram 向量化、2048 行 tile、8K INT8 MoE gather。
- `f0acd747` E8M0 64 组折叠、Ultra Q8_0 BF16 预填充路由；`15e31362` E2M1 线程组 LUT。

### C. 解码（小内核 + 带宽）
- `d6e54d70` 单遍 FP16 隐注意力、批量多路解码、索引器 hoist、Ultra R64 分阶段选择。
- `6c41f5e2`/`021d9ff5`/`099a0ec0` NAX 多行/候选块索引器与隐注意力大瓦片。
- `7d44f0c3` Split-K NAX 隐注意力（128K 单路 −3.4%、8K 8 路 −8.4%）+ grouped 投影。
- `c2e0fee7` 解码小内核融合（−0.36ms/周期）+ MXFP4 草稿头（−1ms/周期）+ 在线 Markov 头。
- `4d6e103f` Engram 流式与层计算重叠；`5dcf4f1b` OEA 批感知专家重路由（opt-in）。
- `585304a0` decodeLinear 支持 5–8 路；`81163610` FP4 KV 页（64KiB/页，1/4 体积，逐位无损）。

### D. 正确性/工程（不直接提速，但决定能不能跑）
`f45c9b37`（53 项 Metal validation/竞争修）、`37ca154d`（vision warmup 尺寸）、`630791ab`（原生
safetensors 权重）、`32cd58eb`/`f02a2dbf`（B1/B2 远端预填充 helper）、`6aaec11b`/`fff22a44`（32 行
Copy Draft → 每路 16 行）、`4e0c7574`（DSpark verify prior）、`65e417ce`（常驻专家与 SSD 读重叠）。

## 4. 逐提交清单（72 个）

作者列：TZ = Thomas Zenkel（upstream PR #619 的作者，前 24 个提交），HNRow = 分支作者。`文件/行数`
来自 `git show --numstat`（含 merge 提交，故 merge 行偏大）。

| # | 提交 | 日期 | 作者 | 文件/行数 | 主题（原文） | 主要区域 |
|---|---|---|---|---|---|---|
| 1 | `cfc429f7` | 2026-10-28 | TZ | 122 +18709/-700 | Serve DeepSeek-V4.1-Flash as a family of its own | dev40,model28,metal17,ops14 |
| 2 | `a3832a7e` | 2026-10-28 | TZ | 7 +285/-32 | Speed up DeepSeek-V4.1's prefill and decode attention | dev2,metal2,other1,model1 |
| 3 | `5629bf27` | 2026-10-28 | TZ | 15 +812/-11 | Load DeepSeek-V4.1's DSpark drafter and measure it in the prototype | model8,dev2,metal2,ops2 |
| 4 | `6d75be7d` | 2026-10-28 | TZ | 37 +1402/-132 | Decode DeepSeek-V4.1 with its DSpark drafter in the server | model19,install5,dev4,metal4 |
| 5 | `65e417ce` | 2026-10-28 | TZ | 10 +406/-38 | Run a decode step's resident experts while the SSD reads the others | metal3,other2,model2,ops2 |
| 6 | `4e0c7574` | 2026-10-28 | TZ | 5 +50/-8 | Start DSpark's verify budget from a prior of its own | model3,other1,dev1 |
| 7 | `58aeaf9d` | 2026-10-28 | TZ | 6 +83/-19 | Reuse installed digests across selections, and time DeepSeek's MoE | dev3,install2,other1 |
| 8 | `59d4c829` | 2026-10-28 | TZ | 95 +16963/-4695 | Merge main | other41,dev31,install10,docs8 |
| 9 | `98df6109` | 2026-10-28 | TZ | 6 +69/-7 | Dispatch DSpark's Markov step through an op, and size split tiles there | ops3,model2,other1 |
| 10 | `ed69a115` | 2026-10-29 | TZ | 8 +368/-16 | Serve text quoting DeepSeek's image placeholder, and keep DSML out of tool names | dev3,server3,docs2 |
| 11 | `2098ee1b` | 2026-10-29 | TZ | 28 +1170/-751 | Read DeepSeek-V4.1's GGUFs in llama.cpp's layout | dev12,model8,install4,docs2 |
| 12 | `6fc17656` | 2026-10-29 | TZ | 8 +484/-23 | Serve history calls of names DeepSeek's template refuses, and refuse such tools | server4,dev2,docs2 |
| 13 | `5ca61258` | 2026-10-30 | TZ | 5 +93/-21 | Serve DeepSeek-V4.1 prompts past 65,536 tokens at every length | dev2,ops2,model1 |
| 14 | `1abf78d3` | 2026-10-30 | TZ | 2 +17/-1 | Keep a DeepSeek-V4.1 prefill's waits short at long contexts | docs1,model1 |
| 15 | `144d71c1` | 2026-10-30 | TZ | 34 +1114/-191 | Merge main | dev13,other8,server4,ops3 |
| 16 | `d0b55ad6` | 2026-10-30 | TZ | 1 +11/-7 | Check a biased router's weights by the experts it picked | dev1 |
| 17 | `d2db3b7e` | 2026-10-31 | TZ | 104 +6681/-985 | Merge main | other31,dev31,model21,metal10 |
| 18 | `7831d9cb` | 2026-11-06 | TZ | 543 +87850/-42983 | Merge main | dev244,other107,model80,metal35 |
| 19 | `1a09ed0a` | 2026-11-11 | TZ | 8 +127/-45 | DeepSeek-V4.1: load Q8_0 compressors and indexers as stored | dev4,model4 |
| 20 | `fe32a1d3` | 2026-11-11 | TZ | 6 +7007/-28 | DeepSeek-V4.1: check QSA projection types, test a published Q2_K table | dev3,model2,docs1 |
| 21 | `93b6bc7b` | 2026-11-11 | TZ | 298 +26524/-6746 | Merge main | dev106,other90,model27,metal26 |
| 22 | `3ac34b95` | 2026-11-12 | TZ | 1 +2/-2 | Warm up a prefill without a draft | model1 |
| 23 | `b7951601` | 2026-11-13 | TZ | 9 +84/-44 | DeepSeek-V4.1: load compressors and indexers of a router's types | dev4,model4,docs1 |
| 24 | `67cba1aa` | 2026-11-18 | TZ | 398 +47947/-18927 | Merge main | dev143,metal65,other59,model51 |
| 25 | `c03d564a` | 2026-12-04 | HNRow | 161 +31570/-1404 | Merge upstream PR #619 (DeepSeek-V4.1-Flash + DSpark) onto main 1.7.5 | dev57,model36,metal23,ops14 |
| 26 | `e6e953b1` | 2026-12-04 | HNRow | 20 +1236/-76 | Support single-file ds4 DeepSeek-V4.1 MXFP4 + E4M3/E8M0 Engram and DSpark GGUFs | model10,dev3,install3,metal2 |
| 27 | `2c891a82` | 2026-12-04 | HNRow | 9 +286/-54 | Add CED bounded decoder replay for DeepSeek-V4.1 prefill | model4,metal2,ops2,dev1 |
| 28 | `2150dfec` | 2026-12-04 | HNRow | 9 +939/-816 | Add MXFP4 and mixed MXFP4+Q8_0 Metal 4 INT8 prefill and MoE kernels | dev3,metal3,ops2,model1 |
| 29 | `099a0ec0` | 2026-12-04 | HNRow | 12 +1128/-833 | Add Metal 4 NAX large-tile latent attention and tune M5 MXFP4 INT8 policy | dev4,metal4,ops3,model1 |
| 30 | `1353370c` | 2026-12-04 | HNRow | 2 +29/-5 | Fallback assembly.vocabulary to target config.json for GGUF DSpark drafts | dev1,install1 |
| 31 | `2fd6639e` | 2026-12-04 | HNRow | 1 +17/-9 | Fix ds4 DeepSeek-V4.1 partial CONTROL_TOKEN upgrade for 54 added tokens | install1 |
| 32 | `bab43613` | 2026-12-04 | HNRow | 1 +7/-1 | Skip PagedAttention query probe in activationsDescription for DeepSeek-V4.1 | model1 |
| 33 | `c3efc8fb` | 2026-12-04 | HNRow | 1 +6/-2 | Align CED localStart to GGUF_PREFILL_ROWS (128) for tail projection buffers | model1 |
| 34 | `3b0b7d6f` | 2026-12-04 | HNRow | 1 +22/-24 | Use 1024-row attention tiles and Metal 4 NAX float projections for DeepSeek-V4.1 prefill | model1 |
| 35 | `266d9ca2` | 2026-12-04 | HNRow | 10 +207/-32 | Enable 8192-row grouped M64 MoE prefill for DeepSeek-V4.1 | model5,ops4,dev1 |
| 36 | `1c9a5c23` | 2026-12-04 | HNRow | 12 +738/-41 | Add fused BM=64 MXFP4 INT8 MoE kernels and enable wide INT8 MoE tiles | ops4,dev3,model3,metal2 |
| 37 | `669bb4c3` | 2026-12-04 | HNRow | 1 +9/-0 | Align prefill checkpoint interval with larger --cache-history-spacing | engine1 |
| 38 | `585304a0` | 2026-12-04 | HNRow | 4 +37/-23 | Use decodeLinear for DeepSeek-V4.1 and DSpark decode projections to support 5-8 lanes | model4 |
| 39 | `ea011cdb` | 2026-12-04 | HNRow | 2 +57/-14 | Handle empty CED-skipped prefill layer passes with ImmediateMetalTicket | model2 |
| 40 | `6c41f5e2` | 2026-12-04 | HNRow | 7 +274/-41 | Add Metal 4 NAX multi-row latent indexer and enable NAX latent attention for decode rows | ops3,metal2,dev1,model1 |
| 41 | `4d6e103f` | 2026-12-04 | HNRow | 2 +173/-19 | Overlap DeepSeek-V4.1 decode Engram staging with layer compute | dev1,model1 |
| 42 | `021d9ff5` | 2026-12-04 | HNRow | 6 +377/-9 | Add candidate-block-only Metal 4 NAX indexer for later DeepSeek-V4.1 layers | metal2,ops2,dev1,model1 |
| 43 | `dfe47cda` | 2026-12-04 | HNRow | 13 +318/-29 | Eliminate NAX prefill host drains and fuse zero-copy outputA rotation/join | ops6,metal4,model2,dev1 |
| 44 | `50efab12` | 2026-12-04 | HNRow | 11 +273/-37 | Vectorize mHC/rotation/Engram, tile 2048 rows, gather 8K INT8 MoE, Ultra M32 decode & draft NAX | metal4,ops4,model2,dev1 |
| 45 | `d6e54d70` | 2026-12-04 | HNRow | 9 +773/-59 | Add single-pass FP16 latent attention, batched multi-lane decode, hoisted indexer, and Ultra R6 | model3,ops3,metal2,dev1 |
| 46 | `f0acd747` | 2026-12-04 | HNRow | 5 +376/-109 | Add E8M0 64-group coalesced MXFP4 INT8 MoE folding and Ultra Q8_0 BF16 prefill routing | ops3,metal2 |
| 47 | `d76382c7` | 2026-12-04 | HNRow | 6 +223/-76 | Add 3-arm restore diagnostic, 128-row NAX float tile, and wide N=64 split INT8 MoE gate/up | dev2,metal2,ops2 |
| 48 | `5dcf4f1b` | 2026-12-04 | HNRow | 3 +217/-0 | Add opt-in Pico OEA batch-aware expert re-routing for multi-lane DS4.1 decode | metal2,ops1 |
| 49 | `81163610` | 2026-12-04 | HNRow | 13 +972/-112 | Add bit-exact lossless packed FP4 KV pages (64 KiB/page, 4x reduction) for DS4.1 | ops5,metal3,model3,dev2 |
| 50 | `d59cf558` | 2026-12-04 | HNRow | 1 +3/-1 | Isolate persisted decode step-costs key by SPLASH_DS41_OEA setting | model1 |
| 51 | `32cd58eb` | 2026-12-04 | HNRow | 12 +2173/-12 | Add B1 prefill-helper wire protocol, dynamic layer planner, and DS4.1 split-stage verification | model8,dev3,other1 |
| 52 | `f02a2dbf` | 2026-12-04 | HNRow | 6 +1185/-17 | feat(deepseek41): integrate GX10 CUDA Prefill Helper pipeline into online Runtime (Phase 2 B2) | model5,other1 |
| 53 | `0afe8812` | 2026-12-04 | HNRow | 47 +2645/-172 | feat(deepseek41): native lossless FP8/MXFP4+FP8 Engram loader, Vision tower, and hybrid MXFP4+M | model19,ops9,metal8,dev5 |
| 54 | `b366fd95` | 2026-12-04 | HNRow | 12 +302/-81 | perf(deepseek41): 1-part NA128 MXFP8 float projections, resident Engram scales, vec4 gather/vis | model5,metal4,ops3 |
| 55 | `59868830` | 2026-12-04 | HNRow | 10 +476/-55 | perf(deepseek41): single-pass 256T latent softmax, M64 vision attention, row-streaming mHC post | metal5,ops4,model1 |
| 56 | `630791ab` | 2026-12-05 | HNRow | 5 +68/-21 | fix(deepseek41): serve native safetensors weights (Engram streaming, vision spans, tokenizer) | model3,server2 |
| 57 | `c6e2884e` | 2026-12-05 | HNRow | 3 +66/-0 | feat(eval): raw token scoring endpoint and full-row logits dump for KL/NLL | server2,model1 |
| 58 | `6aaec11b` | 2026-12-06 | HNRow | 43 +325/-239 | perf(deepseek41): support 32-row Copy Draft verification | model18,dev7,other7,ops6 |
| 59 | `de624449` | 2026-12-06 | HNRow | 3 +37/-5 | fix(anthropic): accept compatible thinking budget values | dev2,server1 |
| 60 | `f45c9b37` | 2026-12-07 | HNRow | 32 +278/-359 | fix(metal): resolve 53-item validation failures and threadgroup races | metal19,dev8,model2,ops2 |
| 61 | `fff22a44` | 2026-12-07 | HNRow | 1 +4/-1 | perf(deepseek41): verify 16 rows per lane again | model1 |
| 62 | `75b184f8` | 2026-12-07 | HNRow | 1 +1/-1 | fix(bench): initialize visualSelectionBias in gguf-moe-benchmark | dev1 |
| 63 | `f7172192` | 2026-12-07 | HNRow | 173 +10917/-1534 | Merge upstream 1.7.7 into feat/ds41-1.7.7 | dev72,model28,metal21,ops14 |
| 64 | `37ca154d` | 2026-12-07 | HNRow | 1 +4/-2 | fix(vision): size the warm-up image embeddings by the model's image tokens | ops1 |
| 65 | `f493cf35` | 2026-12-08 | HNRow | 6 +210/-14 | perf(ds41): fuse mHC post with the next sublayer's pre-norm in prefill | model2,ops2,dev1,metal1 |
| 66 | `15e31362` | 2026-12-08 | HNRow | 1 +208/-20 | perf(moe-int8): threadgroup E2M1 LUT and restore the down 64-K E8M0 fold | metal1 |
| 67 | `7d44f0c3` | 2026-12-05 | HNRow | 22 +841/-189 | Optimize DS4.1 Metal kernels and grouped projections | metal11,ops6,model4,dev1 |
| 68 | `bc89e26d` | 2026-12-08 | HNRow | 2 +29/-1 | test(moe-int8): run int8 value checks without shader validation | dev2 |
| 69 | `8d3bf2ab` | 2026-12-08 | HNRow | 3 +297/-26 | bench(ds41): add decode-real MoE benchmark, steady census, and grouped prefill | dev2,metal1 |
| 70 | `c2e0fee7` | 2026-12-08 | HNRow | 37 +2915/-186 | feat(ds41): fuse decode small kernels, quantized DSpark lm_head, online Markov head | model14,metal9,ops8,dev5 |
| 71 | `e7301b4a` | 2026-12-08 | HNRow | 4 +54/-5 | feat(ds41): log online Markov promotions, default it off; decode-profile token log | dev2,model2 |
| 72 | `9edee7c8` | 2026-12-08 | HNRow | 3 +582/-185 | docs(ds41): M5 Ultra deployment guide and README for the current version | docs2,other1 |


## 5. 移植决策（合并到 1.9.3）

原则：**1.9.3 的骨架优先，ds41 的能力并进来**；同名同义取一份，语义不同的改名并存；1.9.3 已删除的
旧接口不复活，而是在调用点换成 1.9.3 的新惯用法。

| 区域 | 决策 |
|---|---|
| Metal kernel | 两侧 kernel 名取并集；同名同体只留一份；`moe_combine_convolution` 保留 HEAD 的 12-buffer 契约（ds41 19-buffer 版当前无调用者）；ds41 独有 kernel 全部保留 |
| MoE 路由 | `MoeRouter` 追加 `SqrtSoftplusNormalized`；ds41 的 selection/select 族改名 `ds41_*` 只生成 4 个 sqrtsoftplus 入口（ops 会真正派发） |
| linear_gguf | 1.9.3 的名字优先：`GGUF_PREFILL_*` → `GGUF_PREFILL_SHARED_*`；ds41 旧名在 abi 里留 `#define` 别名 |
| float 投影 | 1.9.3 的 `FloatPlan`/`floatPlan()` 取代 ds41 的 `ggufFloatTile`/`FloatTileCalibration::neuralAccelerator` |
| DenseAttention | 1.9.3 lanes 路径 + ds41 的 `dense_attention_64_m64`（env `SPLASH_DS41_DENSE_ATTN_M64`，默认关） |
| RelativeAttention | 取 1.9.3 的 parts 几何（ds41 的 decode/split/reduce 三管线已随之消失） |
| 常量 | `SPLASH_TARGET_VERIFY_ROWS` 取 32（ds41 需求，ABI 上限），另留 `SPLASH_QWEN_VERIFY_ROWS=16`；BATCH_WIDTH 64 / STEP_ROWS 512 取 1.9.3 |
| Runtime | 以 1.9.3 的 Runtime 为骨架；ds41 的 DSpark 草稿路径按 12 个点接回（成员/预算/context rebind/图形三分支/commit/选链/内存计划） |
| 家族/安装/服务端 | 1.9.3 结构 + ds41 的条目（DeepSeek-V4.1-Flash、DSpark 草稿、`shared_last`、`--ple-memory` 约束等） |

**明确没接（当前合并树中）**：ds41 的 int8-expert MoE 选择策略、Q8_0 Ultra 预填充回切、float NA128
派发、OEA 重路由、GX10 远端预填充、RelativeAttention 的 decode 管线、`moe_combine_vec4` 等无调用者
kernel。这些要么是 M5 专属策略、要么依赖尚未接回的字段，列入 B 阶段。

**合并时改掉的接口差异**（ds41 的写法 → 1.9.3 的写法，按调用点替换，不复活旧接口）：

| ds41 | 1.9.3 |
|---|---|
| `GGUF_PREFILL_ROWS/SIMDGROUP_ROWS/...` | `GGUF_PREFILL_SHARED_*`（abi 另留 `#define` 别名） |
| `Linear::ggufFloatTile(rows, n, formatId)` | `Linear::floatPlan(rows, segment)` → `FloatPlan{tile, rowsFirst}` |
| `addGgufFloat(..., FloatTile)` | `addGgufFloat(..., FloatPlan)`；多投影收 `span<const FloatProjection>` |
| `calibration().floatTile.neuralAccelerator` | `ops::floatAcceleratorRuns(rows, inputSize)` / `floatPlan(...).tile` |
| `QwenTargetPrefillSequence::captureCount` | `captureLayerCount` |
| `SparseRowStore::stage(4 参)` | 5 参（末尾 `bool`，历史行补 `true`） |
| `SafetensorsTargetPlan{images, layerImages}` | `{uint32_t layerImages; std::function<Images(...)> images}` |
| `DraftSelectorBuffers::treeDraws` | 无此字段；DSpark 自备 `metal::MetalBuffer treeDraws`（kLanes×VERIFY_ROWS×CHILDREN 字节） |
| `SPLASH_TARGET_VERIFY_ROWS` 用于 Qwen tape/块 | Qwen 家族用 `SPLASH_QWEN_VERIFY_ROWS`(16)，DeepSeek 用 TARGET(32) |

## 6. B 阶段：哪些「通用效率改进」值得铺到 1.9.3 现有模型

这里只列**不依赖 DeepSeek 架构**、能落到 1.9.3 现有家族（Qwen / Inkling / 其他 MoE）的项，按预期收益排序：

| # | 改进 | ds41 证据 | 1.9.3 现状 | 移植点 | 预期 |
|---|---|---|---|---|---|
| B1 | **NAX（Metal 4 matmul2d）float 投影** | `3b0b7d6f`/`d76382c7`/`b366fd95`，预填充 128K 主要贡献之一 | 全仓仅 1 处提及 NAX，无 `gguf_float_na*` kernel | **已并入**：`KernelSelection.cpp:432 selectFloatPlan`（`floatTileRows`/`floatAcceleratorRuns` 选 `NeuralAccelerator`）+ `LinearGguf.cpp:1129` 派发 `gguf_float_na_<fmt>_<out>`；`gguf_float.metal` 补齐 `na_f16_*` 变体；所有走 `Linear::floatPlan` 的家族（含 1.9.3 既有投影）都会命中 | 预填充 float 投影大幅提速（M5 上最值得做） |
| B2 | **grouped 单派发预填充** | `266d9ca2`（8192 行） | 无 grouped prefill kernel | **kernel + ops 已并入**（`gguf_prefill_grouped_{mxfp8,q80,bf16}`、`Linear::addGroupedProjection`），但调用点只有 DeepSeek41 与 DSpark 草稿（`DeepSeek41Target.cpp:1307`、`DSparkDraft.cpp:565`）；Qwen 等家族的预填充仍是分段派发，接到 MoE 预填充路径是 B 阶段的后续独立改动 | 预填充派发数 ↓，大 batch 明显 |
| B3 | **INT8 MoE 的 E8M0 64 组折叠 / E2M1 线程组 LUT** | `f0acd747`/`15e31362`，单层 8192 行 40.6→37.5ms | 有 INT8 MoE，无折叠/LUT | **已并入**：`KernelSelection.cpp:567 moeInt8Experts`（单共享切片 MXFP4 / MXFP4+Q8_0 / MXFP4+MXFP8，默认开，`SPLASH_DS41_MOE_INT8=0` 回退）+ `gguf_prefill_int8_tile.h` 的 MXFP4 `kE2M1x2`/E8M0 64 组折叠 + `moe_int8.metal:22 MOE_INT8_TG_LUT`（默认 1）；`gguf-moe` 的 staged 用例（含 accelerator router）覆盖 | MoE 预填充 +5~8% |
| B4 | **解码小内核融合（mHC post+pre-norm、rotation、Split-K 注意力）** | `c2e0fee7`/`f493cf35`/`7d44f0c3`，−0.36ms/周期 | 无（按模型各写各的） | 需要按家族做融合 dispatch，工作量大、收益与派发数成正比 | 解码 +3~6%（8K 单路 −3.4%） |
| B5 | **每路 16 行 verify（而非 32/64）** | `fff22a44`，32 行反而更慢 | 1.9.3 verify rows 16 | **已保留**：Qwen 系家族 `verifyRows=SPLASH_QWEN_VERIFY_ROWS`(16)、tape 16 行；只有 DeepSeek-V4.1 / DSpark 走 `SPLASH_TARGET_VERIFY_ROWS`(32) | 已等价 |
| B6 | **DSpark 式草稿（Markov 头）** | `5629bf27`/`6d75be7d`/`c2e0fee7` | 1.9.3 只有 DFlash 草稿 | 需要模型侧配套（只对 DeepSeek 有现成权重） | 只对 DS4.1 有效 |

B1/B3 已随本分支进入默认路径（模型无关，按形状/格式启用）；B2 的 kernel 与 ops 已就位，只差把 MoE 家族的预填充调用点改接 `addGroupedProjection`；B4 按家族逐个评估。

## 6.1 顺带修掉的两个上游既有缺陷（1.9.3 基线同样失败，非合并引入）

- **8 行短瓦片的 fold 索引**（`runtime/metal/kernels/common/gguf_matrix_tile.h`，`matrix_sums<F, Rows==8>`）：
  1.9.3 原本的 8 行短瓦片（Q4_K / AF4G64 / AF4G128 且 `live <= 8`）在 fold 时用 16 行瓦片的 16 元素索引
  （`MatmulLaneQuads::offset(e, kMatrixRuns)`），lane 只持 8 个元素 → 列 16..31 读到未初始化寄存器。
  实测：`gguf-projection` 的 Q4_K side-by-side 在 family 10/11、8 行时 6 条失败（列 0..15 对、16..31 为垃圾）；
  基线 0f6074d4 同样 6 条失败。修复：Rows==8 时 `e < 8`、偏移按 `u / 4 * Stride + u % 4, y=0` 计算。
  修复后 side-by-side 6 条全过，fused 与 alone 逐位一致。
- **`floatSegments`（gguf-moe）decode B1 family 10 的 6 条失败**：基线 0f6074d4 同样失败
  （64 列 1014、96 列 1017/1022 个量化输出与只跑量化段不同）；合并树在整树 test-engine 跑时同量级（1017/1019/1016），
  单独重跑又通过（"both float tiles ok"）——**只出现在 full 与 quantizedOnly 共用同一 scratch 的两次 decode B1
  （rows=8）之间，量化列不一致、float 列与 padding 列全部正确**，属既有缺陷（测试或解码路径的二义性），本分支未动。

## 7. 验证方法（本机）

- 编译：`make -j8`（M1 Max，Metal 4.0 / macOS 27.x）。
- kernel：`xcrun -sdk macosx metal -std=metal4.0 -O3 -Wall -Wextra -Werror -Iwork_shadow -Iruntime -c <file>.metal` 单文件先行，再整树 `make`。
- 测试：`make test-engine` 的 CPU + Metal 子集；`build/engine-tests/deepseek41-kernels build/production-and-test.metallib`。
- 端到端：M5 Ultra 上 `--activations auto --ple-memory 32G --cache-history-spacing 64K --max-concurrent-requests 8 --persistent-cache`，权重 Infatoshi/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored。

### 7.1 本机（M1 Max / 36 GB，Apple9）实测结果

`make -j8 build/splash` **0 error**（build/splash + splash.metallib + host-step.metallib）。

- **CPU 引擎测试**：全绿（memory-plan 58/58、memory-ledger 95、engine-cache 257、persistent-cache 67、engine-sim 16、model-boundary 16、execution-plans、kernel-selection、gguf-planner、operator-workspace、family-values 等）。
- **Metal 引擎测试**：`dense-attention`、`draft-head`、`gdn-metal`、`gguf-dequant`、`gguf-preparation`（2728 ok / 0 fail）、`gguf-moe`、`gguf-moe-e512`、`gguf-moe-sigmoid`、`gguf-moe-unaligned`、`gguf-moe-ungated`、`gguf-moe-deepseek`（SqrtSoftplus + routeScale + swigluLimit；全量 434 行日志、0 FAIL、R=0，含 `chunkedSlots` 4 组分区置换 bitwise 一致）、`draft-selector`/`draft-selector-15`、`relative-attention`、`linear-plan`、`qwen4-kernels`、`model-execution-plans`、`gguf-projection`（含修复后的 side-by-side 全部用例）等通过。
- **既有/环境失败（1.9.3 基线 0f6074d4 同样失败或本机不满足）**：
  - `gguf-moe` 的 `floatSegments` decode B1 family 10 6 条（见 §6.1，基线同报）；
  - `lora-peft`：`apple_gpu_family_9_required`（`DeviceCapabilities.hpp:22 kMinimumAppleGpuFamily = 9`，M1 Max 报 family < 9；`lora-peft` 的运行时启动走 ServingRuntime 的 capability 校验，基线 work/wt-193 同样失败）；
  - ANE 用例：沙箱禁写 `/var/folders/.../splash-ane`；
  - `MTL_SHADER_VALIDATION=1`（native.mk 的 `METAL_TEST_ENV` 默认）会把 M1 Max 上 pipeline 的 `maxTotalThreadsPerThreadgroup` 压低（`short_convolution` 768→384、`draft_ahead` 1024→832、`draft_verify_rows` 1024→640），导致 `threadsPerThreadgroup exceeds pipeline capability` 的假失败；全量跑请 `make METAL_TEST_ENV=MTL_SHADER_VALIDATION=0 test-engine`。
  - 基线已知既有：`paged-attention-plan`、`pixtral-vision`（旧 golden）。
- **补跑的其余 Metal 二进制**（`MTL_SHADER_VALIDATION=0` 逐个跑）：`kv-block-cache`、`kv-history-stream`、`stream-mix`、`paged-attention-plan 16x2-sparse-int8`、`attention-variants`、`attention-variants-kv2`、`token-attention`、`rope-tables`、`normalization`、`kv-page-tier`、`model-loading`、`qwen-state-storage`、`q8-paged-kv-metal`、`q8-page-storage`、`q8-chunked-prefill`、`delta-product`、`state-codec-metal`、`dflash-batch-control`、`draft-attention`、`target-sampling`、`target-sampling-16`、`vision-metal`、`inkling-vision-metal`、`muse-glimmer-vision-metal`、`muse-glimmer-image-rows`、`deepseek41-kernels`、`handoff`、`inkling2-target`、`muse-glimmer-target`、`nemochonk-target`、`dense-linear` 均 R=0 通过。
  - 另三处**测试侧**口径修复：`dev/tests/engine/attention_variants_metal_test.mm` 的 `checkRaggedTreeVerify` 原按 ds41 的 BATCH_WIDTH=8 取 `kLanes = SPLASH_MAXIMUM_BATCH_WIDTH`(64)×32 行 = 2048 行/步，超 1.9.3 的 `SPLASH_MAXIMUM_STEP_ROWS`(512)，改为 `kLanes = SPLASH_MAXIMUM_STEP_ROWS / SPLASH_TARGET_VERIFY_ROWS`(=16)；`dev/tests/engine/gguf_moe_test.mm` 的检查器补回 ds41 的 SqrtSoftplus 权重 / `keyBound` 误差界，以及 `clampUp`/`clampGate`（`MoeShape::swigluLimit`）两个 SwiGLU 钳位（否则 `gguf-moe-deepseek` 在 staged decode 首行就误报），且 `chunkedSlots` 把 SqrtSoftplus 的 selection bias（等级键 = sqrtsoftplus(dot)+bias）随 router 行一起置换（原测试只置换 `kShape.selectionBias` 为真的 Sigmoid bias 向量，deepseek 形状该值为空，导致分区后选中专家不同而 72 条失败）；`dev/tests/engine/q8_flash_attention_metal_test.mm` 的 `raggedTrees` kBound 由 `SPLASH_TARGET_VERIFY_ROWS`(32) 改为 `SPLASH_DRAFT_LONG_QUERY_ROWS`(16)（32 行×4 lanes×2 parts 超过 `SPLASH_ATTENTION_LISTED_SPLITS`(512) 而由 `ops/AttentionPlanning.hpp:208 listSplits` 抛错；树行最多 16）。
  - 判为环境的 R=1：`runtime-resources`、`pressure-serving`、`metal-backend` 的 `apple_gpu_family_9_required` / `Apple GPU family capability is missing`（M1 Max 低于 `kMinimumAppleGpuFamily=9`）；`pixtral-vision-metal` 与基线同报 `rope token 138 value 1857`（旧 golden）。
  - 判为基线的 R=1：`convolution-mix-kernels` 的数值阈值（mix/convolution/message_gate 文件与 HEAD 0f6074d4 逐字节相同）；`qwen4-kernels bitwise` 的 4 条 `bf16 streams ... are the fp32 ones rounded`（基线 work/wt-193 同参数同 4 条 FAIL）。
- **Python 套件**（`.venv/bin/python -m unittest discover -s dev/tests/{server,install} -t .`）：失败 ID 集合与 1.9.3 基线逐条相同（server 1418 tests：32F/32E/1S；install 524 tests：7F/92E/31S）；新增的 DeepSeek-V4.1 安装/模板/格式用例通过。
- **golden 再生**：`dev/tests/engine/kernel_selection_golden.txt`（10070 groups / 19 设备，M1 Max apple9 生成；`attendsPages` 把 DeepSeek 排除在通用 page-attention KV 枚举外）；`family_values_golden.txt` 追加 DeepSeek-V4.1-Flash 块。
- **交接 M5 Ultra**：apple10 上 `calibration.floatTile` 的 halves/cores 不同，`kernel_selection_golden` 可能需要 `--write` 重生成（设备参数来自实测 calibrate）；`deepseek41-kernels build/engine-tests/production-and-test.metallib` 在本机已编好但只跑通与 M1 兼容的用例。
