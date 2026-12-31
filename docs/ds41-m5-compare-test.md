# M5 Ultra 512G：Splash 1.9.3-ds4.1 vs 1.7.7-ds4.1 推理性能对比测试

目标：在同一台 Mac Studio M5 Ultra（36 CPU / 80 GPU / 512G 统一内存）、同一份 DeepSeek-V4.1-Flash 权重与同一 DSpark 草稿上，比较

- **A（新）**：Splash 1.9.3 + DS4.1 移植，`rokith/splash` 的 `feat/ds41-1.9.3`，测试点 `da48a700`（1.9.3 基线 `0f6074d4`）
- **B（旧）**：HNRow/splash `feat/ds41-1.7.7`，生产点 `e7301b4a`（1.7.7 基线 `987ffe1f`）

覆盖：**512K 上下文**（512 × 1024 = 524,288 输入 token）、**并发 8 与 16**、**chat / think-high / think-max** 三种思考档。对比以 B 为基准，A 为候选；1.9.3 自身带有上游重构/修复，所以结论是"1.9.3 移植版相对 1.7.7 生产版"的整包差异，不是单一提纯的 OEA 或内核差异。

> 口径说明："512 KB 上下文"按 **512K token** 设计，脚本按服务端 `count_tokens` 精确校准到 524,288 token（含 chat 模板）。如果你指 512 KiB 字节文本，先用同一 tokenizer 统计文本 token 数，再把 `--context-tokens` 改成该数；其余流程不变。校准以响应里的 `usage.prompt_tokens` 为准，要求落在 524,288 × (1 ± 0.5%)。

## 0. 先看一个关键缺口：OEA 不对等

1.7.7 的 `e7301b4a` 在 `runtime/ops/MoE.cpp:577-584` 接入了 OEA 路由：`oea.enabled() && rows >= oea.minRows` 时派发 `moe_route_oea_sqrtsoftplus_s1` / `_e512_`。生产环境设 `SPLASH_DS41_OEA=4,12,9`，8 路吞吐约 +13%。

当前 1.9.3 合并树 **只在 abi 和 step-cost key 保留了 OEA 名字，MoE.cpp 没有派发点**：`grep -rn "oea" work/fork/runtime` 只命中 `runtime/metal/abi/MoE.h:41`、`runtime/model/ModelFactory.cpp:259`（`stepCostsKey`）；kernel `moe_route_oea_*` 在 `shared/moe.metal` 存在但无调用者。因此：

- **主对比（生产口径）**：两个服务都带 `SPLASH_DS41_OEA=4,12,9`。1.9.3 会忽略它；差异里包含"1.7.7 有 OEA、1.9.3 没有"的因素。
- **拆分对照（归因）**：另跑一组 **B 的 OEA 关闭**（`env -u SPLASH_DS41_OEA`）的 8 路 warm-shared，比较 `B(OEA on) vs B(OEA off)` 量化 OEA 自身贡献；再比较 `A vs B(OEA off)` 看引擎其余部分的差异。16 路同样各一份（可选，只跑 chat/think-high 两种模式即可）。
- 若要在正式结论里对等，先补齐 1.9.3 的 OEA 派发再测；本设计不把 OEA 差异归因到 B1/B3/B4 等其他改动。

## 1. 固定条件与环境

- 机器：Mac Studio M5 Ultra，512G 统一内存；记录 `sw_vers`、`system_profiler SPDisplaysDataType | grep -E "Chipset|Total Number of Cores|Metal"`，并确认没有其他 GPU/推理进程。
- 权重：`Infatoshi/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored` @ `f07d8148`（510,315,518,165 B，104 文件）；DSpark 草稿 GGUF（7,966,294,016 B，sha256 `c03b70ce…`）。两个构建必须使用同一份 resolve 后的模型目录内容（至少校验文件数与 sha256），分别用自己的 `install` 生成各自 `SPLASH_MODEL_DIR`，避免两分支的 manifest 格式假设互相污染。
- 构建：A 用 1.9.3-ds4.1 的 `server/` + `build/splash`；B 用 1.7.7 的 `server/` + `build/splash`。两者各自独立 venv 或同一 Python 只读依赖；**不要交叉使用 `server/` 与 `build/`**。A 的部署说明见 `docs/deploy-m5-ultra.md`；B 用分支自带 README/部署说明。
- 单实例：同一时刻只运行一个 engine（512G 装不下两份）；每个构建独立 `--cache-dir`（`bench-cache-A`、`bench-cache-B`），避免跨构建的持久缓存污染前缀缓存。
- 生产启动参数（两边一致，仅 `--max-concurrent-requests` 随档位取 8 或 16）：
  `--model Infatoshi/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored --served-model-name deepseek-v4.1-flash --announce-served-name --binary "$SPLASH_BINARY" --host 127.0.0.1 --port 18000 --max-concurrent-requests $W --activations auto --cache-history-spacing 64K --ple-memory 32G --idle-release off --persistent-cache --cache-dir "$CACHE" --max-cache-disk-writes 100G`
- 环境开关（生产口径，两边都设）：
  `SPLASH_DS41_OEA=4,12,9`（仅 1.7.7 生效）、`SPLASH_DSPARK_LM_HEAD=mxfp4`、`SPLASH_MHC_FUSED_MIX=1`、`SPLASH_DS41_FUSED_ROTATION=1`、`SPLASH_MHC_POST_PRE_NORM=1`、`SPLASH_DS41_MOE_INT8=1`、`SPLASH_DS41_DENSE_ATTN_M64=0`；在线 Markov 训练关闭（不设 `SPLASH_DS41_ONLINE_MARKOV`）。两边不要混入别的 `SPLASH_*` 调参。
- 不要让 Spotlight/Time Machine/桌面截图/浏览器占用 GPU；接电源，关闭低电量；记录环境温度（`powermetrics --samplers smc -n 1` 或至少记录测试时间）。连续测试之间间隔 60 s 让 GPU 回落；如发现吞吐随时间下降 >5%，判为热降频，冷却后重跑。

### 启动命令示例（每次启动一个构建）

```bash
# 先设置：SPLASH_ROOT / SPLASH_BINARY / SPLASH_MODEL_DIR / SPLASH_PYTHON / SPLASH_API_KEY_FILE / CACHE / W=8|16
SPLASH_API_KEY="$(tr -d '\r\n' < "$SPLASH_API_KEY_FILE")"; export SPLASH_API_KEY
export SPLASH_ROOT SPLASH_BINARY SPLASH_MODEL_DIR SPLASH_PYTHON CACHE
export SPLASH_DS41_OEA=4,12,9
export SPLASH_DSPARK_LM_HEAD=mxfp4 SPLASH_MHC_FUSED_MIX=1 SPLASH_DS41_FUSED_ROTATION=1
export SPLASH_MHC_POST_PRE_NORM=1 SPLASH_DS41_MOE_INT8=1 SPLASH_DS41_DENSE_ATTN_M64=0
cd "$SPLASH_ROOT"
exec "$SPLASH_PYTHON" -u -m server.server "$SPLASH_MODEL_DIR" \
  --model Infatoshi/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored \
  --served-model-name deepseek-v4.1-flash --announce-served-name \
  --binary "$SPLASH_BINARY" --host 127.0.0.1 --port 18000 \
  --max-concurrent-requests "$W" --activations auto --cache-history-spacing 64K \
  --ple-memory 32G --idle-release off --persistent-cache \
  --cache-dir "$CACHE" --max-cache-disk-writes 100G
```

切换 W 要重启服务；同一 W 下的多个 cell 可以共用一个服务进程，但不同 mode 的 warm-shared 由脚本各自预热（chat 模板不同，必须分别预热）。A/B 交替时用 `kill -TERM` 停服务、确认进程退出后再起下一个；启动方式建议保存为两份参数文件（A/B）后用同一启动函数，只换 `SPLASH_ROOT`、`SPLASH_BINARY`、`SPLASH_MODEL_DIR`、`CACHE`。

B 的 OEA 拆分对照启动：同样命令，但 `env -u SPLASH_DS41_OEA`，`CACHE=.../bench-cache-B-off`，其余不变。

## 2. 三个思考模式（请求体）

三种模式都在同一个 `POST /v1/chat/completions` 上，用 `chat_template_kwargs` 控制（`deepseek41.jinja` 支持 `thinking`、`reasoning_effort`=`low|high|max` 或 1..100）：

| 名称 | `chat_template_kwargs` | 默认 `max_tokens` | 目的 |
| --- | --- | ---: | --- |
| `chat` | `{"thinking": false}` | 512 | 非思考，短答案 |
| `think-high` | `{"thinking": true, "reasoning_effort": "high"}` | 2048 | 思考，effort=75 |
| `think-max` | `{"thinking": true, "reasoning_effort": "max"}` | 4096 | 思考，effort=100 |

固定 `temperature=0`、`stream=true`、`stream_options.include_usage=true`；`reasoning_content` 字段用于首推理 token 时间与推理长度。`finish_reason`、`usage.completion_tokens_details.reasoning_tokens` 要进结果表。`max_tokens` 是本设计的性能预算，不是模型质量评测；若 think-max 多数 `finish_reason=length`，额外跑一个 `--mode think-max --max-tokens 8192` 的 warm-shared 8 路 cell 看稳态（记为补充，不算主验收）。

## 3. 测试矩阵

脚本：`dev/benchmarks/ds41_compare.py`（纯客户端，需从包含它的 checkout 运行）。场景语义：

- `cold-single`：c=1，每个 run 用全新 salt 的 512K prompt，测冷预填充 + 单路 512K 上下文解码。
- `warm-shared`：c=8 或 16，所有请求同一条 512K prompt；先发一条 `max_tokens=8` 预热同模板前缀（不计时），再并发发正式请求，测共享前缀缓存命中下的并发调度/解码吞吐。
- `cold-unique`：c 路各自不同 salt 的 512K prompt，无共享前缀；测冷预填充在并发下的扩展，也是内存压力最大的档（可选/扩展）。

核心矩阵（每格 3 个正式 run；A、B 各一份；下表为单构建）：

| 阶段 | 场景 | 模式 | 并发 W | 每格 runs | 目的 |
| --- | --- | --- | ---: | ---: | --- |
| P0 冒烟 | 短上下文 4K | chat/think-high/think-max | 1 | 1 | 校验模板生效、reasoning_tokens>0、finish_reason 正常 |
| P1 单路 512K | cold-single | chat | 1 | 3 | 冷预填充 + 单路解码基线 |
| P1 | cold-single | think-high | 1 | 3 | 同上（思考） |
| P1 | cold-single | think-max | 1 | 3 | 同上（max） |
| P2 8 路 | warm-shared | chat | 8 | 3 | 8 路聚合吞吐与 TTFT |
| P2 | warm-shared | think-high | 8 | 3 | 同上 |
| P2 | warm-shared | think-max | 8 | 3 | 同上 |
| P3 16 路 | warm-shared | chat | 16 | 3 | 16 路聚合吞吐与 TTFT |
| P3 | warm-shared | think-high | 16 | 3 | 同上 |
| P3 | warm-shared | think-max | 16 | 3 | 同上 |
| P3 拆分 | warm-shared | chat/think-high | 8 | 3 | `B OEA off` 对照（仅 B） |
| P4 扩展（可选） | cold-unique | chat | 8 | 2 | 无共享前缀的 8×512K 冷预填充；先确认有空闲内存与磁盘 |

P0 不算主结果。P3 的 16 路 warm-shared 是用户要求的主档；它和 8 路 warm-shared 一起作为并发结论。P4 若 OOM/超时，可降为 8 路只跑 chat，并在结论里记"16×512K 冷启动内存受限"，不要静默省略。

**时间预估（M5 Ultra，仅用于安排，不用于验收）**：按 1.7.7 的 512K 冷预填充约 30–56 s、8 路聚合约 200–300 tok/s 粗算，P1 每构建约 10–20 分钟，P2+P3 每构建约 40–80 分钟（取决于 think-max 实际生成长度）；另加启动、预热、冷却。建议分多次跑，每次只跑一个 W 档。

## 4. 执行顺序：ABBA 与缓存控制

同一个 W 档（8 或 16）按 **A → B → B → A** 两组轮换（每个构建连续跑完该 W 的所有 mode；第二次回来重跑相同 cell，取 6 个 run 的中位数/合并统计），或每格独立按 A、B、B、A 顺序跑 4 轮。为节省时间，推荐：

1. 启动 A（W=8，cache A 清空），跑 P1 三种模式 + P2 三种模式；停 A。
2. 启动 B（W=8，cache B 清空），跑同样 6 格；停 B。
3. 重启 B（W=8，cache B 保留），再跑同样 6 格（第二次）；停 B。
4. 重启 A（W=8，cache A 保留），再跑同样 6 格；停 A。
5. 重启 A/B 为 W=16，各跑 P3 的 warm-shared 三种模式，同样 A→B→B→A；其中 B 的 OEA off 拆分只跑 chat 与 think-high。
6. 需要时再跑 P4；每次启动前备份 `results/`，每个文件命名带 label/W/mode/scenario/salt。

缓存规则：
- cold-single/P4 每个 run 用新 salt，前缀从第一句就不同，持久缓存不会命中；run 之间的 cache 可保留。
- warm-shared 的预热必须用与正式请求**完全相同的 prompt**（同一 salt、同一 mode）；脚本已实现。**不要**把 A 的缓存目录给 B 用；也不要拿 chat 的预热去测 think-high（模板文本不同）。
- `--persistent-cache` 开启（生产口径）。如果只关心纯内存缓存，可另做 `--no-persistent-cache` 补充，但主对比保持生产参数。

## 5. 客户端命令

先设置 `$PY` 为含本脚本的 Python（只需 `python3` 标准库），`$KEY` 为 API key 文件路径（不要打印密钥），`$URL=http://127.0.0.1:18000`，`$MODEL=deepseek-v4.1-flash`。

单个 cell 示例（warm-shared 8 路）：
```bash
python3 -m dev.benchmarks.ds41_compare cell \
  --base-url "$URL" --api-key-file "$KEY" --model "$MODEL" \
  --label 1.9.3-ds41 --mode think-high --scenario warm-shared \
  --concurrency 8 --context-tokens 524288 --salt w8-think-high-v1 --runs 3 \
  --out results/A-w8-think-high.json
```

循环跑一个构建的 P1+P2（A 或 B）：
```bash
for mode in chat think-high think-max; do
  python3 -m dev.benchmarks.ds41_compare cell --base-url "$URL" --api-key-file "$KEY" \
    --model "$MODEL" --label 1.9.3-ds41 --mode "$mode" --scenario cold-single \
    --concurrency 1 --context-tokens 524288 --salt "cold-$mode-v1" --runs 3 \
    --out "results/A-cold-$mode.json"
  python3 -m dev.benchmarks.ds41_compare cell --base-url "$URL" --api-key-file "$KEY" \
    --model "$MODEL" --label 1.9.3-ds41 --mode "$mode" --scenario warm-shared \
    --concurrency 8 --context-tokens 524288 --salt "w8-$mode-v1" --runs 3 \
    --out "results/A-w8-$mode.json"
done
```
把 `--label` 换成 `1.7.7-ds41` 即 B（每次只让一个构建的服务在监听 18000；脚本自身记录 label，服务端并不知道 label）。W=16 时改 `--concurrency 16`、`--salt "w16-$mode-v1"`、输出文件名。

单项 A/B 对比（同一 cell 的两个结果文件）：
```bash
python3 -m dev.benchmarks.ds41_compare report \
  --a results/A-w8-think-high.json --b results/B-w8-think-high.json \
  --out results/report-w8-think-high.md
```
`report` 的多 run 聚合用每个 run 摘要的中位数，按以下非劣线给出 PASS/FAIL（A 是第一个文件，B 是第二个）。若要按 4 轮 ABBA 合并，可把同 cell 的 JSON 按 `runs` 合并或分别运行 report 后看两次是否同向。

## 6. 指标定义与验收线

每个 run 的 JSON 已含：请求级 `started/first_any/first_reasoning/first_content/finished/finish_reason/usage/timings`，以及摘要：

- **TTFT**：客户端 `first_any - started`（首个 reasoning 或 content token）；另有 `first_content_ms`（首个可见 content）与 server 的 `prompt_ms`。
- **单路 decode 速率**：客户端 `completion_tokens / (finished - first_any)`（tok/s），**以及** server `timings.predicted_per_second`；前者含最终 chunk 到达/客户端调度，后者是引擎自报，两者都报。
- **TPOT**：`(finished - first_any) / (completion_tokens - 1)` 的 p50/p95。
- **聚合吞吐**：一个 batch 的 `sum(completion_tokens) / (最晚 finished - 最早 started)`；同时报 `completion_tokens - reasoning_tokens` 的可见答案吞吐，避免 thinking 长度扭曲两种模式。
- **预填充速率**：server `timings.prompt_per_second`、client `prompt_tokens / TTFT`（附缓存命中率）；cold-single 看冷预填充，warm-shared 看缓存命中下的 TTFT。
- **缓存**：`usage.prompt_tokens_details.cached_tokens` 与 `cache_hit_ratio`；warm-shared 期望高命中，cold 期望 0。
- **DSpark**：`draft_n`、`draft_n_accepted`、`draft_accept_rate`（如果有）；它是解释差异的诊断量，不是唯一验收量。
- **正确性**：请求全部 HTTP 200、`finish_reason` ∈ {`stop`,`length`}、`prompt_tokens` 在校准 ±0.5%、结束码 `74931` 出现在回答/推理文本（`needle_found`）、think 模式 `reasoning_tokens > 0`。失败请求数 >0 要单独列出，不能混进均值。

**非劣验收线（A 相对 B，默认 2% 吞吐 / 3% 延迟余量）**：

| 指标 | 非劣条件（A vs B） |
| --- | --- |
| 聚合输出 tok/s（P2/P3） | A ≥ 0.98 × B（每一格独立判断） |
| 单路 decode tok/s（P1，client 与 server 各看一次） | A ≥ 0.98 × B |
| 冷预填充/冷 TTFT（P1） | A ≤ 1.03 × B |
| 预填充 tok/s（server，P1/P4） | A ≥ 0.97 × B |
| 可见答案 tok/s（去 reasoning 后） | 记录并报告，不单独设硬阈值（由 max_tokens/模板决定） |
| 草稿接受率、缓存命中率 | 只做诊断；若偏离明显，先查是否同一 mode/前缀与模板 |

如果实验的 run 间变异（同一 build 同一 cell 的 3 个 run 的 CV）> 5%，把该 cell 加到 5 个 run 后再算中位数；P2/P3 若有一格与 B 相差 <2% 但方向重要，重复 A/B/B/A 一轮再判。最终结论以 **P1（单路冷 512K）+ P2（8 路 warm-shared）+ P3（16 路 warm-shared）** 的聚合吞吐和 P1 TTFT 为主；P4 作为扩展证据。

## 7. 结果模板与解读

每次 `report` 生成一张 Markdown 表，推荐汇总成：

| 场景/模式 | A 聚合 tok/s | B 聚合 tok/s | A/B | A TTFT p50 ms | B TTFT p50 ms | A/B | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| cold-single / chat | | | | | | | |
| cold-single / think-high | | | | | | | |
| cold-single / think-max | | | | | | | |
| w8 / chat | | | | | | | |
| w8 / think-high | | | | | | | |
| w8 / think-max | | | | | | | |
| w16 / chat | | | | | | | |
| w16 / think-high | | | | | | | |
| w16 / think-max | | | | | | | |

解读规则：
1. 先看 P1：A 若在 chat/think 三档冷 512K 的 TTFT 或单路 decode 上有 >2% 回退，先查 1.9.3 的预填充/解码路径与 DSpark 预算、LaneRows 口径，再看 OEA（P1 单路不触发 OEA，除非 `SPLASH_DS41_OEA_SOLO=1`，本测试不设）。
2. 再看 P2：A/B 聚合吞吐 <0.98 且 server decode 也低 → 查并发调度/批次；若只有 A 低而 B 的 OEA off 也低，说明主要是 OEA 缺失（先补 OEA 再判）。
3. P3：若 16 路 A 通过而 B 不过（或两者都下降），分别记录；不要把 16 路结论套到 8 路。若 16 路内存/OOM 失败，保留失败日志与 `vm_stat`，注明是容量限制而非吞吐回退。
4. think-max 比 think-high 的答案吞吐低是预期（reasoning 更长）；验收看总量与延迟，不直接比较不同模式的 tok/s。
5. 若 A 在 P1/P2/P3 全部达到非劣线，则视为移植版性能验收通过；若个别格 FAIL，按格归因并记录是否与 OEA 缺失或 512K 内存有关。

## 8. 注意事项

- **512K 内存**：单请求 520K 上下文 Metal 峰值约 301 GiB（生产文档），16 路 warm-shared 还要 lane KV、草稿和激活；先 `vm_stat` 确认空闲内存，再启动 16 路。出现 paging/OOM 或请求超时，先记录错误文本与 `finish_reason`，不要通过减少 `max_tokens` 把失败藏掉。P4 冷 16 路最重，按可选阶段处理。
- **缓存温热**：warm-shared 每个 mode 单独预热，且 A/B 的 cache 目录分开；若忘了预热，TTFT 会变成冷预填充，结果不可比。`cold-single` 的每个 run 用不同 salt，避免缓存命中；不要复用上一 run 的 salt。
- **模型目录**：A/B 的 `install` 产物可以不同，但权重与草稿内容必须同 snapshot；把实际 sha256/文件数写入结果说明。A 的 server 代码与 B 的 server 代码不要交叉。
- **OEA 对照组**：B 的 OEA off 只改环境变量、用独立 cache 目录，其余参数不变；若 B 的 8 路 OEA on/off 差距与 1.9.3 的 A/B 差距量级接近，先补 1.9.3 的 OEA 派发再做最终对比。
- **时间/热**：连续 3 个 run 后如 `powermetrics` 显示温度/功耗顶满，冷却 60–120 s；不要在同一时间段混跑冷/热、A/B。
- **脚本可复现性**：`--salt` 固定后 prompt 文本确定；把它写进文件名（如 `v1`），A/B 用同一 salt。脚本从 `count_tokens` 校准，并在结果里保存 `counted_calibration` 与每次 `usage.prompt_tokens`，便于审计。
- **dry-run**：无 GPU 时可先用 mock server 跑 `cell` 小时级 sanity（脚本已用 `/tmp/mock_ds41.py` 验证过 JSON 落盘与 `report` 聚合）；正式结果必须在 M5 Ultra 上按第 4 节 ABBA 采集。
