#!/usr/bin/env python3
"""Compare DeepSeek-V4.1 Flash serving performance of two Splash builds.

Client-side only: start one build's server yourself, point this script at it, and
run one cell (mode x concurrency x scenario).  The script builds a deterministic
prompt of the requested token length (default 524288 = 512K tokens), warms the
prefix cache when the scenario asks for it, launches the concurrent requests
from a barrier, and records both client-side timings and the server's own
timings/usage fields (prompt_per_second, predicted_per_second, cache_n,
draft_n/draft_n_accepted, cached_tokens, reasoning_tokens).

Examples (run from a checkout holding this script):
  python3 -m dev.benchmarks.ds41_compare cell --base-url http://127.0.0.1:18000 \\
      --api-key-file ~/llm/secrets/api-key --model deepseek-v4.1-flash \\
      --label 1.9.3-ds41 --mode chat --scenario warm-shared --concurrency 8 \\
      --context-tokens 524288 --salt chat-w8-v1 --runs 3 --out results/A-chat-w8.json
  python3 -m dev.benchmarks.ds41_compare cell ... --mode think-max --scenario cold-single ...
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import secrets
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

MODES = {
    # The DeepSeek-V4.1 template maps low/high/max to effort budgets 50/75/100.
    "chat": {"kwargs": {"thinking": False}, "max_tokens": 512},
    "think-high": {"kwargs": {"thinking": True, "reasoning_effort": "high"}, "max_tokens": 2048},
    "think-max": {"kwargs": {"thinking": True, "reasoning_effort": "max"}, "max_tokens": 4096},
}

# A deterministic prose block; count_tokens, not a word count, decides repeats.
BASE = " ".join(
    [
        "The long context benchmark keeps every page of the ledger beside the river.",
        "A careful reader can find the hidden code near the end of the passage.",
        "Numbers and names are repeated so that the prefix cache has real pages to keep.",
        "Each request asks for a short answer after a very long evidence reading.",
        "The engine should stream reasoning first and then the final visible text.",
        "Measure the first token, the steady decode rate, and the aggregate rate.",
    ] * 16
)
QUESTION = "Write a detailed explanation of the passage's main point, then repeat its verification code."
NEEDLE = "The verification code is 74931."


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def stats(values):
    vals = [v for v in values if v is not None and math.isfinite(v)]
    return {
        "n": len(vals),
        "p50": percentile(vals, 0.5),
        "p95": percentile(vals, 0.95),
        "max": max(vals) if vals else None,
        "mean": statistics.fmean(vals) if vals else None,
    }


def request_json(url, body, key, timeout):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def prompt_text(repeats, salt):
    return (
        "Benchmark run " + salt + ". "
        + (BASE + " ") * repeats
        + "\n" + QUESTION + " " + NEEDLE
    )


def count_prompt(base_url, model, kwargs, text, key, timeout):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "chat_template_kwargs": kwargs,
    }
    answer = request_json(base_url + "/v1/chat/completions/count_tokens", body, key, timeout)
    return int(answer["input_tokens"])


def calibrate(base_url, model, kwargs, target, key, timeout):
    """Find the repeated-block count whose counted prompt tokens are closest to target."""
    memo = {}

    def count(repeats):
        if repeats not in memo:
            memo[repeats] = count_prompt(base_url, model, kwargs, prompt_text(repeats, "cal"), key, timeout)
        return memo[repeats]

    if count(0) > target:
        raise RuntimeError(f"target {target} is below the question's own token count {count(0)}")
    hi = 1
    while count(hi) < target:
        hi *= 2
    lo = 0
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if count(mid) <= target:
            lo = mid
        else:
            hi = mid
    return lo, count(lo)


def one_request(base_url, model, key, text, kwargs, max_tokens, timeout, index):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": kwargs,
    }
    started = time.perf_counter()
    out = {
        "index": index,
        "ok": False,
        "error": None,
        "started": started,
        "finished": None,
        "first_any": None,
        "first_reasoning": None,
        "first_content": None,
        "finish_reason": None,
        "usage": None,
        "timings": None,
        "reasoning_chars": 0,
        "content_chars": 0,
        "needle": False,
    }
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(base_url + "/v1/chat/completions", data=data, headers=headers)
    reason = []
    content = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}")
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                obj = json.loads(payload)
                if obj.get("timings"):
                    out["timings"] = obj["timings"]
                if obj.get("usage"):
                    out["usage"] = obj["usage"]
                for choice in obj.get("choices", []):
                    if choice.get("finish_reason") is not None:
                        out["finish_reason"] = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    c = delta.get("content") or ""
                    now = time.perf_counter()
                    if r or c:
                        if out["first_any"] is None:
                            out["first_any"] = now
                        if r and out["first_reasoning"] is None:
                            out["first_reasoning"] = now
                        if c and out["first_content"] is None:
                            out["first_content"] = now
                    if r:
                        reason.append(r)
                    if c:
                        content.append(c)
        out["finished"] = time.perf_counter()
        out["ok"] = True
        out["reasoning_chars"] = sum(len(x) for x in reason)
        out["content_chars"] = sum(len(x) for x in content)
        out["needle"] = NEEDLE.split(" ")[-1].strip(".") in ("".join(reason) + "".join(content))
    except Exception as error:  # noqa: BLE001 - a failed request is a measurement
        out["finished"] = time.perf_counter()
        out["error"] = str(error)
        try:
            if isinstance(error, urllib.error.HTTPError):
                out["error"] += ": " + error.read().decode("utf-8", "replace")[:500]
        except Exception:
            pass
    return out


def perform(base_url, model, key, text, kwargs, max_tokens, timeout, index):
    r = one_request(base_url, model, key, text, kwargs, max_tokens, timeout, index)
    if r["finished"] is not None:
        total = (r["finished"] - r["started"]) * 1000.0
        r["wall_ms"] = total
        r["ttft_ms"] = (r["first_any"] - r["started"]) * 1000.0 if r["first_any"] else None
        r["first_content_ms"] = (r["first_content"] - r["started"]) * 1000.0 if r["first_content"] else None
        r["decode_ms"] = (r["finished"] - r["first_any"]) * 1000.0 if r["first_any"] else None
        usage = r["usage"] or {}
        ct = usage.get("completion_tokens") or 0
        if r["decode_ms"] and r["decode_ms"] > 0:
            r["client_output_tok_s"] = ct * 1000.0 / r["decode_ms"]
        if ct > 1 and r["decode_ms"]:
            r["client_tpot_ms"] = r["decode_ms"] / (ct - 1)
        timing = r["timings"] or {}
        for src, dst in (
            ("predicted_per_second", "server_decode_tok_s"),
            ("prompt_per_second", "server_prompt_tok_s"),
            ("predicted_ms", "server_predicted_ms"),
            ("prompt_ms", "server_prompt_ms"),
            ("draft_n", "draft_n"),
            ("draft_n_accepted", "draft_n_accepted"),
        ):
            if src in timing:
                r[dst] = timing[src]
    return r


def run_batch(base_url, model, key, texts, kwargs, max_tokens, timeout):
    n = len(texts)
    barrier = threading.Barrier(n + 1)
    results = [None] * n
    batch_start = [0.0]

    def worker(i):
        barrier.wait()
        results[i] = perform(base_url, model, key, texts[i], kwargs, max_tokens, timeout, i)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n)]
    for t in threads:
        t.start()
    barrier.wait()
    batch_start[0] = time.perf_counter()
    for t in threads:
        t.join()
    return results, batch_start[0]


def summarize(results, label, mode, scenario, concurrency, run_index, target_tokens, salt):
    ok = [r for r in results if r["ok"]]
    wall_s = None
    if ok:
        wall_s = max(r["finished"] for r in ok) - min(r["started"] for r in ok)
    prompt_tokens = [(r["usage"] or {}).get("prompt_tokens") for r in ok]
    cached_tokens = [((r["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens") for r in ok]
    completion = [(r["usage"] or {}).get("completion_tokens") for r in ok]
    reasoning = [((r["usage"] or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0) for r in ok]
    prompt_ok = sum(1 for x in prompt_tokens if x is not None)
    ct = sum(x or 0 for x in completion)
    rt = sum(x or 0 for x in reasoning)
    draft = sum(r.get("draft_n") or 0 for r in ok)
    accepted = sum(r.get("draft_n_accepted") or 0 for r in ok)
    summary = {
        "label": label,
        "mode": mode,
        "scenario": scenario,
        "concurrency": concurrency,
        "run": run_index,
        "salt": salt,
        "target_prompt_tokens": target_tokens,
        "requests": len(results),
        "ok": len(ok),
        "failed": len(results) - len(ok),
        "batch_wall_s": wall_s,
        "aggregate_output_tok_s": (ct / wall_s) if wall_s and ct else None,
        "aggregate_reasoning_tok_s": (rt / wall_s) if wall_s and rt else (0.0 if wall_s else None),
        "aggregate_answer_tok_s": ((ct - rt) / wall_s) if wall_s else None,
        "aggregate_completion_tokens": ct,
        "aggregate_reasoning_tokens": rt,
        "prompt_tokens_median": statistics.median(prompt_tokens) if prompt_ok else None,
        "cached_tokens_median": statistics.median([x for x in cached_tokens if x is not None]) if ok else None,
        "cache_hit_ratio": (sum(x or 0 for x in cached_tokens) / sum(x or 0 for x in prompt_tokens)) if sum(x or 0 for x in prompt_tokens) else None,
        "ttft_ms": stats([r.get("ttft_ms") for r in ok]),
        "first_content_ms": stats([r.get("first_content_ms") for r in ok]),
        "wall_ms": stats([r.get("wall_ms") for r in ok]),
        "client_output_tok_s": stats([r.get("client_output_tok_s") for r in ok]),
        "client_tpot_ms": stats([r.get("client_tpot_ms") for r in ok]),
        "server_decode_tok_s": stats([r.get("server_decode_tok_s") for r in ok]),
        "server_prompt_tok_s": stats([r.get("server_prompt_tok_s") for r in ok]),
        "server_ttft_ms": stats([r.get("server_prompt_ms") for r in ok]),
        "draft_n": draft,
        "draft_n_accepted": accepted,
        "draft_accept_rate": (accepted / draft) if draft else None,
        "finish_reasons": sorted({r.get("finish_reason") for r in ok if r.get("finish_reason")}),
        "needle_found": sum(1 for r in ok if r.get("needle")),
        "errors": [r["error"] for r in results if not r["ok"]][:5],
    }
    return summary


def _cell_key(record):
    return (record["mode"], record["scenario"], record["concurrency"], record["context_tokens"], record["max_tokens"])


def _median_runs(record, getter):
    values = []
    for run in record["runs"]:
        value = getter(run["summary"])
        if isinstance(value, dict):
            value = value.get("p50")
        if value is not None:
            values.append(float(value))
    return statistics.median(values) if values else None


def _ratio(a, b):
    if a is None or b in (None, 0):
        return None
    return a / b


def report(args):
    a_rec = json.loads(args.a.read_text(encoding="utf-8"))
    b_rec = json.loads(args.b.read_text(encoding="utf-8"))
    if _cell_key(a_rec) != _cell_key(b_rec):
        raise SystemExit("A and B files are not the same cell: " + str(_cell_key(a_rec)) + " vs " + str(_cell_key(b_rec)))

    def med(rec, key):
        return _median_runs(rec, lambda s: s.get(key))

    rows = []
    # Higher-is-better metrics except ttft; report every primary metric with its ratio.
    metrics = [
        ("aggregate_output_tok_s", "总输出 tok/s", True),
        ("client_output_tok_s", "单路 decode tok/s", True),
        ("server_decode_tok_s", "server decode tok/s", True),
        ("server_prompt_tok_s", "prefill tok/s", True),
        ("ttft_ms", "TTFT ms", False),
        ("server_ttft_ms", "server TTFT ms", False),
        ("cache_hit_ratio", "缓存命中率", True),
        ("draft_accept_rate", "草稿接受率", True),
    ]
    lines = [f"# {a_rec['label']} vs {b_rec['label']}  ({a_rec['mode']} / {a_rec['scenario']} / c={a_rec['concurrency']}, target={a_rec['context_tokens']} tokens)", "",
             "| 指标 | A | B | A/B | 方向 | 非劣检查 |", "| --- | ---: | ---: | ---: | --- | --- |"]
    for key, name, higher_better in metrics:
        a, b = med(a_rec, key), med(b_rec, key)
        ratio = _ratio(a, b)
        if a is None or b is None:
            verdict = "n/a"
        elif higher_better:
            verdict = "PASS" if a >= b * 0.98 else "FAIL"
        else:
            verdict = "PASS" if a <= b * 1.03 else "FAIL"
        fmt = (lambda v: "n/a" if v is None else (f"{v:.4g}"))
        lines.append(f"| {name} | {fmt(a)} | {fmt(b)} | {fmt(ratio)} | {'越高越好' if higher_better else '越低越好'} | {verdict} |")
    lines += ["", f"- requests: A {a_rec['runs'][0]['summary']['requests']} ok {a_rec['runs'][0]['summary']['ok']} / B {b_rec['runs'][0]['summary']['requests']} ok {b_rec['runs'][0]['summary']['ok']}", ""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cell = sub.add_parser("cell", help="run one mode x concurrency x scenario cell")
    cell.add_argument("--base-url", default="http://127.0.0.1:8000")
    cell.add_argument("--api-key-file", type=pathlib.Path)
    cell.add_argument("--api-key")
    cell.add_argument("--model", default="deepseek-v4.1-flash")
    cell.add_argument("--label", required=True, help="build label, e.g. 1.9.3-ds41 or 1.7.7-ds41")
    cell.add_argument("--mode", choices=MODES.keys(), required=True)
    cell.add_argument("--scenario", choices=("cold-single", "warm-shared", "cold-unique"), required=True)
    cell.add_argument("--concurrency", type=int, default=1)
    cell.add_argument("--context-tokens", type=int, default=524288)
    cell.add_argument("--max-tokens", type=int, default=None)
    cell.add_argument("--salt", default=None)
    cell.add_argument("--runs", type=int, default=3)
    cell.add_argument("--timeout", type=float, default=3600.0)
    cell.add_argument("--out", type=pathlib.Path, required=True)
    rp = sub.add_parser("report", help="compare two cell result JSON files (A vs B)")
    rp.add_argument("--a", type=pathlib.Path, required=True)
    rp.add_argument("--b", type=pathlib.Path, required=True)
    rp.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args(argv)
    if args.command == "report":
        report(args)
        return 0
    if args.scenario == "cold-single" and args.concurrency != 1:
        parser.error("cold-single needs --concurrency 1; use cold-unique for N cold requests")
    key = args.api_key
    if key is None and args.api_key_file:
        key = args.api_key_file.read_text(encoding="utf-8").strip()
    base_url = args.base_url.rstrip("/")
    mode = MODES[args.mode]
    kwargs = mode["kwargs"]
    max_tokens = args.max_tokens or mode["max_tokens"]
    salt = args.salt or secrets.token_hex(8)
    print(f"calibrating prompt to {args.context_tokens} tokens (mode {args.mode}) ...", file=sys.stderr)
    repeats, counted = calibrate(base_url, args.model, kwargs, args.context_tokens, key, args.timeout)
    print(f"repeats={repeats} counted={counted} (salt adds a few tokens; usage.prompt_tokens is authoritative)", file=sys.stderr)

    records = {"label": args.label, "mode": args.mode, "scenario": args.scenario,
               "concurrency": args.concurrency, "context_tokens": args.context_tokens,
               "max_tokens": max_tokens, "salt": salt, "counted_calibration": counted,
               "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "runs": []}
    if args.scenario == "warm-shared":
        text = prompt_text(repeats, salt)
        print("warming shared prefix ...", file=sys.stderr)
        perf = perform(base_url, args.model, key, text, kwargs, 8, args.timeout, -1)
        if not perf["ok"]:
            raise SystemExit("warmup failed: " + str(perf.get("error")))
        texts = [text] * args.concurrency
    for run_index in range(args.runs):
        if args.scenario == "cold-single":
            text = prompt_text(repeats, f"{salt}-r{run_index}")
            texts = [text]
        elif args.scenario == "cold-unique":
            texts = [prompt_text(repeats, f"{salt}-r{run_index}-q{i}") for i in range(args.concurrency)]
        results, batch_start = run_batch(base_url, args.model, key, texts, kwargs, max_tokens, args.timeout)
        summary = summarize(results, args.label, args.mode, args.scenario, args.concurrency,
                            run_index, args.context_tokens, salt)
        records["runs"].append({"summary": summary, "requests": results})
        print(
            f"{args.label} {args.mode} {args.scenario} c={args.concurrency} run={run_index}: "
            f"ok={summary['ok']}/{summary['requests']} wall={summary['batch_wall_s']} "
            f"agg_tok/s={summary['aggregate_output_tok_s']} ttft_p50={summary['ttft_ms']['p50']} "
            f"decode_p50={summary['client_output_tok_s']['p50']} "
            f"server_decode_p50={summary['server_decode_tok_s']['p50']} "
            f"draft_accept={summary['draft_accept_rate']} errors={summary['errors']}",
            flush=True,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
