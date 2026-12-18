#!/usr/bin/env python3
import argparse
import asyncio
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_csv as bc  # noqa: E402
import bench_workload as bw  # noqa: E402
import chat_workload as cw  # noqa: E402
import compare  # noqa: E402

QUIT_PERCENT = 10
SILENT_PERCENT = 1
BURST = 400
BURST_TOKENS = 16
SAMPLE_S = 10.0
SILENT_TIMEOUT_S = 1.0


def plan(requests, seed):
    rng = bw.SplitMix64(seed)
    for r in requests:
        dice = rng.below(100)
        r["kind"] = "silent" if dice < SILENT_PERCENT else "quit" if dice < SILENT_PERCENT + QUIT_PERCENT else "full"
        r["quit_after"] = 1 + rng.below(r["max_new_tokens"])
    return requests


async def stream(session, base, request, start, quit_after=None):
    arrival = request["arrival"]
    times = []
    async with session.post(f"{base}/v1/completions", json=compare.payload(request)) as response:
        if response.status == 429:
            return {"outcome": "rejected", "retry_after": response.headers.get("Retry-After")}
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:300]}")
        async for line in response.content:
            line = line.strip()
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            tokens = json.loads(line[5:])["usage"]["completion_tokens"]
            if tokens > len(times):
                times.extend([compare.now() - start] * (tokens - len(times)))
            if quit_after is not None and len(times) >= quit_after:
                response.close()
                return {"outcome": "quit"}
    if len(times) != request["max_new_tokens"]:
        raise RuntimeError(f"request {request['id']}: {len(times)} of {request['max_new_tokens']} tokens")
    return {"outcome": "finished", **bc.request_metrics(request["id"], len(request["prompt"]), len(times),
                                                        arrival, times[0], times[-1])}


async def leave_silently(session, base, request):
    import aiohttp

    body = {"messages": [{"role": "user", "content": "Tell me a very long story."}], "max_tokens": 1024, "stream": False}
    try:
        async with session.post(f"{base}/v1/chat/completions", json=body,
                                timeout=aiohttp.ClientTimeout(total=SILENT_TIMEOUT_S)) as response:
            await response.read()
            return {"outcome": "rejected" if response.status == 429 else "finished_unasked"}
    except asyncio.TimeoutError:
        return {"outcome": "quit"}


async def one(session, base, request, start):
    while (delay := start + request["arrival"] - compare.now()) > 0:
        await asyncio.sleep(delay)
    try:
        if request.get("kind") == "silent":
            result = await leave_silently(session, base, request)
        else:
            result = await stream(session, base, request, start,
                                  request["quit_after"] if request.get("kind") == "quit" else None)
    except Exception as e:  # noqa: BLE001
        result = {"outcome": "error", "error": repr(e)}
    return {**result, "arrival_s": request["arrival"], "burst": request.get("burst", False)}


def process_memory(pid):
    fields = dict(line.split(":", 1) for line in Path(f"/proc/{pid}/status").read_text().splitlines() if ":" in line)
    return int(fields["VmRSS"].split()[0]) / 1024, int(fields["Threads"])


def sample(server, start):
    m = json.loads(compare.fetch(f"{server.base}/metrics"))
    rss_mib, threads = process_memory(server.process.pid)
    return {"time_s": round(compare.now() - start, 1), "rss_mib": round(rss_mib, 1), "threads": threads,
            "gpu_mib": compare.gpu_memory_used_mib(), **m["requests"], "blocks_free": m["kv"]["blocks_free"],
            "blocks_total": m["kv"]["blocks_total"], "output_total": m["tokens"]["output_total"]}


async def soak(server, requests):
    import aiohttp

    loop = asyncio.get_running_loop()
    samples, done = [], False
    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None), connector=connector) as session:
        start = compare.now()

        async def poll():
            while not done:
                samples.append(await loop.run_in_executor(None, sample, server, start))
                await asyncio.sleep(SAMPLE_S)

        poller = asyncio.create_task(poll())
        results = await asyncio.gather(*[one(session, server.base, r, start) for r in requests])
        done = True
        await poller
        await asyncio.sleep(2.0)
        samples.append(await loop.run_in_executor(None, sample, server, start))
    return results, samples


def windows(results, length_s):
    out = {}
    for r in results:
        if r["outcome"] == "finished" and not r["burst"]:
            out.setdefault(int(r["arrival_s"] // length_s), []).append(r)
    return [{"from_s": k * length_s, "requests": len(v),
             **{f"{name}_p{q}": bc.percentile([r[name] for r in v], q) for name in ("ttft_s", "tpot_s") for q in (50, 99)}}
            for k, v in sorted(out.items())]


def settled(samples):
    return [s for s in samples if s["time_s"] >= min(600.0, samples[-1]["time_s"] / 4)]


def summarize(results, samples, window_s):
    count = {}
    for r in results:
        count[r["outcome"]] = count.get(r["outcome"], 0) + 1
    last, steady = samples[-1], settled(samples)
    return {
        "outcomes": count,
        "errors": [r["error"] for r in results if r["outcome"] == "error"][:20],
        "rejected_without_retry_after": sum(r["outcome"] == "rejected" and r.get("retry_after", "1") is None for r in results),
        "server": {k: last[k] for k in ("finished_total", "cancelled_total", "rejected_total", "preemptions_total", "output_total")},
        "left_behind": {"waiting": last["waiting"], "running": last["running"],
                        "blocks": last["blocks_total"] - 1 - last["blocks_free"]},
        "rss_mib": {"settled": steady[0]["rss_mib"], "last": last["rss_mib"], "max": max(s["rss_mib"] for s in samples)},
        "gpu_mib": {"settled": steady[0]["gpu_mib"], "last": last["gpu_mib"], "max": max(s["gpu_mib"] for s in samples)},
        "windows": windows(results, window_s),
    }


def healthy(s):
    return (not s["errors"] and not any(s["left_behind"].values()) and not s["rejected_without_retry_after"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Hours of chat traffic against engine serve with clients that leave and "
                                             "bursts past the queue limit, watching memory, latency and leftovers.")
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--rate", type=float, default=3.0, help="requests per second, Poisson")
    ap.add_argument("--burst-every", type=float, default=900.0, help=f"seconds between bursts of {BURST} requests")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--engine", type=Path, default=Path("build/release/bin/engine"))
    ap.add_argument("--model", type=Path, default=Path("models/tinyllama"))
    ap.add_argument("--chat-data", type=Path, default=Path.home() / ".cache/llmie-data/sharegpt.json")
    ap.add_argument("--out-dir", type=Path, default=Path("results/soak"))
    args = ap.parse_args(argv)
    seconds = args.hours * 3600
    requests = plan(cw.make_workload(cw.load(args.chat_data), *cw.encoders(args.model), max(1, round(args.rate * seconds)),
                                     args.rate, args.seed), args.seed + 1)
    at = args.burst_every / 2
    while at < seconds:
        short = bw.make_workload(BURST, (16, 64), (BURST_TOKENS, BURST_TOKENS), seed=args.seed + round(at))
        requests += [{**r, "id": len(requests) + i, "arrival": at, "burst": True} for i, r in enumerate(short)]
        at += args.burst_every
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(requests)} requests over {args.hours} h", flush=True)
    with compare.Server("engine", "default", args, args.out_dir / "server.log") as server:
        results, samples = asyncio.run(soak(server, requests))
    summary = {"hours": args.hours, "rate": args.rate, "burst": BURST, "burst_every_s": args.burst_every,
               "quit_percent": QUIT_PERCENT + SILENT_PERCENT, "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                        cwd=args.repo).stdout.strip(),
               "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **summarize(results, samples, seconds / 8)}
    compare.save(args.out_dir / "summary.json", summary)
    with open(args.out_dir / "samples.csv", "w", newline="") as f:
        w = csv.DictWriter(f, samples[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(samples)
    print(json.dumps(summary, indent=1))
    return 0 if healthy(summary) else 1


if __name__ == "__main__":
    sys.exit(main())
