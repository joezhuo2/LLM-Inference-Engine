#!/usr/bin/env python3
import argparse
import asyncio
import functools
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_csv as bc  # noqa: E402
import bench_workload as bw  # noqa: E402
import chat_workload as cw  # noqa: E402

HOME = Path.home()
SYSTEMS = ("engine", "vllm", "sglang")
TESTS = (1, 2, 3, 4, 5, 6, 7, 8)
SHARE = 0.7
MAX_SEQS = 64
MEMORY_MAX_SEQS = 256
BUDGET = 512
CONTEXT = 2048
SLO_TTFT_MS = 500.0
SLO_TPOT_MS = 15.0
LOOSE_TPOT_MS = 50.0
TARGET_ATTAINMENT = 0.9
GPU_HOUR_USD = 0.10
KWH_USD = 0.1817
PORTS = {"engine": 8125, "vllm": 8123, "sglang": 8124}

CONCURRENCY = (1, 4, 16, 64)
RATES = (1, 2, 4, 6, 8)
CHAT_RATES = (1, 2, 3, 4, 6, 8, 10)
CHAT_SECONDS = 60
LONG_PROMPT = 2040
PREFIX = 1024
STALL_LONG = 1917
STALL_SHORT = 15
QUICK = False


def server_command(system, cfg, args):
    seqs = MEMORY_MAX_SEQS if cfg == "memory" else MAX_SEQS
    port = str(PORTS[system])
    if system == "engine":
        cmd = [str(args.engine), "serve", "--model", str(args.model), "--port", port,
               "--max-batch", str(seqs), "--graphs", "--gpu-memory-utilization", str(SHARE)]
        if cfg in ("budget", "whole"):
            cmd += ["--token-budget", str(BUDGET if cfg == "budget" else 0)]
        if cfg == "nocache":
            cmd += ["--no-prefix-cache"]
    elif system == "vllm":
        cmd = [str(args.vllm), "serve", str(args.model), "--host", "127.0.0.1", "--port", port,
               "--dtype", "bfloat16", "--max-num-seqs", str(seqs),
               "--gpu-memory-utilization", str(SHARE), "--max-model-len", str(CONTEXT),
               "--generation-config", "vllm", "--served-model-name", "default"]
        if cfg == "budget":
            cmd += ["--max-num-batched-tokens", str(BUDGET)]
        if cfg == "nocache":
            cmd += ["--no-enable-prefix-caching"]
    else:
        cmd = [str(args.sglang_python), "-m", "sglang.launch_server", "--model-path", str(args.model),
               "--host", "127.0.0.1", "--port", port, "--dtype", "bfloat16",
               "--mem-fraction-static", str(SHARE), "--max-running-requests", str(seqs),
               "--context-length", str(CONTEXT), "--cuda-graph-max-bs-decode", str(seqs),
               "--enable-metrics"]
        if cfg == "budget":
            cmd += ["--chunked-prefill-size", str(BUDGET)]
        if cfg == "nocache":
            cmd += ["--disable-radix-cache"]
    return cmd


LOG_PATTERNS = {
    "engine": {
        "kv_blocks": r"with (\d+) KV blocks",
        "load_s": r"loaded weights in ([\d.]+) s",
        "graphs_s": r"captured CUDA Graphs for \d+ batch sizes in ([\d.]+) s",
    },
    "vllm": {
        "kv_tokens": r"GPU KV cache size: ([\d,]+) tokens",
        "load_s": r"Model loading took [\d.]+ GiB memory and ([\d.]+) seconds",
        "compile_s": r"torch\.compile (?:takes|took) ([\d.]+) s in total",
        "graphs_s": r"Graph capturing finished in ([\d.]+) secs",
        "attention": r"Using (\w+) attention backend",
    },
    "sglang": {
        "kv_tokens": r"max_total_num_tokens=(\d+)",
        "load_s": r"load_weight=([\d.]+)",
        "graphs_prefill_s": r"cuda_graph=\{prefill=([\d.]+)",
        "graphs_decode_s": r"cuda_graph=\{prefill=[\d.]+, decode=([\d.]+)",
        "attention": r"Use (\w+) backend by default",
    },
}


def parse_log(system, text):
    out = {}
    for key, pattern in LOG_PATTERNS[system].items():
        m = re.findall(pattern, text)
        if m:
            value = m[-1].replace(",", "")
            out[key] = value if key == "attention" else float(value)
    if "kv_blocks" in out:
        out["kv_tokens"] = out.pop("kv_blocks") * 16
    if system == "sglang" and "graphs_prefill_s" in out:
        out["graphs_s"] = out["graphs_prefill_s"] + out.get("graphs_decode_s", 0.0)
    if system == "vllm" and "compile_s" in out:
        out["graphs_s"] = out.get("graphs_s", 0.0) + out["compile_s"]
    return out


def fetch(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode()


def gpu_memory_used_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return float(out.splitlines()[0])


def running_and_preempted(system, base):
    text = fetch(f"{base}/metrics")
    if system == "engine":
        m = json.loads(text)["requests"]
        return m["running"], m["preemptions_total"]
    names = {"vllm": ("vllm:num_requests_running", "vllm:num_preemptions_total"),
             "sglang": ("sglang:num_running_reqs", "sglang:num_retracted_reqs")}[system]
    values = []
    for name in names:
        found = re.findall(rf"^{re.escape(name)}(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)\s*$", text, re.M)
        values.append(sum(float(v) for v in found))
    return values[0], values[1]


class Server:
    def __init__(self, system, cfg, args, log_path):
        self.system, self.cfg, self.args, self.log_path = system, cfg, args, log_path
        self.base = f"http://127.0.0.1:{PORTS[system]}"
        self.process = None

    def __enter__(self):
        wait_gpu_idle()
        before = gpu_memory_used_mib()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        with open(self.log_path, "w") as log:
            self.process = subprocess.Popen(server_command(self.system, self.cfg, self.args), stdout=log,
                                            stderr=subprocess.STDOUT, start_new_session=True,
                                            cwd=self.args.repo)
        try:
            return self._wait_ready(start, before)
        except BaseException:
            self.__exit__()
            raise

    def _wait_ready(self, start, before):
        deadline = start + 1800
        while True:
            if self.process.poll() is not None:
                raise RuntimeError(f"{self.system} {self.cfg} exited with {self.process.returncode}; "
                                   f"see {self.log_path}")
            try:
                fetch(f"{self.base}/health")
                break
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                if time.perf_counter() > deadline:
                    raise RuntimeError(f"{self.system} did not answer within 30 minutes")
                time.sleep(0.25)
        health_s = time.perf_counter() - start
        asyncio.run(drive(self.base, [request_of([1, 450, 4996], 1, 0.0, 0)]))
        ready_s = time.perf_counter() - start
        time.sleep(1.0)
        self.startup = {"health_s": health_s, "ready_s": ready_s,
                        "footprint_mib": gpu_memory_used_mib() - before}
        self.startup.update(parse_log(self.system, self.log_path.read_text(errors="replace")))
        return self

    def __exit__(self, *exc):
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        return False


def wait_gpu_idle(limit_mib=1500, timeout_s=120):
    deadline = time.perf_counter() + timeout_s
    while gpu_memory_used_mib() > limit_mib and time.perf_counter() < deadline:
        time.sleep(1.0)


def request_of(prompt, max_new_tokens, arrival, rid):
    return {"id": rid, "prompt": prompt, "max_new_tokens": max_new_tokens, "arrival": arrival}


def payload(request):
    return {"model": "default", "prompt": request["prompt"], "max_tokens": request["max_new_tokens"],
            "min_tokens": request["max_new_tokens"], "temperature": 0, "ignore_eos": True,
            "stream": True, "stream_options": {"include_usage": True, "continuous_usage_stats": True}}


async def send(session, base, request, start, gate=None):
    if gate is None:
        delay = start + request["arrival"] - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
    else:
        await gate.acquire()
    sent = time.perf_counter() - start
    times, count, multi = [], 0, 0
    try:
        async with session.post(f"{base}/v1/completions", json=payload(request)) as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:300]}")
            async for line in response.content:
                line = line.strip()
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                event = json.loads(line[5:])
                reasons = {c.get("finish_reason") for c in event.get("choices") or []} - {None, "length", "stop"}
                if event.get("error") or reasons:
                    raise RuntimeError(f"request {request['id']}: {event.get('error') or reasons}")
                usage = event.get("usage") or {}
                tokens = usage.get("completion_tokens")
                if tokens is None or tokens <= count:
                    continue
                now = time.perf_counter() - start
                multi += tokens - count > 1
                times.extend([now] * (tokens - count))
                count = tokens
    finally:
        if gate is not None:
            gate.release()
    if count != request["max_new_tokens"]:
        raise RuntimeError(f"request {request['id']}: {count} tokens, {request['max_new_tokens']} asked for")
    arrival = sent if gate is not None else request["arrival"]
    m = bc.request_metrics(request["id"], len(request["prompt"]), count, arrival, times[0], times[-1])
    m.update(sent_s=sent, token_times=times, multi_token_chunks=multi)
    return m


async def drive(base, requests, concurrency=None):
    import aiohttp

    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None), connector=connector) as s:
        gate = asyncio.Semaphore(concurrency) if concurrency else None
        start = time.perf_counter()
        return await asyncio.gather(*[send(s, base, r, start, gate) for r in requests])


def workload(n, prompt_len, output_len, seed, rate=0.0):
    return bw.make_workload(n, (prompt_len, prompt_len) if isinstance(prompt_len, int) else prompt_len,
                            (output_len, output_len) if isinstance(output_len, int) else output_len,
                            request_rate=rate, seed=seed)


def warm(base, seed):
    asyncio.run(drive(base, workload(3, (16, 256), 16, seed)))


def wall_of(metrics):
    first = min(m["sent_s"] for m in metrics)
    return max(m["arrival_s"] + m["latency_s"] for m in metrics) - first


def summary_of(metrics):
    s = bc.summarize(metrics, wall_of(metrics))
    s["multi_token_chunks"] = sum(m["multi_token_chunks"] for m in metrics)
    return s


def slim(metrics):
    return [{k: v for k, v in m.items() if k != "token_times"} for m in metrics]


def test_throughput(server, seed):
    out = {}
    for i, c in enumerate(CONCURRENCY):
        warm(server.base, seed * 100 + 50 + i)
        metrics = asyncio.run(drive(server.base, workload(max(32, 4 * c), 64, 64, seed * 100 + i), c))
        out[str(c)] = summary_of(metrics)
    return out


def slo_fields(metrics, wall_s):
    def met(limit_ms):
        return [m for m in metrics if m["ttft_s"] * 1e3 <= SLO_TTFT_MS
                and (math.isnan(m["tpot_s"]) or m["tpot_s"] * 1e3 <= limit_ms)]
    good = met(SLO_TPOT_MS)
    return {"attainment": len(good) / len(metrics), "attainment_loose": len(met(LOOSE_TPOT_MS)) / len(metrics),
            "goodput": len(good) / wall_s}


def test_load(server, seed):
    out = {}
    for i, rate in enumerate(RATES):
        warm(server.base, seed * 100 + 50 + i)
        _, preempt_before = running_and_preempted(server.system, server.base)
        metrics = asyncio.run(drive(server.base, workload(24 if QUICK else 120, (16, 512), (16, 256), seed * 100 + i, rate)))
        _, preempt_after = running_and_preempted(server.system, server.base)
        s = summary_of(metrics)
        s.update(slo_fields(metrics, s["wall_s"]), preemptions=preempt_after - preempt_before)
        out[str(rate)] = s
    return out


class PowerSampler:
    def __enter__(self):
        self.watts, self.stop = [], threading.Event()
        self.thread = threading.Thread(target=self._poll)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        return False

    def _poll(self):
        while not self.stop.wait(1.0):
            out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout
            try:
                self.watts.append(float(out.splitlines()[0]))
            except (IndexError, ValueError):
                continue

    def median(self):
        return statistics.median(self.watts) if self.watts else None


@functools.lru_cache(maxsize=1)
def chat_source(path, model):
    return cw.load(path), cw.encoders(model)


def test_chat(server, seed):
    pairs, (encode_prompt, encode_answer) = chat_source(server.args.chat_data, server.args.model)
    out = {}
    for i, rate in enumerate(CHAT_RATES):
        requests = cw.make_workload(pairs, encode_prompt, encode_answer,
                                    24 if QUICK else CHAT_SECONDS * rate, rate, seed * 100 + i)
        warm(server.base, seed * 100 + 50 + i)
        _, preempt_before = running_and_preempted(server.system, server.base)
        with PowerSampler() as power:
            metrics = asyncio.run(drive(server.base, requests))
        _, preempt_after = running_and_preempted(server.system, server.base)
        s = summary_of(metrics)
        s.update(slo_fields(metrics, s["wall_s"]), preemptions=preempt_after - preempt_before,
                 gpu_power_w=power.median())
        out[str(rate)] = s
    return out


def test_long_prompt(server, seed):
    asyncio.run(drive(server.base, [request_of(r["prompt"], 1, 0.0, r["id"])
                                    for r in workload(2, LONG_PROMPT, 1, seed + 1)], 1))
    ttfts = []
    for i in range(5):
        r = workload(1, LONG_PROMPT, 1, seed * 10 + i)[0]
        ttfts.append(asyncio.run(drive(server.base, [r]))[0]["ttft_s"])
    return {"prompt_tokens": LONG_PROMPT, "ttft_s": ttfts, "ttft_s_median": statistics.median(ttfts)}


def test_prefix(server, seed):
    warm(server.base, seed + 1)
    rng = bw.SplitMix64(seed + 7)
    prefix = [1] + [3 + rng.below(31997) for _ in range(PREFIX - 1)]
    requests = workload(32, PREFIX // 16 + 1, 32, seed, rate=2.0)
    for r in requests:
        r["prompt"] = prefix + r["prompt"][1:]
    metrics = asyncio.run(drive(server.base, requests))
    s = summary_of(metrics)
    later = [m["ttft_s"] for m in metrics if m["id"] > 0]
    s.update(first_ttft_s=next(m["ttft_s"] for m in metrics if m["id"] == 0),
             later_ttft_s_p50=bc.percentile(later, 50), prefix_tokens=PREFIX)
    return s


def test_stall(server, seed):
    warm(server.base, seed + 1)
    shorts = workload(STALL_SHORT, (32, 256), 128, seed)
    for i, r in enumerate(shorts):
        r["arrival"] = i / 16
    long_arrival = STALL_SHORT / 16 + 0.2
    long = request_of(workload(1, STALL_LONG, 128, seed + 3)[0]["prompt"], 128, long_arrival, STALL_SHORT)
    metrics = asyncio.run(drive(server.base, shorts + [long]))
    short_metrics = [m for m in metrics if m["id"] < STALL_SHORT]
    gaps = [b - a for m in short_metrics for a, b in zip(m["token_times"], m["token_times"][1:])]
    decoding = sum(m["token_times"][0] < long_arrival < m["token_times"][-1] for m in short_metrics)
    long_m = next(m for m in metrics if m["id"] == STALL_SHORT)
    return {"long_prompt_tokens": STALL_LONG, "decoding_at_arrival": decoding,
            "long_ttft_s": long_m["ttft_s"], "gap_s_p50": bc.percentile(gaps, 50),
            "gap_s_p99": bc.percentile(gaps, 99), "gap_s_max": max(gaps), "requests": slim(metrics)}


def test_memory(server, seed):
    warm(server.base, seed + 1)
    peak, samples, done = 0.0, [], False

    async def poll():
        nonlocal peak
        loop = asyncio.get_running_loop()
        while not done:
            running, _ = await loop.run_in_executor(None, running_and_preempted, server.system, server.base)
            peak = max(peak, running)
            samples.append(running)
            await asyncio.sleep(0.1)

    async def both():
        nonlocal done
        _, before = running_and_preempted(server.system, server.base)
        poller = asyncio.create_task(poll())
        metrics = await drive(server.base, workload(48 if QUICK else 192, 1536, 256, seed))
        done = True
        await poller
        _, after = running_and_preempted(server.system, server.base)
        return metrics, after - before

    metrics, preemptions = asyncio.run(both())
    s = summary_of(metrics)
    s.update(peak_running=peak, preemptions=preemptions, max_seqs=MEMORY_MAX_SEQS, share=SHARE,
             prompt_tokens_each=1536, output_tokens_each=256)
    return s


PLAN = {"default": ((1, test_throughput), (2, test_load), (3, test_long_prompt), (4, test_prefix),
                    (8, test_chat)),
        "nocache": ((4, test_prefix),),
        "budget": ((5, test_stall),),
        "memory": ((6, test_memory),),
        "whole": ((1, test_throughput), (2, test_load), (3, test_long_prompt), (5, test_stall))}
ENGINE_ONLY = ("whole",)


def suffix(test, cfg):
    return cfg if test == 4 or cfg in ENGINE_ONLY else ""


def raw_path(out, system, test, run, cfg=""):
    return out / "raw" / f"{system}_t{test}{'_' + cfg if cfg else ''}_r{run}.json"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def run_config(args, system, cfg, run):
    tests = [(t, fn) for t, fn in PLAN[cfg] if t in args.tests]
    startup = cfg == "default" and 7 in args.tests
    paths = {t: raw_path(args.out_dir, system, t, run, suffix(t, cfg)) for t, _ in tests}
    todo = [(t, fn) for t, fn in tests if not (args.resume and paths[t].exists())]
    s_path = raw_path(args.out_dir, system, 7, run)
    if not todo and not (startup and not (args.resume and s_path.exists())):
        return
    log = args.out_dir / "logs" / f"{system}_{cfg}_r{run}.log"
    print(f"[{time.strftime('%H:%M:%S')}] run {run} {system} {cfg}: tests {[t for t, _ in todo]}", flush=True)
    try:
        with Server(system, cfg, args, log) as server:
            print(f"  ready in {server.startup['ready_s']:.1f} s, {server.startup}", flush=True)
            meta = {"system": system, "config": cfg, "run": run, "startup": server.startup,
                    "command": server_command(system, cfg, args)}
            if startup:
                save(s_path, {**meta, "test": 7})
            for t, fn in todo:
                seed = 1000 * run + 10 * t
                begin = time.perf_counter()
                try:
                    result = fn(server, seed)
                    save(paths[t], {**meta, "test": t, "seed": seed, "result": result})
                    print(f"  test {t} done in {time.perf_counter() - begin:.0f} s", flush=True)
                except Exception as e:  # noqa: BLE001
                    save(paths[t].with_suffix(".error.json"), {**meta, "test": t, "error": repr(e)})
                    print(f"  test {t} FAILED: {e!r}", flush=True)
    except Exception as e:  # noqa: BLE001
        save(args.out_dir / "raw" / f"{system}_{cfg}_r{run}.error.json", {"error": repr(e)})
        print(f"  {system} {cfg} FAILED to serve: {e!r}", flush=True)


def versions(args):
    def ask(python, code):
        try:
            return subprocess.run([str(python), "-c", code], capture_output=True, text=True,
                                  timeout=120).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return ""
    meta = "from importlib.metadata import version as v; print(v('{0}'), v('torch'))"
    power = subprocess.run(["powercfg.exe", "/getactivescheme"], capture_output=True, text=True).stdout
    return {
        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                 cwd=args.repo).stdout.strip(),
        "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                               "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(),
        "vllm": ask(args.vllm.parent / "python", meta.format("vllm")),
        "sglang": ask(args.sglang_python, meta.format("sglang")),
        "power_scheme": (re.search(r"\(([^)]+)\)\s*$", power.strip()) or [None, power.strip()])[1],
        "runs": args.runs, "share": SHARE, "max_seqs": MAX_SEQS, "budget": BUDGET,
    }


def cmd_run(args):
    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = versions(args)
    print(json.dumps(env), flush=True)
    if env["power_scheme"] != "Balanced" and not args.quick:
        print(f"warning: power scheme is {env['power_scheme']}, not Balanced", flush=True)
    save(args.out_dir / "environment.json", env)
    configs = [c for c in PLAN if any(t in args.tests for t, _ in PLAN[c]) or (c == "default" and 7 in args.tests)]
    if args.prewarm:
        for system in args.systems:
            for cfg in configs:
                if cfg in ENGINE_ONLY and system != "engine":
                    continue
                print(f"prewarm {system} {cfg}", flush=True)
                try:
                    with Server(system, cfg, args, args.out_dir / "logs" / f"{system}_{cfg}_prewarm.log"):
                        pass
                except Exception as e:  # noqa: BLE001
                    print(f"  prewarm failed: {e!r}", flush=True)
    for run in range(1, args.runs + 1):
        order = list(args.systems[(run - 1) % len(args.systems):]) + list(args.systems[:(run - 1) % len(args.systems)])
        for system in order:
            for cfg in configs:
                if cfg in ENGINE_ONLY and system != "engine":
                    continue
                run_config(args, system, cfg, run)
    print("done", flush=True)


def load_raw(out):
    data = {}
    for path in sorted((out / "raw").glob("*.json")):
        if path.name.endswith(".error.json"):
            continue
        d = json.loads(path.read_text())
        data.setdefault((d["system"], d["test"], suffix(d["test"], d["config"])), []).append(d)
    return data


def med(values):
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not values:
        return None
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "runs": len(values)}


def usd_per_mtok(usd_per_hour, tokens_per_s):
    return usd_per_hour / (tokens_per_s * 3600) * 1e6


def business(rates, gpu_hour, kwh):
    ok = [q for q, c in rates.items() if c["attainment"] and c["attainment"]["median"] >= TARGET_ATTAINMENT]
    if not ok:
        return None
    best = max(ok, key=lambda q: rates[q]["output_throughput"]["median"])
    tokens = rates[best]["output_throughput"]["median"]
    watts = rates[best]["gpu_power_w"]
    return {"rate": best, "output_throughput": rates[best]["output_throughput"], "gpu_power_w": watts,
            "usd_per_mtok": usd_per_mtok(gpu_hour, tokens),
            "electricity_usd_per_mtok": usd_per_mtok(watts["median"] / 1e3 * kwh, tokens) if watts else None}


def aggregate(out, gpu_hour=GPU_HOUR_USD, kwh=KWH_USD):
    raw = load_raw(out)
    s = {"environment": json.loads((out / "environment.json").read_text()), "systems": list(SYSTEMS),
         "slo": {"ttft_ms": SLO_TTFT_MS, "tpot_ms": SLO_TPOT_MS, "loose_tpot_ms": LOOSE_TPOT_MS,
                 "target_attainment": TARGET_ATTAINMENT},
         "price": {"gpu_hour_usd": gpu_hour, "kwh_usd": kwh}}

    def runs(system, test, cfg=""):
        return raw.get((system, test, cfg), [])

    s["t1"] = {sy: {str(c): {k: med([r["result"][str(c)][k] for r in runs(sy, 1)])
                             for k in ("output_throughput", "tpot_s_p50", "ttft_s_p50")}
                    for c in CONCURRENCY} for sy in SYSTEMS}
    s["t2"] = {sy: {str(q): {k: med([r["result"][str(q)][k] for r in runs(sy, 2)])
                             for k in ("output_throughput", "ttft_s_p50", "ttft_s_p99", "tpot_s_p50",
                                       "tpot_s_p99", "goodput", "attainment", "preemptions")}
                    for q in RATES} for sy in SYSTEMS}
    s["t3"] = {sy: med([r["result"]["ttft_s_median"] for r in runs(sy, 3)]) for sy in SYSTEMS}
    s["t4"] = {sy: {cfg: {k: med([r["result"][k] for r in runs(sy, 4, cfg)])
                          for k in ("ttft_s_p50", "first_ttft_s", "later_ttft_s_p50")}
                    for cfg in ("default", "nocache")} for sy in SYSTEMS}
    s["t5"] = {sy: {k: med([r["result"][k] for r in runs(sy, 5)])
                    for k in ("long_ttft_s", "gap_s_p50", "gap_s_p99", "gap_s_max", "decoding_at_arrival")}
               for sy in SYSTEMS}
    s["t6"] = {sy: {k: med([r["result"][k] for r in runs(sy, 6)] if k != "kv_tokens" else
                           [r["startup"].get("kv_tokens") for r in runs(sy, 6)])
                    for k in ("peak_running", "preemptions", "output_throughput", "wall_s", "kv_tokens")}
               for sy in SYSTEMS}
    for sy in SYSTEMS:
        s["t6"][sy]["footprint_mib"] = med([r["startup"].get("footprint_mib") for r in runs(sy, 6)])
    s["t7"] = {sy: {k: med([r["startup"].get(k) for r in runs(sy, 7)])
                    for k in ("ready_s", "health_s", "load_s", "graphs_s", "footprint_mib", "kv_tokens")}
               for sy in SYSTEMS}
    s["t8"] = {sy: {str(q): {k: med([r["result"][str(q)][k] for r in runs(sy, 8)])
                             for k in ("output_throughput", "prompt_tokens", "output_tokens", "ttft_s_p50", "ttft_s_p99",
                                       "tpot_s_p50", "tpot_s_p99", "attainment", "attainment_loose", "goodput",
                                       "preemptions", "gpu_power_w")}
                    for q in CHAT_RATES} for sy in SYSTEMS}
    s["business"] = {sy: business(s["t8"][sy], gpu_hour, kwh) for sy in SYSTEMS}
    s["prefill"] = {}
    for name, cfg in (("whole", "whole"), ("chunked", "")):
        load = {str(q): {k: med([r["result"][str(q)][k] for r in runs("engine", 2, cfg)])
                         for k in ("output_throughput", "ttft_s_p50", "ttft_s_p99", "tpot_s_p50", "tpot_s_p99", "goodput")}
                for q in RATES}
        s["prefill"][name] = {
            "t1": {str(c): {"output_throughput": med([r["result"][str(c)]["output_throughput"] for r in runs("engine", 1, cfg)])}
                   for c in CONCURRENCY},
            "t2": load,
            "t3": med([r["result"]["ttft_s_median"] for r in runs("engine", 3, cfg)]),
            "t5": {k: med([r["result"][k] for r in runs("engine", 5, cfg)]) for k in ("long_ttft_s", "gap_s_p50", "gap_s_p99", "gap_s_max")},
        }
    s["attention"] = {sy: next((r["startup"].get("attention") for r in runs(sy, 7) if r["startup"].get("attention")), None)
                      for sy in SYSTEMS}
    return s


LABEL = {"engine": "engine", "vllm": "vLLM", "sglang": "SGLang"}


def fmt(cell, scale=1.0, digits=1, spread=True):
    if not cell:
        return "n/a"
    m = cell["median"] * scale
    text = f"{m:,.{digits}f}"
    if spread and cell["runs"] > 1 and cell["max"] != cell["min"]:
        text += f" ({cell['min'] * scale:,.{digits}f} to {cell['max'] * scale:,.{digits}f})"
    return text


def tables(s):
    t = {}
    rows = ["| system | " + " | ".join(f"conc. {c} tok/s" for c in CONCURRENCY) + " | TPOT p50 ms at 16 |",
            "|---|" + "---|" * (len(CONCURRENCY) + 1)]
    for sy in SYSTEMS:
        rows.append(f"| {LABEL[sy]} | " + " | ".join(fmt(s["t1"][sy][str(c)]["output_throughput"]) for c in CONCURRENCY)
                    + f" | {fmt(s['t1'][sy]['16']['tpot_s_p50'], 1e3, 2, False)} |")
    t["t1"] = rows
    rows = ["| system | req/s | output tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | SLO met | goodput req/s | preemptions |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for q in RATES:
        for sy in SYSTEMS:
            c = s["t2"][sy][str(q)]
            rows.append(f"| {LABEL[sy]} | {q} | {fmt(c['output_throughput'], spread=False)} | "
                        f"{fmt(c['ttft_s_p50'], 1e3, 0, False)} | {fmt(c['ttft_s_p99'], 1e3, 0, False)} | "
                        f"{fmt(c['tpot_s_p50'], 1e3, 1, False)} | {fmt(c['tpot_s_p99'], 1e3, 1, False)} | "
                        f"{fmt(c['attainment'], 100, 0, False)}% | {fmt(c['goodput'], 1, 2)} | "
                        f"{fmt(c['preemptions'], 1, 0, False)} |")
    t["t2"] = rows
    t["t3"] = ["| system | TTFT ms, 2,040-token prompt |", "|---|---|"] + [
        f"| {LABEL[sy]} | {fmt(s['t3'][sy], 1e3)} |" for sy in SYSTEMS]
    rows = ["| system | cache off: TTFT p50 ms | cache on: TTFT p50 ms | cache on: first request ms | cache on: later requests p50 ms |",
            "|---|---|---|---|---|"]
    for sy in SYSTEMS:
        on, off = s["t4"][sy]["default"], s["t4"][sy]["nocache"]
        rows.append(f"| {LABEL[sy]} | {fmt(off['ttft_s_p50'], 1e3)} | {fmt(on['ttft_s_p50'], 1e3)} | "
                    f"{fmt(on['first_ttft_s'], 1e3, 0, False)} | {fmt(on['later_ttft_s_p50'], 1e3, 1, False)} |")
    t["t4"] = rows
    rows = ["| system | decoding when it arrives | long prompt TTFT ms | gap p50 ms | gap p99 ms | largest gap ms |",
            "|---|---|---|---|---|---|"]
    for sy in SYSTEMS:
        c = s["t5"][sy]
        rows.append(f"| {LABEL[sy]} | {fmt(c['decoding_at_arrival'], 1, 0, False)} | {fmt(c['long_ttft_s'], 1e3, 0)} | "
                    f"{fmt(c['gap_s_p50'], 1e3, 1, False)} | {fmt(c['gap_s_p99'], 1e3, 1)} | {fmt(c['gap_s_max'], 1e3, 0)} |")
    t["t5"] = rows
    rows = ["| system | KV cache tokens | measured VRAM GiB | peak running requests | preemptions | output tok/s |",
            "|---|---|---|---|---|---|"]
    for sy in SYSTEMS:
        c = s["t6"][sy]
        rows.append(f"| {LABEL[sy]} | {fmt(c['kv_tokens'], 1, 0, False)} | {fmt(c['footprint_mib'], 1 / 1024, 2, False)} | "
                    f"{fmt(c['peak_running'], 1, 0)} | {fmt(c['preemptions'], 1, 0)} | {fmt(c['output_throughput'], 1, 0, False)} |")
    t["t6"] = rows
    rows = ["| system | ready s | weights s | graphs and compile s | VRAM GiB |", "|---|---|---|---|---|"]
    for sy in SYSTEMS:
        c = s["t7"][sy]
        rows.append(f"| {LABEL[sy]} | {fmt(c['ready_s'])} | {fmt(c['load_s'], 1, 1, False)} | "
                    f"{fmt(c['graphs_s'], 1, 1, False)} | {fmt(c['footprint_mib'], 1 / 1024, 2, False)} |")
    t["t7"] = rows
    rows = ["| system | req/s | output tok/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | "
            f"SLO met | met at {LOOSE_TPOT_MS:.0f} ms | goodput req/s | GPU W |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for q in CHAT_RATES:
        for sy in SYSTEMS:
            c = s["t8"][sy][str(q)]
            rows.append(f"| {LABEL[sy]} | {q} | {fmt(c['output_throughput'], 1, 0, False)} | "
                        f"{fmt(c['ttft_s_p50'], 1e3, 0, False)} | {fmt(c['ttft_s_p99'], 1e3, 0, False)} | "
                        f"{fmt(c['tpot_s_p50'], 1e3, 1, False)} | {fmt(c['tpot_s_p99'], 1e3, 1, False)} | "
                        f"{fmt(c['attainment'], 100, 0)}% | {fmt(c['attainment_loose'], 100, 0, False)}% | "
                        f"{fmt(c['goodput'], 1, 2)} | {fmt(c['gpu_power_w'], 1, 0, False)} |")
    t["t8"] = rows
    rows = ["| system | highest rate inside the target | output tok/s per GPU | $ per 1M output tokens, rented GPU | "
            "$ per 1M output tokens, electricity only |", "|---|---|---|---|---|"]
    for sy in SYSTEMS:
        b = s["business"][sy]
        if b is None:
            rows.append(f"| {LABEL[sy]} | none | n/a | n/a | n/a |")
            continue
        power = "n/a" if b["electricity_usd_per_mtok"] is None else f"{b['electricity_usd_per_mtok']:.4f}"
        rows.append(f"| {LABEL[sy]} | {b['rate']} req/s | {fmt(b['output_throughput'], 1, 0)} | "
                    f"{b['usd_per_mtok']:.4f} | {power} |")
    t["business"] = rows
    whole, chunked = s["prefill"]["whole"], s["prefill"]["chunked"]
    rows = ["| engine | whole prompts (`--token-budget 0`) | chunked, the default (512) |", "|---|---|---|"]
    lines = [(f"output tok/s, {c} in flight", lambda p, c=c: fmt(p["t1"][str(c)]["output_throughput"])) for c in CONCURRENCY]
    for q in RATES:
        lines += [(f"{label} at {q} req/s", lambda p, q=q, k=k, scale=scale, digits=digits: fmt(p["t2"][str(q)][k], scale, digits))
                  for label, k, scale, digits in (("TTFT p50 ms", "ttft_s_p50", 1e3, 0), ("TTFT p99 ms", "ttft_s_p99", 1e3, 0),
                                                  ("TPOT p50 ms", "tpot_s_p50", 1e3, 1), ("TPOT p99 ms", "tpot_s_p99", 1e3, 1))]
    lines += [("TTFT ms, 2,040-token prompt alone", lambda p: fmt(p["t3"], 1e3)),
              ("long prompt TTFT ms, mid-answer", lambda p: fmt(p["t5"]["long_ttft_s"], 1e3, 0)),
              ("gap p99 ms, mid-answer", lambda p: fmt(p["t5"]["gap_s_p99"], 1e3)),
              ("largest gap ms, mid-answer", lambda p: fmt(p["t5"]["gap_s_max"], 1e3, 0))]
    rows += [f"| {label} | {cell(whole)} | {cell(chunked)} |" for label, cell in lines]
    t["prefill"] = rows
    return {k: "\n".join(v) for k, v in t.items()}


def fill(doc, tabs, env):
    text = doc.read_text()
    stamp = (f"Measured {env['date']} at commit {env['commit']} on {env['gpu']}, Windows power plan "
             f"{env['power_scheme']}; vLLM {env['vllm']}, SGLang {env['sglang']}; median of {env['runs']} runs "
             "(min to max in brackets).")
    for key, table in tabs.items():
        pattern = re.compile(rf"(<!-- auto:compare-{key} -->\n).*?(\n<!-- /auto:compare-{key} -->)", re.S)
        if not pattern.search(text):
            raise ValueError(f"{doc}: no auto:compare-{key} block")
        text = pattern.sub(lambda m: m.group(1) + stamp + "\n\n" + table + m.group(2), text)
    doc.write_text(text)


def cmd_report(args):
    s = aggregate(args.out_dir, args.gpu_hour, args.kwh)
    save(args.out_dir / "summary.json", s)
    tabs = tables(s)
    fill(args.doc, tabs, s["environment"])
    print("\n\n".join(tabs.values()))


def self_check():
    log = "x with 7919 KV blocks\nloaded weights in 1.25 s\ncaptured CUDA Graphs for 12 batch sizes in 0.80 s"
    assert parse_log("engine", log) == {"kv_tokens": 126704.0, "load_s": 1.25, "graphs_s": 0.8}
    log = ("max_total_num_tokens=127678, chunked\nEngine startup timings (s): load_weight=6.80, "
           "kv_cache_allocation=0.89, cuda_graph={prefill=117.07, decode=2.81, target_verify=0.00}")
    p = parse_log("sglang", log)
    assert p["kv_tokens"] == 127678 and p["load_s"] == 6.8 and abs(p["graphs_s"] - 119.88) < 1e-9
    log = ("Model loading took 2.05 GiB memory and 9.018064 seconds\n[backbone] torch.compile took 22.53 s in total\n"
           "Graph capturing finished in 3 secs, took 0.10 GiB\nGPU KV cache size: 150,208 tokens, Maximum")
    p = parse_log("vllm", log)
    assert p["kv_tokens"] == 150208 and p["load_s"] == 9.018064 and p["graphs_s"] == 25.53, p
    assert fmt({"median": 0.0123, "min": 0.012, "max": 0.013, "runs": 3}, 1e3) == "12.3 (12.0 to 13.0)"
    cell = {"median": 1000.0, "min": 990.0, "max": 1010.0, "runs": 3}
    rates = {q: {"attainment": {"median": a}, "output_throughput": {**cell, "median": t}, "gpu_power_w": {"median": 50.0}}
             for q, a, t in (("4", 1.0, 500.0), ("8", 0.9, 1000.0), ("16", 0.4, 2000.0))}
    b = business(rates, 0.36, 0.2)
    assert b["rate"] == "8" and abs(b["usd_per_mtok"] - 0.1) < 1e-9 and abs(b["electricity_usd_per_mtok"] - 1 / 360) < 1e-9, b
    assert business({"16": rates["16"]}, 0.36, 0.2) is None
    print("self-check ok")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the eight-test comparison of the engine, vLLM and SGLang "
                                             "(docs/comparison.md) and report it.")
    ap.add_argument("command", choices=["run", "report", "self-check"])
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--tests", default=",".join(map(str, TESTS)))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--no-prewarm", dest="prewarm", action="store_false")
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--quick", action="store_true", help="smoke run: fewer requests and points, no power check, writes build/compare-quick")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--engine", type=Path, default=Path("build/release/bin/engine"))
    ap.add_argument("--model", type=Path, default=Path("models/tinyllama"))
    ap.add_argument("--vllm", type=Path, default=HOME / ".venvs/llmie-vllm/bin/vllm")
    ap.add_argument("--sglang-python", type=Path, default=HOME / ".venvs/llmie-sglang/bin/python")
    ap.add_argument("--out-dir", type=Path, default=Path("results/compare"))
    ap.add_argument("--chat-data", type=Path, default=HOME / ".cache/llmie-data/sharegpt.json",
                    help="the ShareGPT file of test 8, downloaded here (673 MB) when missing")
    ap.add_argument("--gpu-hour", type=float, default=GPU_HOUR_USD, help="report: USD per GPU hour")
    ap.add_argument("--kwh", type=float, default=KWH_USD, help="report: USD per kWh of electricity")
    ap.add_argument("--doc", type=Path, default=Path("docs/comparison.md"))
    args = ap.parse_args(argv)
    args.systems = [s for s in args.systems.split(",") if s]
    args.tests = [int(t) for t in args.tests.split(",") if t]
    if args.quick:
        global QUICK, CONCURRENCY, RATES, CHAT_RATES
        QUICK, CONCURRENCY, RATES, CHAT_RATES = True, (1, 16), (4,), (2, 8)
        if args.out_dir == Path("results/compare"):
            args.out_dir = Path("build/compare-quick")
    if args.command == "self-check":
        self_check()
    elif args.command == "run":
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        cmd_run(args)
    else:
        cmd_report(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
