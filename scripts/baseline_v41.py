#!/usr/bin/env python3
import argparse
import json
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

SERVER_ARGS = ["--fit", "off", "-ngl", "all", "--cpu-moe", "-ub", "512", "-b", "512", "--moe-cache-mib", "1024"]
LEDGER = " ".join(f"On day {d} the harbour master logged {(d * 37) % 101} ships and {(d * 53) % 89} crates of tea."
                  for d in range(1, 61))
PROMPTS = [
    {"name": "arithmetic", "thinking": False, "text": "What is 12*12? Answer with the number only."},
    {"name": "explain", "thinking": False, "text": "Explain in three sentences why the sky is blue."},
    {"name": "code", "thinking": True, "text": "Write a C++ function that reverses a singly linked list."},
    {"name": "recall", "thinking": False,
     "text": f"{' '.join(LEDGER.split(' ')[:240])}\n\nHow many ships were logged on day 7? Answer with the number only."},
    {"name": "long-recall", "thinking": False,
     "text": f"{LEDGER}\n\nHow many crates of tea were logged on day 3? Answer with the number only."},
]


def now():
    return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)


def parse_event(line):
    line = line.decode().strip()
    if not line.startswith("data: ") or line == "data: [DONE]":
        return None
    event = json.loads(line[len("data: "):])
    if "error" in event:
        raise RuntimeError(f"llama-server: {event['error']}")
    return event


def memory_mib(status):
    fields = dict(re.findall(r"^(RssAnon|RssFile):\s+(\d+) kB", status, re.M))
    return {name: int(kb) / 1024 for name, kb in fields.items()}


def read_bytes(io):
    return int(re.search(r"^read_bytes: (\d+)", io, re.M).group(1))


def gpu_mib():
    done = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                          check=True, capture_output=True, text=True)
    return float(done.stdout.split()[0])


class PeakMemory:
    def __init__(self, pid):
        self.pid = pid
        self.peaks = {"RssAnon": 0.0, "RssFile": 0.0, "gpu": 0.0}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def watch(self):
        while not self.stop.wait(2.0):
            try:
                sample = memory_mib(Path(f"/proc/{self.pid}/status").read_text())
            except OSError:
                return
            sample["gpu"] = gpu_mib()
            for name, value in sample.items():
                self.peaks[name] = max(self.peaks[name], value)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def post(url, payload, timeout):
    request = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=timeout)


def wait_until_ready(base, process, timeout):
    deadline = now() + timeout
    while now() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with {process.returncode}, see its log")
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=5):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(1.0)
    raise TimeoutError("llama-server did not become ready")


def run_prompt(base, pid, prompt, output_len, timeout):
    messages = [{"role": "user", "content": prompt["text"]}]
    template = {"messages": messages, "chat_template_kwargs": {"enable_thinking": prompt["thinking"]}}
    with post(f"{base}/apply-template", template, timeout) as r:
        text = json.load(r)["prompt"]
    with post(f"{base}/tokenize", {"content": text, "parse_special": True, "add_special": False}, timeout) as r:
        prompt_ids = json.load(r)["tokens"]

    payload = {"prompt": prompt_ids, "n_predict": output_len, "temperature": 0.0, "top_k": 1,
               "cache_prompt": False, "return_tokens": True, "stream": True}
    disk = read_bytes(Path(f"/proc/{pid}/io").read_text())
    ids, answer, times, last = [], "", [], {}
    start = now()
    with post(f"{base}/completion", payload, timeout) as r:
        for line in r:
            event = parse_event(line)
            if event is None:
                continue
            if event.get("tokens"):
                times.append(now() - start)
                ids += event["tokens"]
            answer += event.get("content", "")
            last = event
    disk = read_bytes(Path(f"/proc/{pid}/io").read_text()) - disk
    if not last.get("stop") or len(ids) < 1:
        raise RuntimeError(f"the reply to '{prompt['name']}' ended early")
    decode = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else None
    return {
        "name": prompt["name"],
        "thinking": prompt["thinking"],
        "user": prompt["text"],
        "prompt": text,
        "prompt_ids": prompt_ids,
        "output_ids": ids,
        "output": answer,
        "stop_type": last.get("stop_type"),
        "ttft_s": times[0],
        "decode_tokens_per_s": decode,
        "read_gib": disk / 2**30,
        "server_timings": last.get("timings"),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run llama.cpp's server on DeepSeek-V4.1-Flash: greedy token ids for a few fixed prompts, with the "
        "time to the first token, decode speed, disk reads and peak memory. Text only, no draft model."
    )
    parser.add_argument("--server", type=Path,
                        default=Path.home() / ".cache/llmie/llama.cpp-v41/build/bin/llama-server")
    parser.add_argument("--model", type=Path, required=True, help="first file of the split GGUF")
    parser.add_argument("--out", type=Path, required=True, help="output JSON file")
    parser.add_argument("--log", type=Path, default=Path("/tmp/baseline_v41_server.log"))
    parser.add_argument("--output-len", type=int, default=48)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--timeout", type=float, default=3600.0, help="seconds to wait for a load or one reply")
    parser.add_argument("--prompts", nargs="*", choices=[p["name"] for p in PROMPTS], help="run only these")
    parser.add_argument("server_args", nargs="*", metavar="-- SERVER_ARG",
                        help=f"arguments for llama-server, default {' '.join(SERVER_ARGS)}")
    args = parser.parse_args()

    extra = args.server_args or SERVER_ARGS
    command = [str(args.server), "-m", str(args.model), "-c", str(args.context), "--parallel", "1",
               "--no-warmup", "--cache-ram", "0", "--host", "127.0.0.1", "--port", str(args.port), *extra]
    version = subprocess.run([str(args.server), "--version"], check=True, capture_output=True, text=True)
    result = {"version": (version.stdout + version.stderr).strip(), "command": command[1:],
              "gpu_mib_before": gpu_mib(), "replies": []}
    base = f"http://127.0.0.1:{args.port}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.log, "w") as log:
        start = now()
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            with PeakMemory(process.pid) as memory:
                wait_until_ready(base, process, args.timeout)
                result["load_s"] = now() - start
                for prompt in PROMPTS:
                    if args.prompts and prompt["name"] not in args.prompts:
                        continue
                    reply = run_prompt(base, process.pid, prompt, args.output_len, args.timeout)
                    result["replies"].append(reply)
                    result["peak_mib"] = dict(memory.peaks)
                    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
                    print(f"{reply['name']}: {len(reply['prompt_ids'])} prompt tokens, first token after "
                          f"{reply['ttft_s']:.1f} s, {reply['decode_tokens_per_s'] or 0:.2f} tokens/s, "
                          f"{reply['read_gib']:.0f} GiB read: {reply['output'][:100]!r}", flush=True)
        finally:
            process.terminate()
            process.wait(timeout=120)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
