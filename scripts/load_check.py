#!/usr/bin/env python3
import argparse
import copy
import json
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare as cp  # noqa: E402

RATES = (2.0, 4.0, 6.0, 8.0)
SECONDS = 45
WARM_RATE, WARM_SECONDS = 4.0, 30
SEED = 274
COLUMNS = (("inside the target", "attainment", 100, 0, "%"), ("TTFT p50 ms", "ttft_s_p50", 1e3, 0, ""),
           ("TTFT p99 ms", "ttft_s_p99", 1e3, 0, ""), ("TPOT p50 ms", "tpot_s_p50", 1e3, 1, ""),
           ("TPOT p99 ms", "tpot_s_p99", 1e3, 1, ""), ("output tok/s", "output_throughput", 1, 0, ""),
           ("GPU W", "gpu_power_w", 1, 0, ""))


def parse_target(text):
    name, separator, path = text.partition("=")
    if not separator:
        if name not in ("vllm", "sglang"):
            raise argparse.ArgumentTypeError(f"{text}: expected NAME=ENGINE_BINARY, vllm or sglang")
        return {"name": name, "system": name, "engine": None}
    if not name or not Path(path).is_file():
        raise argparse.ArgumentTypeError(f"{text}: no engine binary at '{path}'")
    return {"name": name, "system": "engine", "engine": Path(path).resolve()}


def schedule(targets, rates):
    return [(rate, t) for i, rate in enumerate(rates) for t in (targets if i % 2 == 0 else targets[::-1])]


def limit_of(results, name):
    limit = None
    for rate in sorted(results, key=float):
        if results[rate][name]["attainment"] < cp.TARGET_ATTAINMENT:
            break
        limit = rate
    return limit


def cell(values, scale, digits, unit):
    shown = [f"{v * scale:,.{digits}f}{unit}" if v is not None else "n/a" for v in values]
    text = " → ".join(shown)
    if len(values) == 2 and None not in values and values[0] and unit != "%":
        text += f" ({100 * (values[1] / values[0] - 1):+.0f}%)"
    return text


def table(results, names):
    lines = ["| req/s | " + " | ".join(c[0] for c in COLUMNS) + " |", "|" + "---|" * (len(COLUMNS) + 1)]
    for rate in sorted(results, key=float):
        cells = [cell([results[rate][n][key] for n in names], scale, digits, unit)
                 for _, key, scale, digits, unit in COLUMNS]
        lines.append(f"| {rate} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report(data):
    names, results = data["targets"], data["results"]
    print(f"\nShareGPT for {data['seconds']} s per rate, {' → '.join(names)}, {data['environment']['date']}, "
          f"target: first token within {cp.SLO_TTFT_MS:.0f} ms and {cp.SLO_TPOT_MS:.0f} ms per token\n")
    print(table(results, names))
    for name in names:
        limit = limit_of(results, name)
        held = f"holds {limit} req/s" if limit else "holds none of these rates"
        print(f"\n{name} {held} with {cp.TARGET_ATTAINMENT:.0%} of requests inside the target")


def run(args):
    args.runs = 1
    data = {"targets": [t["name"] for t in args.targets], "seconds": args.seconds, "seed": SEED,
            "environment": cp.versions(args), "commands": {}, "results": {}}
    server, current, begin = None, None, cp.now()
    try:
        for i, (rate, target) in enumerate(schedule(args.targets, args.rates)):
            if target is not current:
                if server:
                    server.__exit__()
                    server = None
                target_args = copy.copy(args)
                target_args.engine = target["engine"]
                data["commands"][target["name"]] = cp.server_command(target["system"], "default", target_args)
                log = args.out.with_suffix("") / f"{target['name']}.log"
                server, current = cp.Server(target["system"], "default", target_args, log).__enter__(), target
            if i == 0:
                cp.chat_rate(server, WARM_RATE, int(WARM_RATE * WARM_SECONDS), SEED - 1, SEED - 2)
            seed = SEED * 1000 + round(rate * 10)
            result = cp.chat_rate(server, rate, max(1, round(rate * args.seconds)), seed, seed + 500_000)
            data["results"].setdefault(f"{rate:g}", {})[target["name"]] = result
            print(f"[{cp.now() - begin:4.0f} s] {target['name']} at {rate:g} req/s: "
                  f"{result['attainment']:.0%} inside the target", flush=True)
            cp.save(args.out, data)
    finally:
        if server:
            server.__exit__()
    data["minutes"] = (cp.now() - begin) / 60
    cp.save(args.out, data)
    report(data)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Replay ShareGPT at a few request rates against one or more servers, "
                                             "in turn, and print a before/after table.")
    ap.add_argument("targets", nargs="+", type=parse_target, metavar="NAME=ENGINE|vllm|sglang")
    ap.add_argument("--rates", default=",".join(f"{r:g}" for r in RATES))
    ap.add_argument("--seconds", type=int, default=SECONDS, help="length of the arrivals at each rate")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--model", type=Path, default=Path("models/tinyllama"))
    ap.add_argument("--vllm", type=Path, default=cp.HOME / ".venvs/llmie-vllm/bin/vllm")
    ap.add_argument("--sglang-python", type=Path, default=cp.HOME / ".venvs/llmie-sglang/bin/python")
    ap.add_argument("--chat-data", type=Path, default=cp.HOME / ".cache/llmie-data/sharegpt.json")
    ap.add_argument("--out", type=Path, default=Path(f"build/load-check/{time.strftime('%Y%m%d-%H%M%S')}.json"))
    args = ap.parse_args(argv)
    args.model = args.model.resolve()
    args.rates = sorted({float(r) for r in args.rates.split(",") if r})
    if not args.rates or args.rates[0] <= 0 or args.seconds <= 0:
        ap.error("--rates and --seconds must be positive")
    names = [t["name"] for t in args.targets]
    if len(set(names)) != len(names):
        ap.error("every target needs its own name")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
