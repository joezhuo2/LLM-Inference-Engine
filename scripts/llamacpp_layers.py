#!/usr/bin/env python3
import argparse
import json
import subprocess
from pathlib import Path

from safetensors import safe_open

SOURCE = Path(__file__).with_suffix(".cpp")
LAYERS = ["embd", "l_out", "result_norm", "result_output"]


def build(llama_cpp: Path) -> Path:
    tool = llama_cpp / "build/bin/llamacpp_layers"
    if not tool.exists() or tool.stat().st_mtime < SOURCE.stat().st_mtime:
        libs = llama_cpp / "build/bin"
        subprocess.run(
            ["g++", "-std=c++20", "-O2", f"-I{llama_cpp}/include", f"-I{llama_cpp}/ggml/include", str(SOURCE),
             f"-L{libs}", f"-Wl,-rpath,{libs}", "-lllama", "-lggml", "-lggml-base", "-o", str(tool)],
            check=True,
        )
    return tool


def traced_ids(reference: Path) -> list[int]:
    prompts = json.loads((reference / "manifest.json").read_text())["prompts"]
    file = next(p["file"] for p in prompts if p["trace"])
    with safe_open(reference / file, "numpy") as f:
        return f.get_tensor("input_ids").tolist()


def main():
    p = argparse.ArgumentParser(
        description="Run a GGUF model once in llama.cpp, on the CPU by default, and save the named tensors of every layer: the "
        "golden for the layer-by-layer tests."
    )
    p.add_argument("--model", type=Path, required=True, help="GGUF file, or the first file of a split")
    p.add_argument("--out", type=Path, required=True, help="output safetensors file")
    p.add_argument("--llama-cpp", type=Path, default=Path.home() / ".cache/llmie/llama.cpp-v41")
    p.add_argument("--names", nargs="+", default=LAYERS, help="llama.cpp's graph names, without the layer number")
    p.add_argument("--gpu", action="store_true", help="run on the GPU with the experts mapped on the CPU, for a model "
                   "larger than memory; without a GPU layer llama.cpp reads the whole file first")
    ids = p.add_mutually_exclusive_group(required=True)
    ids.add_argument("--ids", type=int, nargs="+")
    ids.add_argument("--reference", type=Path, help="take the traced prompt of a dump_reference.py directory")
    args = p.parse_args()

    tokens = args.ids or traced_ids(args.reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [build(args.llama_cpp), *["--gpu"] * args.gpu, args.model, args.out, *args.names],
        input=" ".join(map(str, tokens)), text=True, check=True,
    )


if __name__ == "__main__":
    main()
