#!/usr/bin/env python3
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

SHAPE = {
    "hidden_size": 64,
    "intermediate_size": 48,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "num_experts": 10,
    "num_experts_per_tok": 3,
    "max_position_embeddings": 2048,
}


def tensors(config: dict, seed: int) -> dict[str, torch.Tensor]:
    rng = torch.Generator().manual_seed(seed)
    d, ff, vocab = config["hidden_size"], config["intermediate_size"], config["vocab_size"]
    kv = d // config["num_attention_heads"] * config["num_key_value_heads"]

    def matrix(rows: int, cols: int, gain: float = 1.0) -> torch.Tensor:
        return (gain * torch.randn(rows, cols, generator=rng) / cols**0.5).to(torch.bfloat16)

    def scale(size: int) -> torch.Tensor:
        return (1 + 0.25 * torch.randn(size, generator=rng)).to(torch.bfloat16)

    out = {"model.embed_tokens.weight": matrix(vocab, d), "model.norm.weight": scale(d),
           "lm_head.weight": matrix(vocab, d)}
    for i in range(config["num_hidden_layers"]):
        layer = f"model.layers.{i}."
        out[layer + "input_layernorm.weight"] = scale(d)
        out[layer + "post_attention_layernorm.weight"] = scale(d)
        out[layer + "self_attn.q_norm.weight"] = scale(d)
        out[layer + "self_attn.k_norm.weight"] = scale(kv)
        out[layer + "self_attn.q_proj.weight"] = matrix(d, d)
        out[layer + "self_attn.k_proj.weight"] = matrix(kv, d)
        out[layer + "self_attn.v_proj.weight"] = matrix(kv, d)
        out[layer + "self_attn.o_proj.weight"] = matrix(d, d)
        out[layer + "mlp.gate.weight"] = matrix(config["num_experts"], d, gain=4.0)
        for e in range(config["num_experts"]):
            expert = f"{layer}mlp.experts.{e}."
            out[expert + "gate_proj.weight"] = matrix(ff, d)
            out[expert + "up_proj.weight"] = matrix(ff, d)
            out[expert + "down_proj.weight"] = matrix(d, ff)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write a small OLMoE checkpoint with random BF16 weights and the real tokenizer, to test the "
        "mixture-of-experts path on a model that fits anywhere. Its text is noise."
    )
    parser.add_argument("--config-from", type=Path, required=True,
                        help="directory with OLMoE's config.json, tokenizer.json and tokenizer_config.json")
    parser.add_argument("--out", type=Path, required=True, help="output model directory")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config = json.loads((args.config_from / "config.json").read_text()) | SHAPE
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(args.config_from / name, args.out / name)
    weights = tensors(config, args.seed)
    save_file(weights, args.out / "model.safetensors", metadata={"format": "pt"})
    print(f"{len(weights)} tensors written to {args.out}")


if __name__ == "__main__":
    main()
