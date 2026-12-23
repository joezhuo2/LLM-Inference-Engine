#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np

LAYERS = 7
HIDDEN = 32
HEADS = 4
HEAD_DIM = 16
Q_RANK = 24
O_RANK = 8
O_GROUPS = 2
INDEX_HEADS = 2
INDEX_DIM = 8
EXPERTS = 8
FF = 24
STREAMS = 4
MIXES = STREAMS * STREAMS + 2 * STREAMS
RATIOS = [0, 0, 2, 2, 1, 1, 1]
KV_SOURCES = [2, 4]
INDEX_SOURCES = [2, 4, 5]
ENGRAM_LAYERS = [1, 3]
NGRAM = 4
HEADS_PER_NGRAM = 2
ENGRAM_DIM = 32
ENGRAM_SIZES = [11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
MERGES = ["Ġ t", "h e", "Ġt he", "i n", "e r"]


def byte_tokens() -> list[str]:
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [b for b in range(256) if b not in printable]
    return [chr(b) for b in printable] + [chr(256 + i) for i in range(len(others))]


def add_metadata(w, gguf, rng) -> int:
    types = gguf.GGUFValueType
    arch = "deepseek41."

    def add(kind, values):
        for key, value in values.items():
            w.add_key_value(arch + key, value, kind)

    def add_list(kind, values):
        for key, value in values.items():
            w.add_key_value(arch + key, value, types.ARRAY, kind)

    tokens = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>", "<｜User｜>"]
    tokens += ["<｜Assistant｜>", "<｜System｜>"]
    special = len(tokens)
    tokens += byte_tokens() + [m.replace(" ", "") for m in MERGES]
    vocab = len(tokens)

    add(types.UINT32, {
        "block_count": LAYERS,
        "context_length": 1024,
        "embedding_length": HIDDEN,
        "embedding_length_per_layer_input": ENGRAM_DIM,
        "attention.head_count": HEADS,
        "attention.head_count_kv": 1,
        "attention.key_length": HEAD_DIM,
        "attention.value_length": HEAD_DIM,
        "attention.q_lora_rank": Q_RANK,
        "attention.output_lora_rank": O_RANK,
        "attention.output_group_count": O_GROUPS,
        "attention.sliding_window": 8,
        "attention.indexer.head_count": INDEX_HEADS,
        "attention.indexer.key_length": INDEX_DIM,
        "attention.indexer.top_k": 6,
        "attention.indexer.candidate_top_k_blocks": 5,
        "attention.indexer.candidate_block_size": 2,
        "rope.dimension_count": 8,
        "rope.scaling.original_context_length": 64,
        "expert_count": EXPERTS,
        "expert_used_count": 3,
        "expert_gating_func": 4,
        "expert_feed_forward_length": FF,
        "expert_shared_count": 1,
        "hyper_connection.count": STREAMS,
        "hyper_connection.sinkhorn_iterations": 20,
        "hash_layer_count": 0,
        "ple.ngram_size": NGRAM,
        "ple.heads_per_ngram": HEADS_PER_NGRAM,
        "engram.pad_token_id": 2,
    })
    add(types.INT32, {"attention.indexer.candidate_source_layer": 4})
    add(types.FLOAT32, {
        "attention.layer_norm_rms_epsilon": 1e-20,
        "attention.compress_rope_freq_base": 160000.0,
        "rope.freq_base": 10000.0,
        "rope.scaling.factor": 16.0,
        "rope.scaling.yarn_beta_fast": 32.0,
        "rope.scaling.yarn_beta_slow": 1.0,
        "expert_weights_scale": 1.5,
        "hyper_connection.epsilon": 1e-6,
    })
    add(types.BOOL, {"expert_weights_norm": True})
    add(types.STRING, {"rope.scaling.type": "yarn"})
    add_list(types.UINT32, {
        "attention.kv_source_layers": KV_SOURCES,
        "attention.indexer.source_layers": INDEX_SOURCES,
        "ple.layers": ENGRAM_LAYERS,
    })
    add_list(types.INT32, {
        "attention.compress_ratios": RATIOS,
        "engram.token_map": [t if t < special else special + (t - special) // 2 for t in range(vocab)],
    })
    add_list(types.FLOAT32, {"swiglu_clamp_exp": [0.5] * LAYERS, "swiglu_clamp_shexp": [0.5] * LAYERS})
    offsets = np.cumsum([0, *ENGRAM_SIZES[:-1]]).tolist()
    multipliers = (rng.integers(1 << 40, 1 << 46, len(ENGRAM_LAYERS) * NGRAM) | 1).tolist()
    add_list(types.UINT64, {
        "ple.layer_multipliers": multipliers,
        "ple.head_offsets": offsets,
        "ple.head_vocab_sizes": ENGRAM_SIZES,
    })
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("joyai-llm")
    w.add_token_list(tokens)
    w.add_token_types([3] * special + [1] * (vocab - special))
    w.add_token_merges(MERGES)
    w.add_bos_token_id(0)
    w.add_eos_token_id(1)
    w.add_pad_token_id(1)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)
    return vocab


def add_tensors(w, gguf, rng, vocab: int) -> None:
    types = gguf.GGMLQuantizationType

    def full(name, shape, scale=1.0, mean=0.0):
        w.add_tensor(name, (mean + scale * rng.standard_normal(shape)).astype(np.float32))

    def half(name, shape):
        x = (rng.standard_normal(shape) / np.sqrt(shape[-1])).astype(np.float32)
        bits = (x.view(np.uint32) >> 16).astype(np.uint16)
        w.add_tensor(name, bits.view(np.uint8), raw_dtype=types.BF16)

    def norm(name, width):
        full(name, [width], 0.1, 1.0)

    full("token_embd.weight", [vocab, HIDDEN])
    norm("output_norm.weight", HIDDEN)
    half("output.weight", [vocab, HIDDEN])
    blocks = np.zeros(sum(ENGRAM_SIZES), dtype=[("scale", "<f2"), ("codes", "u1", ENGRAM_DIM // 2)])
    blocks["scale"] = rng.uniform(0.005, 0.02, len(blocks))
    blocks["codes"] = rng.integers(0, 256, blocks["codes"].shape)
    w.add_tensor("per_layer_token_embd.weight", blocks.view(np.uint8).reshape(len(blocks), -1),
                 raw_dtype=types.IQ4_NL)
    for i in range(LAYERS):
        b = f"blk.{i}."
        norm(b + "attn_norm.weight", HIDDEN)
        full(b + "attn_sinks.weight", [HEADS])
        half(b + "attn_q_a.weight", [Q_RANK, HIDDEN])
        norm(b + "attn_q_a_norm.weight", Q_RANK)
        half(b + "attn_q_b.weight", [HEADS * HEAD_DIM, Q_RANK])
        half(b + "attn_kv.weight", [HEAD_DIM, HIDDEN])
        norm(b + "attn_kv_a_norm.weight", HEAD_DIM)
        half(b + "attn_output_a.weight", [O_GROUPS * O_RANK, HEADS * HEAD_DIM // O_GROUPS])
        half(b + "attn_output_b.weight", [HIDDEN, O_GROUPS * O_RANK])
        for part in ("attn", "ffn"):
            full(f"{b}hc_{part}_fn.weight", [MIXES, STREAMS * HIDDEN], 0.1)
            full(f"{b}hc_{part}_base.weight", [MIXES])
            full(f"{b}hc_{part}_scale.weight", [3], 0.1, 1.0)
        if i in KV_SOURCES:
            half(b + "attn_compressor_kv.weight", [HEAD_DIM, HIDDEN])
            norm(b + "attn_compressor_norm.weight", HEAD_DIM)
            if RATIOS[i] > 1:
                half(b + "attn_compressor_gate.weight", [HEAD_DIM, HIDDEN])
            half(b + "indexer.attn_k.weight", [INDEX_DIM, HEAD_DIM])
            norm(b + "indexer.k_norm.weight", INDEX_DIM)
        if i in INDEX_SOURCES:
            half(b + "indexer.attn_q_b.weight", [INDEX_HEADS * INDEX_DIM, Q_RANK])
            half(b + "indexer.proj.weight", [INDEX_HEADS, HIDDEN])
        if i in ENGRAM_LAYERS:
            half(b + "engram_kv.weight",
                 [HIDDEN * (STREAMS + 1), (NGRAM - 1) * HEADS_PER_NGRAM * ENGRAM_DIM])
            full(b + "engram_gate.weight", [STREAMS, HIDDEN])
        norm(b + "ffn_norm.weight", HIDDEN)
        full(b + "ffn_gate_inp.weight", [EXPERTS, HIDDEN], 0.2)
        full(b + "exp_probs_b.bias", [EXPERTS], 0.1)
        half(b + "ffn_gate_exps.weight", [EXPERTS, FF, HIDDEN])
        half(b + "ffn_up_exps.weight", [EXPERTS, FF, HIDDEN])
        half(b + "ffn_down_exps.weight", [EXPERTS, HIDDEN, FF])
        half(b + "ffn_gate_shexp.weight", [FF, HIDDEN])
        half(b + "ffn_up_shexp.weight", [FF, HIDDEN])
        half(b + "ffn_down_shexp.weight", [HIDDEN, FF])


def main():
    p = argparse.ArgumentParser(
        description="Write a tiny random-weight model with the architecture of DeepSeek V4.1 Flash as a GGUF file."
    )
    p.add_argument("--llama-cpp", default=Path.home() / ".cache/llmie/llama.cpp-v41", type=Path)
    p.add_argument("--out", default="tests/data/tiny-v41.gguf", type=Path)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    sys.path.insert(0, str(args.llama_cpp / "gguf-py"))
    import gguf

    rng = np.random.default_rng(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(args.out, "deepseek41")
    add_tensors(w, gguf, rng, add_metadata(w, gguf, rng))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"{args.out}: {args.out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
