import hashlib
import json
import math
import urllib.request
from pathlib import Path

import bench_workload as bw

REVISION = "192ab2185289094fc556ec8ce5ce1e8e587154ca"
URL = ("https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/"
       f"{REVISION}/ShareGPT_V3_unfiltered_cleaned_split.json")
SHA256 = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
MIN_TOKENS = 4
MAX_PROMPT = 1024
MAX_TOTAL = 2040


def first_exchanges(conversations):
    pairs = []
    for c in conversations:
        turns = c.get("conversations") or []
        if len(turns) >= 2 and turns[0]["from"] == "human" and turns[1]["from"] == "gpt":
            pairs.append((turns[0]["value"], turns[1]["value"]))
    return pairs


def load(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(path)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise ValueError(f"{path}: sha256 {digest}, expected {SHA256}")
    return first_exchanges(json.loads(data))


def make_workload(pairs, encode_prompt, encode_answer, num_requests, request_rate, seed):
    rng = bw.SplitMix64(seed)
    requests, used, t = [], set(), 0.0
    while len(requests) < num_requests:
        if len(used) == len(pairs):
            raise ValueError(f"chat workload: only {len(requests)} of {num_requests} conversations fit the length limits")
        pick = rng.below(len(pairs))
        if pick in used:
            continue
        used.add(pick)
        question, answer = pairs[pick]
        prompt, output = encode_prompt(question), len(encode_answer(answer))
        if min(len(prompt), output) < MIN_TOKENS or len(prompt) > MAX_PROMPT or len(prompt) + output > MAX_TOTAL:
            continue
        if requests:
            t -= math.log1p(-rng.unit()) / request_rate
        requests.append({"id": len(requests), "prompt": prompt, "max_new_tokens": output, "arrival": t})
    return requests


def encoders(model):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model))

    def encode_prompt(text):
        chat = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                             add_generation_prompt=True)
        return tokenizer(chat, add_special_tokens=False).input_ids

    return encode_prompt, lambda text: tokenizer(text, add_special_tokens=False).input_ids
