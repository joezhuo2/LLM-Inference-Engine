import argparse
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

HAND_WRITTEN = [
    "",
    " ",
    "  ",
    "Hello world",
    " Hello",
    "  leading spaces",
    "trailing ",
    "multi   space",
    "\nnewline",
    "a\n\nb",
    "tab\tsep",
    "x\r\ny",
    "</s> literal",
    "</s>abc",
    "a</s>b",
    "a </s> b",
    "<s>x",
    "x<unk>y",
    "</s></s>",
    "<</s>>",
    "<|user|>\nHi</s>\n<|assistant|>\n",
    "code: if (a<b) { return a>>2; }",
    "日本語 text",
    "emoji 🙂 ok",
    "Ünïcödé ñ",
    "a b",
    "'quoted' \"double\"",
    "1234567890",
    "I'll say it'S DON'T we'Ve",
    "'\u017f long s",
    "e\u0301 a\u030a \u1100\u1161\u11a8 \ufb01 \u212b",
    "x\u00a0y\u3000z\u2028w\u0085v",
    "\u0663\u00bd\u2167 \u4e00\u4e8c",
    "\u0939\u093f\u0928\u094d\u0926\u0940 \u0e44\u0e17\u0e22 \u0627\u0644\u0639",
    "\U0001f468\u200d\U0001f469\u200d\U0001f467 \U0001f1e8\U0001f1e6",
    "a \n\n  b\t\n c  ",
    "<|im_start|>user\nHi<|im_end|>\n<|endoftext|>",
    "<|im_start <|im_end|><|im_end|>> <tool_call>{}</tool_call>",
    "<｜begin▁of▁sentence｜><｜System｜>Be brief.<｜User｜>Hi<｜Assistant｜><think>hm</think>Hey<｜end▁of▁sentence｜>",
    "カタカナ・ひらがな゠漢字ー゛x 東京2025年 か\u3099",
    "#include <a.h> $x_y @joe a.b.C --flag 'tis _x_ ((a))",
    "a\u200db \u0301x \u0000\u0001y \ue000z \u200d\u200d 1\u0301",
]

ALPHABET = list("abcdefgh XYZ.,;:!?<>|/\\\n\t'\"0123456789") + ["</s>", "<s>", "<unk>", "é", "日", "🙂", "  "]
ALPHABET += ["e\u0301", "\u00a0", "\u3000", "\u0663", "\u00bd", "\r\n", "\n\n", "'ll", "'S", "\u0939\u093f", "<|im_end|>", "\ufb01"]
ALPHABET += ["カ", "・", "゠", "\u3099", "漢字", "\u200d", "\u0301", "\u0001", "_", "$", "<think>", "<｜User｜>", "｜DSML｜"]


def fuzz_strings(count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(ALPHABET) for _ in range(rng.randint(1, 30))) for _ in range(count)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write HuggingFace encode and decode results for hand-written and random strings, "
        "the golden for the C++ tokenizer."
    )
    parser.add_argument("--model", type=Path, required=True, help="model directory")
    parser.add_argument("--out", type=Path, required=True, help="output JSON file")
    parser.add_argument("--count", type=int, default=5000, help="number of random strings")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    cases = []
    for text in HAND_WRITTEN + fuzz_strings(args.count, args.seed):
        ids = tok(text)["input_ids"]
        cases.append({"text": text, "ids": ids, "decoded": tok.decode(ids, skip_special_tokens=True)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"cases": cases}, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(cases)} cases written to {args.out}")


if __name__ == "__main__":
    main()
