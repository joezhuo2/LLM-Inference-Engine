#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

SYSTEM = {"role": "system", "content": "You are terse."}
USER = {"role": "user", "content": "What is 12*12?"}
REPLY = {"role": "assistant", "content": "144"}
CONVERSATIONS = [
    [USER],
    [SYSTEM, USER],
    [SYSTEM],
    [USER, REPLY],
    [USER, REPLY, USER],
    [SYSTEM, USER, REPLY, USER, REPLY],
    [SYSTEM, USER, REPLY, USER, REPLY, USER],
    [USER, USER, REPLY, USER, USER],
    [USER, SYSTEM],
    [USER, SYSTEM, REPLY],
    [USER, REPLY, SYSTEM, USER],
    [SYSTEM, SYSTEM, USER],
    [REPLY],
    [REPLY, USER],
    [{"role": "user", "content": ""}],
    [{"role": "user", "content": "日本語\n\n🙂 "}, REPLY, {"role": "user", "content": " x\n"}],
]


def raise_exception(message: str) -> None:
    raise ValueError(message)


def chat_cases(template_text: str) -> list[dict]:
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = raise_exception
    template = env.from_string(template_text)
    cases = []
    for messages in CONVERSATIONS:
        for generate in (True, False):
            for thinking, effort in ((True, 75), (True, 1), (True, 100), (False, 75)):
                text = template.render(
                    messages=messages,
                    add_generation_prompt=generate,
                    thinking=thinking,
                    reasoning_effort=effort,
                )
                cases.append(
                    {
                        "messages": messages,
                        "add_generation_prompt": generate,
                        "thinking": thinking,
                        "reasoning_effort": effort,
                        "text": text,
                    }
                )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write the tensor list, as llama.cpp's gguf-py reads it, and the chat prompts, as the file's own "
        "template renders them, of a split GGUF model: the golden for the C++ GGUF loader and prompt format."
    )
    parser.add_argument("--model", type=Path, required=True, help="first file of the split")
    parser.add_argument("--gguf-py", type=Path, required=True, help="the gguf-py directory of a llama.cpp checkout")
    parser.add_argument("--out", type=Path, required=True, help="output JSON file")
    args = parser.parse_args()

    sys.path.insert(0, str(args.gguf_py))
    from gguf import GGUFReader

    prefix = args.model.name.split("-00001-of-")[0]
    tensors = []
    template = None
    for index, path in enumerate(sorted(args.model.parent.glob(f"{prefix}-*-of-*.gguf"))):
        reader = GGUFReader(path)
        if index == 0:
            template = reader.fields["tokenizer.chat_template"].contents()
        for t in reader.tensors:
            tensors.append(
                {
                    "name": t.name,
                    "type": int(t.tensor_type),
                    "shape": [int(n) for n in reversed(t.shape)],
                    "file": index,
                    "offset": int(t.data_offset),
                    "bytes": int(t.n_bytes),
                    "head": bytes(t.data.reshape(-1)[:16].tobytes()[:16]).hex(),
                }
            )
    chat = chat_cases(template)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"tensors": tensors, "chat": chat}, ensure_ascii=False) + "\n")
    print(f"{len(tensors)} tensors and {len(chat)} prompts written to {args.out}")


if __name__ == "__main__":
    main()
