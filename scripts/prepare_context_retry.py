"""Build an isolated context-limited copy of the validated guarded collector.

No model download or GPU execution. Platform time budgets must be supplied by
the eventual launcher from its verified session/quota receipt.
"""
import argparse
import ast
import json
import shutil
from pathlib import Path


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected source contract: {old[:80]!r}")
    return text.replace(old, new, 1)


def transform(text):
    if "def _memory_guard(" not in text:
        raise ValueError("Expected the validated VRAM-guarded source")
    text = replace_once(text,
        '    if context is not None and prompt.numel() + args.max_new_tokens > context:',
        '    # In this isolated protocol max_new_tokens names the context capacity,\n'
        '    # not an arbitrary generated-token cap. Never extend model context.\n'
        '    if context is None or args.max_new_tokens != context:\n'
        '        raise ValueError("context retry requires max_new_tokens == model context")\n'
        '    generation_limit = int(context) - int(prompt.numel())\n'
        '    if generation_limit <= 0:\n'
        '        raise ValueError("no context remains after prompt")\n'
        '    if prompt.numel() + generation_limit > context:')
    text = replace_once(text, '    stop_reason = "max_new_tokens"',
                        '    stop_reason = "context_limit"')
    text = replace_once(text, '        for step in range(args.max_new_tokens):',
                        '        for step in range(generation_limit):')
    text = replace_once(text,
        '\n        "max_new_tokens": args.max_new_tokens, "max_prompt_tokens": args.max_prompt_tokens,',
        '\n        "max_new_tokens": args.max_new_tokens, "max_prompt_tokens": args.max_prompt_tokens,\n'
        '        "stopping_protocol": "eos-or-model-context-v1",\n'
        '        "effective_generation_limit": generation_limit,')
    ast.parse(text)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.out.resolve()
    if output.exists():
        raise ValueError("Use a new output directory; prior payloads are immutable")
    collector = transform((source / "research/_collector.py").read_text(encoding="utf-8"))
    shutil.copytree(source, output, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (output / "research/_collector.py").write_text(collector, encoding="utf-8")
    contract = output / "test_guard_contract.py"
    contract.write_text(replace_once(contract.read_text(encoding="utf-8-sig"),
        "max_prompt_tokens=32,max_new_tokens=3,do_sample",
        "max_prompt_tokens=32,max_new_tokens=128,do_sample"), encoding="utf-8")
    for path in output.rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8-sig"))
    (output / "stopping-protocol.json").write_text(json.dumps({
        "protocol": "eos-or-model-context-v1",
        "max_new_tokens_argument": "exact model max_position_embeddings",
        "effective_generated_limit": "model context minus rendered prompt tokens",
        "normal_completion": "eos",
        "censored_stops": ["context_limit", "memory_budget", "time_budget"],
        "time_budget": "verified platform/session allowance minus save reserve; not a fixed per-case timeout",
        "launch_status": "CPU source prepared only; launcher integration and execution not performed",
        "preserve": ["VRAM guard", "atomic partial save", "model", "prompt", "dtype", "RoPE", "backend"],
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
