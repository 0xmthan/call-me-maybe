# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   demo.py                                             :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/06/12 22:31:01 by mtaheri            #+#    #+#             #
#   Updated: 2026/07/06 16:01:00 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

import math
import sys
import textwrap
from pathlib import Path
from typing import Sequence
from llm_sdk import Small_LLM_Model
from src.constrained_decoder import COLORS, decode as constrained_decode
from src.io_utils import load_functions
from src.prompt import build_prompt, tokenize_prompt
from src.vocab import Vocab
from src.prompt import tokenize


def _wrap_list(items: Sequence[object], indent: int = 2) -> None:
    """Print a list word-wrapped like a Python repr, for demo output."""
    pad = " " * indent
    parts = [repr(x) for x in items]
    lines: list[str] = []
    current = pad + "["
    for i, part in enumerate(parts):
        sep = ", " if i < len(parts) - 1 else ""
        token = part + sep
        if len(current) + len(token) > 72 and current != pad + "[":
            lines.append(current)
            current = pad + " " + token
        else:
            current += token
    lines.append(current + "]")
    print("\n".join(lines))


def _sep(title: str) -> None:
    """Print a titled section separator."""
    print(f"\n{'─' * 72}")
    print(f"  {title}")
    print("─" * 72)


def _box(text: str) -> None:
    """Print text wrapped inside a bordered box."""
    iw = 76
    print("  ┌" + "─" * iw + "┐")
    for raw in text.split("\n"):
        if not raw:
            print(f"  │{' ' * iw}│")
            continue
        cont = "    " if raw.startswith("- ") else ""
        for chunk in (
            textwrap.wrap(raw, iw - 2, subsequent_indent=cont) or [""]
        ):
            print(f"  │ {chunk:<{iw - 2}} │")
    print("  └" + "─" * iw + "┘")


def run_demo(functions_path: Path, model_name: str,
             query: str | None = None) -> None:
    """Run an annotated walkthrough of prompting and constrained decoding.

    Args:
        functions_path: Path to the function definitions JSON.
        model_name: HuggingFace model id to load.
        query: Custom user query; defaults to a built-in example.
    """
    functions = load_functions(functions_path)
    fn_names = [f.name for f in functions]
    demo_query = query or "What is the sum of 3 and 5?"

    print(f"Model   : {model_name}\nQuery   : {demo_query!r}")
    print("\nLoading model...", flush=True)
    model = Small_LLM_Model(model_name)
    vocab = Vocab.from_model(model)
    vocab_size = len(vocab.id_to_token)

    _sep("Prompt")
    prompt_text = build_prompt(demo_query, functions)
    print()
    _box(prompt_text)

    _sep("Tokenization  [Vocab.encode()]")
    prompt_ids = tokenize_prompt(vocab, demo_query, functions)
    decoded_tokens = [vocab.decode_token(tid) for tid in prompt_ids]
    print(f"\n  {len(prompt_ids)} tokens:\n")
    _wrap_list(decoded_tokens)
    print(f"\n  {len(prompt_ids)} IDs:\n")
    _wrap_list(prompt_ids)

    _sep("LLM  [model.get_logits_from_input_ids()]")
    logits = model.get_logits_from_input_ids(
            prompt_ids + tokenize(vocab, '{"name": "'))
    print(f"\n  Output: {vocab_size:,} logit scores (one per vocab token)\n")

    top_free = sorted(range(len(logits)), key=lambda i: logits[i],
                      reverse=True)[:10]
    print("  Top 10 tokens if unconstrained:")
    for tid in top_free:
        tok = vocab.decode_token(tid)
        print(f"    {logits[tid]:>8.3f}  ->  ID {tid:<6}  ->  {tok!r}")

    _sep("Next Token Selection  [mask -> argmax]")
    valid_name: set[int] = set()
    for tid in vocab.id_to_token:
        decoded = vocab.decode_token(tid)
        if decoded and any(fname.startswith(decoded) for fname in fn_names):
            valid_name.add(tid)

    masked = [logits[i] if i in valid_name else -math.inf
              for i in range(len(logits))]
    top_masked = sorted(range(len(masked)), key=lambda i: masked[i],
                        reverse=True)[:10]

    n_valid = len(valid_name)
    print(f"  {vocab_size:,} tokens  ->  mask  ->  {n_valid:,} valid tokens\n")
    print("  Top 10 after masking to valid function-name tokens:")
    for tid in top_masked:
        tok = vocab.decode_token(tid)
        print(f"    {masked[tid]:>8.3f}  ->  ID {tid:<6}  ->  {tok!r}")

    chosen = top_masked[0]
    first_tok = vocab.decode_token(chosen)
    print(f"\n  argmax  ->  ID {chosen}"
          f"  ->  {first_tok!r}  ← first token of name")
    print("  Repeats token-by-token until a full name is formed.")

    _sep("Full Constrained Generation")
    n = len(fn_names)
    dim, cyan, blue = COLORS["dim"], COLORS["cyan"], COLORS["blue"]
    green, purple, rs = COLORS["green"], COLORS["purple"], COLORS["reset"]
    print(f"\n  {dim}dim{rs}    = scaffold  (JSON structure via Vocab.encode)")
    print(f"  {cyan}cyan{rs}   = name      (constrained to {n} known names)")
    print(f"  {blue}blue{rs}   = number    (constrained to numeric chars)")
    print(f"  {green}green{rs}  = string    (constrained, no unescaped \")")
    print(f"  {purple}purple{rs} = boolean   (tokens spelling true/false)")
    print()

    phase_counts: dict[str, int] = {"scaffold": 0, "name": 0, "number": 0,
                                    "string": 0, "boolean": 0}

    def on_token(text: str) -> None:
        if COLORS["cyan"] in text:
            phase = "name"
        elif COLORS["blue"] in text:
            phase = "number"
        elif COLORS["green"] in text:
            phase = "string"
        elif COLORS["purple"] in text:
            phase = "boolean"
        else:
            phase = "scaffold"
        phase_counts[phase] += 1
        sys.stdout.write(text)
        sys.stdout.flush()

    sys.stdout.write("  ")
    result = constrained_decode(model, vocab, functions, prompt_ids, on_token)
    total = sum(phase_counts.values())

    print(f"\n\n  {total} tokens  —  breakdown:")
    phase_labels = {"name":     f"constrained to {n} known names",
                    "number":   "constrained to numeric characters",
                    "string":   "constrained, no unescaped \"",
                    "boolean":  "constrained to true / false",
                    "scaffold": "forced structure via Vocab.encode()"}
    for phase, count in phase_counts.items():
        if count:
            print(f"    {phase:<10}  {count:>2}  —  {phase_labels[phase]}")

    _sep("Result")
    print(f"\n  name       : {result['name']!r}")
    print(f"  parameters : {result['parameters']}\n")

    fn_def = next(f for f in functions if f.name == result["name"])
    param_sig = ", ".join(
        f"{k}={v!r}" for k, v in result["parameters"].items()
    )
    print(f"\n  fn(**result['parameters'])"
          f"  ->  {fn_def.name}({param_sig})")

    _dispatch: dict[str, object] = {"fn_add_numbers": lambda a, b: a + b}
    fn = _dispatch.get(result["name"])
    if fn is not None:
        output = fn(**result["parameters"])  # type: ignore[operator]
        print(f"  return value                ->  {output!r}")
    print()
