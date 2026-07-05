# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   pipeline.py                                         :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/06/08 22:14:45 by mtaheri            #+#    #+#             #
#   Updated: 2026/07/05 10:50:47 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

import sys
from pathlib import Path

from llm_sdk import Small_LLM_Model
from src.constrained_decoder import decode
from src.io_utils import load_functions, load_prompts, write_results
from src.models import FunctionCallRes, FunctionDefinition
from src.prompt import tokenize_prompt
from src.vocab import Vocab


def _validate(result: dict, function: FunctionDefinition,
              prompt_text: str) -> FunctionCallRes:
    params = result["parameters"]
    expected = function.parameters

    missing = set(expected) - set(params)
    if missing:
        raise ValueError(f"Missing parameters: {missing}")

    for pname, pdef in expected.items():
        val = params[pname]
        if pdef.type == "number" and not isinstance(val, (int, float)):
            raise ValueError(f"Parameter {pname!r}: "
                             f"expected number, got {type(val).__name__}")
        if pdef.type == "string" and not isinstance(val, str):
            raise ValueError(f"Parameter {pname!r}: "
                             f"expected string, got {type(val).__name__}")
        if pdef.type == "boolean" and not isinstance(val, bool):
            raise ValueError(f"Parameter {pname!r}: "
                             f"expected boolean, got {type(val).__name__}")
        if pdef.type == "integer" and not isinstance(val, int):
            raise ValueError(f"Parameter {pname!r}: "
                             f"expected integer, got {type(val).__name__}")
    return FunctionCallRes(prompt=prompt_text,
                           name=result["name"],
                           parameters=params)


def run(functions_path: Path, input_path: Path, output_path: Path,
        model_name: str = "Qwen/Qwen3-0.6B",
        visualize: bool = False) -> None:
    functions = load_functions(functions_path)
    prompts = load_prompts(input_path)

    print(f"Loading model {model_name!r}...", flush=True)
    try:
        model = Small_LLM_Model(model_name)
    except Exception as e:
        print(f"Error: failed to load model: {e}", file=sys.stderr)
        sys.exit(1)

    vocab = Vocab.from_model(model)

    def on_token(text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    stream = on_token if visualize else None
    print()
    results: list[FunctionCallRes] = []
    for i, prompt in enumerate(prompts):
        print(f"[{i + 1}/{len(prompts)}] {prompt.prompt!r}", flush=True)
        if stream:
            sys.stdout.write("  ")

        try:
            prompt_ids = tokenize_prompt(vocab, prompt.prompt, functions)
            raw = decode(model, vocab, functions, prompt_ids, stream)
            fn = next((f for f in functions if f.name == raw["name"]), None)
            if fn is None:
                raise ValueError(f"Unknown function name: {raw['name']!r}")
            results.append(_validate(raw, fn, prompt.prompt))
        except Exception as e:
            if stream:
                sys.stdout.write("\n")
            print(f"  Warning: skipping prompt — {e}", file=sys.stderr)

    write_results(output_path, results)
    print(f"\n{len(results)}/{len(prompts)} results written to {output_path}")
    print("Done.")
