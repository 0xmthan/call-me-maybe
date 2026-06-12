# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   constrained_decoder.py                              :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/06/09 01:32:45 by mtaheri            #+#    #+#             #
#   Updated: 2026/06/12 16:04:48 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

import math
from typing import Any, cast
from llm_sdk import Small_LLM_Model
from src.models import FunctionDefinition
from src.vocab import Vocab

# safety cap on per-value loops
_MAX_TOKENS = 50


def _argmax(logits: list[float]) -> int:
    best = max(range(len(logits)), key=lambda i: logits[i])
    if math.isinf(logits[best]) and logits[best] < 0:
        raise ValueError("No valid tokens available (all logits are -inf)")
    return best


def _mask(logits: list[float], valid: set[int]) -> list[float]:
    return [logits[i] if i in valid else -math.inf for i in range(len(logits))]


def _tok(model: Small_LLM_Model, text: str) -> list[int]:
    return cast(list[int], model.encode(text)[0].tolist())


class _TokenSets:
    def __init__(self, vocab: Vocab) -> None:
        self.number: set[int] = set()
        self.string_safe: set[int] = set()
        self.string_end: set[int] = set()
        for tid in vocab.id_to_token:
            decoded = vocab.decode_token(tid)
            if not decoded:
                continue
            if all(c in set("0123456789.eE+-") for c in decoded):
                self.number.add(tid)
            if '"' not in decoded:
                self.string_safe.add(tid)
            elif decoded.endswith('"') and decoded.count('"') == 1:
                self.string_end.add(tid)


def _name_valid(vocab: Vocab, fn_names: list[str], so_far: str) -> set[int]:
    valid: set[int] = set()
    for fname in fn_names:
        if not fname.startswith(so_far):
            continue
        remaining = fname[len(so_far):]
        for tid in vocab.tokens_continuing_prefix(remaining):
            decoded = vocab.decode_token(tid)
            if decoded and remaining.startswith(decoded):
                valid.add(tid)
    return valid


def _bool_valid(vocab: Vocab, so_far: str) -> set[int]:
    valid: set[int] = set()
    for tid in vocab.id_to_token:
        decoded = vocab.decode_token(tid)
        if not decoded:
            continue
        candidate = so_far + decoded
        if "true".startswith(candidate) or "false".startswith(candidate):
            valid.add(tid)
    return valid


def _gen_name(model: Small_LLM_Model, vocab: Vocab, fn_names: list[str],
              input_ids: list[int]) -> tuple[str, list[int]]:
    so_far = ""
    for _ in range(_MAX_TOKENS):
        valid = _name_valid(vocab, fn_names, so_far)
        if not valid:
            break
        logits = model.get_logits_from_input_ids(input_ids)
        next_id = _argmax(_mask(logits, valid))
        so_far += vocab.decode_token(next_id)
        input_ids.append(next_id)
        if so_far in fn_names:
            return so_far, input_ids
    raise ValueError(f"Could not generate a valid function name "
                     f"(got: {so_far!r})")


def _gen_number(model: Small_LLM_Model, vocab: Vocab, ts: _TokenSets,
                input_ids: list[int]) -> tuple[float, list[int]]:
    so_far = ""
    for _ in range(_MAX_TOKENS):
        logits = model.get_logits_from_input_ids(input_ids)
        if so_far:
            try:
                float(so_far)
                if _argmax(logits) not in ts.number:
                    break
            except ValueError:
                pass
        next_id = _argmax(_mask(logits, ts.number))
        decoded = vocab.decode_token(next_id)
        if not decoded:
            break
        so_far += decoded
        input_ids.append(next_id)
    if not so_far:
        raise ValueError("Failed to generate a number value")
    return float(so_far), input_ids


def _gen_string(model: Small_LLM_Model, vocab: Vocab, ts: _TokenSets,
                input_ids: list[int]) -> tuple[str, list[int]]:
    valid = ts.string_safe | ts.string_end
    so_far = ""
    for _ in range(_MAX_TOKENS):
        logits = model.get_logits_from_input_ids(input_ids)
        next_id = _argmax(_mask(logits, valid))
        decoded = vocab.decode_token(next_id)
        if not decoded:
            break
        input_ids.append(next_id)
        if next_id in ts.string_end:
            so_far += decoded[:-1]
            return so_far, input_ids
        so_far += decoded
    input_ids += _tok(model, '"')
    return so_far, input_ids


def _gen_boolean(model: Small_LLM_Model, vocab: Vocab,
                 input_ids: list[int]) -> tuple[bool, list[int]]:
    so_far = ""
    for _ in range(10):
        valid = _bool_valid(vocab, so_far)
        if not valid:
            break
        logits = model.get_logits_from_input_ids(input_ids)
        next_id = _argmax(_mask(logits, valid))
        so_far += vocab.decode_token(next_id)
        input_ids.append(next_id)
        if so_far == "true":
            return True, input_ids
        if so_far == "false":
            return False, input_ids
    raise ValueError(f"Failed to generate boolean (got: {so_far!r})")


def decode(model: Small_LLM_Model, vocab: Vocab,
           functions: list[FunctionDefinition],
           prompt_ids: list[int]) -> dict[str, Any]:
    fn_names = [f.name for f in functions]
    ts = _TokenSets(vocab)
    input_ids = list(prompt_ids)

    input_ids += _tok(model, '{"name": "')
    name, input_ids = _gen_name(model, vocab, fn_names, input_ids)
    input_ids += _tok(model, '", "parameters": {')

    function = next(f for f in functions if f.name == name)
    param_items = list(function.parameters.items())
    parameters: dict[str, Any] = {}

    for i, (pname, pdef) in enumerate(param_items):
        input_ids += _tok(model, f'"{pname}": ')
        if pdef.type == "number":
            val_n, input_ids = _gen_number(model, vocab, ts, input_ids)
            parameters[pname] = val_n
        elif pdef.type == "string":
            input_ids += _tok(model, '"')
            val_s, input_ids = _gen_string(model, vocab, ts, input_ids)
            parameters[pname] = val_s
        elif pdef.type == "boolean":
            val_b, input_ids = _gen_boolean(model, vocab, input_ids)
            parameters[pname] = val_b
        else:
            raise ValueError(f"Unsupported parameter type: {pdef.type!r}")
        if i < len(param_items) - 1:
            input_ids += _tok(model, ", ")

    return {"name": name, "parameters": parameters}
