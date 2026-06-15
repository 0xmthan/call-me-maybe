# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   constrained_decoder.py                              :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/06/09 01:32:45 by mtaheri            #+#    #+#             #
#   Updated: 2026/06/15 14:40:39 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

import math
from typing import Any, Callable
from llm_sdk import Small_LLM_Model
from src.models import FunctionDefinition
from src.prompt import tokenize
from src.vocab import Vocab

# safety cap on per-value loops
_MAX_TOKENS = 50
Stream = Callable[[str], None]
COLORS: dict[str, str] = {"reset":  "\033[0m",
                          "dim":    "\033[2m",
                          "cyan":   "\033[36m",
                          "green":  "\033[32m",
                          "blue":   "\033[34m",
                          "purple": "\033[38;5;129m"}


def _stream(on_token: Stream | None, text: str, color: str = "") -> None:
    if on_token is None:
        return
    if not color:
        on_token(text)
        return
    on_token(f"{COLORS[color]}{text}{COLORS["reset"]}"
             if COLORS[color] else text)


def _argmax(logits: list[float]) -> int:
    best = max(range(len(logits)), key=lambda i: logits[i])
    if math.isinf(logits[best]) and logits[best] < 0:
        raise ValueError("No valid tokens available (all logits are -inf)")
    return best


def _mask(logits: list[float], valid: set[int]) -> list[float]:
    return [logits[i] if i in valid else -math.inf for i in range(len(logits))]


class _TokenSets:
    def __init__(self, vocab: Vocab) -> None:
        self.number: set[int] = set()
        self.integer: set[int] = set()
        self.string_safe: set[int] = set()
        self.string_end: set[int] = set()
        for tid in vocab.id_to_token:
            decoded = vocab.decode_token(tid)
            if not decoded:
                continue
            if all(c in set("0123456789.eE+-") for c in decoded):
                self.number.add(tid)
            if all(c in set("0123456789") for c in decoded):
                self.integer.add(tid)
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
              input_ids: list[int], on_token: Stream | None = None
              ) -> tuple[str, list[int]]:
    so_far = ""
    for _ in range(_MAX_TOKENS):
        valid = _name_valid(vocab, fn_names, so_far)
        if not valid:
            break
        logits = model.get_logits_from_input_ids(input_ids)
        next_id = _argmax(_mask(logits, valid))
        tok = vocab.decode_token(next_id)
        _stream(on_token, tok, "cyan")
        so_far += tok
        input_ids.append(next_id)
        if so_far in fn_names:
            return so_far, input_ids
    raise ValueError(f"Could not generate a valid function name "
                     f"(got: {so_far!r})")


def _gen_number(model: Small_LLM_Model, vocab: Vocab, ts: _TokenSets,
                input_ids: list[int], on_token: Stream | None = None
                ) -> tuple[float, list[int]]:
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
        _stream(on_token, decoded, "blue")
        so_far += decoded
        input_ids.append(next_id)
    if not so_far:
        raise ValueError("Failed to generate a number value")
    return float(so_far), input_ids


def _gen_integer(model: Small_LLM_Model, vocab: Vocab, ts: _TokenSets,
                 input_ids: list[int], on_token: Stream | None = None
                 ) -> tuple[int, list[int]]:
    so_far = ""
    for _ in range(_MAX_TOKENS):
        logits = model.get_logits_from_input_ids(input_ids)
        if so_far:
            try:
                int(so_far)
                if _argmax(logits) not in ts.integer:
                    break
            except ValueError:
                pass
        next_id = _argmax(_mask(logits, ts.integer))
        decoded = vocab.decode_token(next_id)
        if not decoded:
            break
        _stream(on_token, decoded, "blue")
        so_far += decoded
        input_ids.append(next_id)
    if not so_far:
        raise ValueError("Failed to generate an integer value")
    return int(so_far), input_ids


def _gen_string(model: Small_LLM_Model, vocab: Vocab, ts: _TokenSets,
                input_ids: list[int], on_token: Stream | None = None
                ) -> tuple[str, list[int]]:
    valid = ts.string_safe | ts.string_end
    so_far = ""
    for _ in range(_MAX_TOKENS):
        logits = model.get_logits_from_input_ids(input_ids)
        if so_far:
            if _argmax(logits) not in valid:
                break
            n = len(so_far)
            if any(so_far[n - k:] == so_far[n - 2 * k:n - k]
                   for k in range(2, n // 2 + 1)):
                break
        next_id = _argmax(_mask(logits, valid))
        decoded = vocab.decode_token(next_id)
        if not decoded:
            break
        input_ids.append(next_id)
        if next_id in ts.string_end:
            _stream(on_token, decoded[:-1], "green")
            so_far += decoded[:-1]
            return so_far, input_ids
        _stream(on_token, decoded, "green")
        so_far += decoded
    input_ids += tokenize(vocab, '"')
    return so_far, input_ids


def _gen_boolean(model: Small_LLM_Model, vocab: Vocab,
                 input_ids: list[int], on_token: Stream | None = None
                 ) -> tuple[bool, list[int]]:
    so_far = ""
    for _ in range(10):
        valid = _bool_valid(vocab, so_far)
        if not valid:
            break
        logits = model.get_logits_from_input_ids(input_ids)
        next_id = _argmax(_mask(logits, valid))
        tok = vocab.decode_token(next_id)
        _stream(on_token, tok, "purple")
        so_far += tok
        input_ids.append(next_id)
        if so_far == "true":
            return True, input_ids
        if so_far == "false":
            return False, input_ids
    raise ValueError(f"Failed to generate boolean (got: {so_far!r})")


def decode(model: Small_LLM_Model, vocab: Vocab,
           functions: list[FunctionDefinition], prompt_ids: list[int],
           on_token: Stream | None = None) -> dict[str, Any]:
    fn_names = [f.name for f in functions]
    ts = _TokenSets(vocab)
    input_ids = list(prompt_ids)

    _stream(on_token, '{"name": "', "dim")
    input_ids += tokenize(vocab, '{"name": "')
    name, input_ids = _gen_name(model, vocab, fn_names, input_ids, on_token)
    _stream(on_token, '", "parameters": {', "dim")
    input_ids += tokenize(vocab, '", "parameters": {')

    function = next(f for f in functions if f.name == name)
    param_items = list(function.parameters.items())
    parameters: dict[str, Any] = {}

    for i, (pname, pdef) in enumerate(param_items):
        _stream(on_token, f'"{pname}": ', "dim")
        input_ids += tokenize(vocab, f'"{pname}": ')
        if pdef.type == "number":
            val_n, input_ids = _gen_number(model, vocab, ts, input_ids,
                                           on_token)
            parameters[pname] = val_n
        elif pdef.type == "string":
            _stream(on_token, '"', "dim")
            input_ids += tokenize(vocab, '"')
            val_s, input_ids = _gen_string(model, vocab, ts, input_ids,
                                           on_token)
            _stream(on_token, '"', "dim")
            parameters[pname] = val_s
        elif pdef.type == "boolean":
            val_b, input_ids = _gen_boolean(model, vocab, input_ids, on_token)
            parameters[pname] = val_b
        elif pdef.type == "integer":
            val_i, input_ids = _gen_integer(model, vocab, ts, input_ids,
                                            on_token)
            parameters[pname] = val_i
        else:
            raise ValueError(f"Unsupported parameter type: {pdef.type!r}")
        if i < len(param_items) - 1:
            _stream(on_token, ", ", "dim")
            input_ids += tokenize(vocab, ", ")

    _stream(on_token, "}\n", "dim")
    return {"name": name, "parameters": parameters}
