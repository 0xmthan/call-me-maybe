# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   constrained_decoder.py                              :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/06/09 01:32:45 by mtaheri            #+#    #+#             #
#   Updated: 2026/07/06 15:00:07 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

import json
import math
from typing import Any, Callable
from pydantic import BaseModel, Field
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
    """Send text to the stream callback, optionally wrapped in a color code."""
    if on_token is None:
        return
    if not color:
        on_token(text)
        return
    on_token(f"{COLORS[color]}{text}{COLORS["reset"]}"
             if COLORS[color] else text)


def _argmax(logits: list[float]) -> int:
    """Return the index of the highest logit.

    Raises:
        ValueError: If every logit is -inf (no valid tokens).
    """
    best = max(range(len(logits)), key=lambda i: logits[i])
    if math.isinf(logits[best]) and logits[best] < 0:
        raise ValueError("No valid tokens available (all logits are -inf)")
    return best


def _mask(logits: list[float], valid: set[int]) -> list[float]:
    """Set every logit outside `valid` to -inf."""
    return [logits[i] if i in valid else -math.inf for i in range(len(logits))]


def _classify(text: str, state: int) -> tuple[bool, bool, str, int]:
    """Advance a JSON-string escape state machine over `text`.

    Args:
        text: Decoded token text to consume.
        state: 0 for normal, 1 for just-saw-backslash.

    Returns:
        Tuple of (is_valid, ended_string, consumed_body, exit_state).
    """
    body: list[str] = []
    for ch in text:
        if state == 0:
            if ch == '"':
                return True, True, "".join(body), 0
            if ch == "\\":
                nxt = 1
            elif ch < " ":
                return False, False, "", state
            else:
                nxt = 0
        elif ch in '"\\/bfnrtu':
            nxt = 0
        else:
            return False, False, "", state
        body.append(ch)
        state = nxt
    return True, False, "".join(body), state


_StringOptions = tuple[set[int], dict[int, str], dict[int, int]]


class _TokenSets(BaseModel):
    """Precomputed per-vocabulary token sets used to constrain decoding.

    Attributes:
        number: Token ids decoding to only numeric/float characters.
        integer: Token ids decoding to only digit characters.
        decoded: Token id to decoded display string.
        cache: Memoized string_options() results, keyed by escape state.
    """

    number: set[int] = Field(default_factory=set)
    integer: set[int] = Field(default_factory=set)
    decoded: dict[int, str] = Field(default_factory=dict)
    cache: dict[int, _StringOptions] = Field(default_factory=dict)

    @classmethod
    def from_vocab(cls, vocab: Vocab) -> "_TokenSets":
        """Build token sets by classifying every token in `vocab`."""
        number: set[int] = set()
        integer: set[int] = set()
        decoded: dict[int, str] = {}
        for tid in vocab.id_to_token:
            dec = vocab.decode_token(tid)
            if not dec:
                continue
            decoded[tid] = dec
            if all(c in set("0123456789.eE+-") for c in dec):
                number.add(tid)
            if all(c in set("0123456789") for c in dec):
                integer.add(tid)
        token_sets = cls(number=number, integer=integer, decoded=decoded)
        token_sets.string_options(0)
        return token_sets

    def string_options(self, state: int) -> _StringOptions:
        """Get valid tokens for a JSON-string escape state.

        Args:
            state: 0 for normal, 1 for just-saw-backslash.

        Returns:
            Tuple of (valid ids, ids that close the string mapped to
            their body text, ids that continue mapped to their exit state).
        """
        cached = self.cache.get(state)
        if cached is not None:
            return cached
        valid: set[int] = set()
        enders: dict[int, str] = {}
        conts: dict[int, int] = {}
        for tid, dec in self.decoded.items():
            ok, ended, body, exit_state = _classify(dec, state)
            if not ok:
                continue
            valid.add(tid)
            if ended:
                enders[tid] = body
            else:
                conts[tid] = exit_state
        self.cache[state] = (valid, enders, conts)
        return self.cache[state]


def _name_valid(vocab: Vocab, fn_names: list[str], so_far: str) -> set[int]:
    """Find token ids that could validly continue a partial function name."""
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
    """Find token ids that could validly continue "true" or "false"."""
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
    """Greedily decode a function name constrained to the known names.

    Returns:
        Tuple of (generated name, updated input_ids).

    Raises:
        ValueError: If no valid name is completed within the token cap.
    """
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
    """Greedily decode a numeric parameter value.

    Returns:
        Tuple of (parsed float, updated input_ids).

    Raises:
        ValueError: If no digits could be generated.
    """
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
    """Greedily decode an integer parameter value.

    Returns:
        Tuple of (parsed int, updated input_ids).

    Raises:
        ValueError: If no digits could be generated.
    """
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


def _finalize_string(body: str) -> str:
    """Unescape a decoded JSON string body, falling back to the raw body."""
    body = body.lstrip(" ")
    try:
        value: str = json.loads('"' + body + '"')
    except json.JSONDecodeError:
        value = body
    return value


def _gen_string(model: Small_LLM_Model, vocab: Vocab, ts: _TokenSets,
                input_ids: list[int], on_token: Stream | None = None
                ) -> tuple[str, list[int]]:
    """Greedily decode a JSON string parameter value, respecting escapes.

    Returns:
        Tuple of (unescaped string, updated input_ids).
    """
    body = ""
    state = 0
    for _ in range(_MAX_TOKENS):
        valid, enders, conts = ts.string_options(state)
        if not valid:
            break
        logits = model.get_logits_from_input_ids(input_ids)
        next_id = _argmax(_mask(logits, valid))
        input_ids.append(next_id)
        if next_id in enders:
            _stream(on_token, enders[next_id], "green")
            body += enders[next_id]
            return _finalize_string(body), input_ids
        piece = vocab.decode_token(next_id)
        _stream(on_token, piece, "green")
        body += piece
        state = conts[next_id]
    input_ids += tokenize(vocab, '"')
    return _finalize_string(body), input_ids


def _gen_boolean(model: Small_LLM_Model, vocab: Vocab,
                 input_ids: list[int], on_token: Stream | None = None
                 ) -> tuple[bool, list[int]]:
    """Greedily decode a boolean parameter value.

    Returns:
        Tuple of (parsed bool, updated input_ids).

    Raises:
        ValueError: If "true"/"false" can't be completed within the cap.
    """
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
    """Constrained-decode a full function call from the model.

    Streams the fixed JSON scaffold and calls the per-type generators
    for the function name and each parameter value.

    Args:
        model: Model to query for next-token logits.
        vocab: Vocabulary for encoding/decoding tokens.
        functions: Available function definitions.
        prompt_ids: Token ids of the prompt so far.
        on_token: Optional callback invoked with each generated text piece.

    Returns:
        Dict with "name" and "parameters" keys.
    """
    fn_names = [f.name for f in functions]
    ts = _TokenSets.from_vocab(vocab)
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
