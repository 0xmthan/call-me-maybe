# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   vocab.py                                            :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/05/10 22:54:13 by mtaheri            #+#    #+#             #
#   Updated: 2026/06/12 20:32:44 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

from collections import defaultdict
from pathlib import Path
from llm_sdk import Small_LLM_Model
from src.io_utils import read_json


def _decode_token(token: str) -> str:
    # BPE uses Ġ (GPT-2 style), SentencePiece uses ▁ — handle both
    return token.replace("Ġ", " ").replace("▁", " ")


def _load_vocab(model: Small_LLM_Model) -> dict[str, int]:
    data = read_json(Path(model.get_path_to_tokenizer_file()))
    vocab_raw = data["model"]["vocab"]
    # BPE: vocab is {token: id}; Unigram: vocab is [[token, score], ...]
    if isinstance(vocab_raw, dict):
        return vocab_raw
    return {token: idx for idx, (token, _) in enumerate(vocab_raw)}


class Vocab:
    def __init__(self, model: Small_LLM_Model) -> None:
        raw: dict[str, int] = _load_vocab(model)
        self.token_to_id: dict[str, int] = raw
        self.id_to_token: dict[int, str] = {v: k for k, v in raw.items()}
        self._prefix_index: dict[str, list[int]] = defaultdict(list)
        for token_str, token_id in raw.items():
            decoded = _decode_token(token_str)
            for i in range(1, len(decoded) + 1):
                self._prefix_index[decoded[:i]].append(token_id)

    def decode_token(self, token_id: int) -> str:
        token_str = self.id_to_token.get(token_id, "")
        return _decode_token(token_str)

    def tokens_continuing_prefix(self, prefix: str) -> list[int]:
        result = set(self._prefix_index.get(prefix, []))
        for i in range(1, len(prefix) + 1):
            sub = prefix[:i]
            if sub not in self._prefix_index:
                continue
            for tid in self._prefix_index[sub]:
                decoded = _decode_token(self.id_to_token.get(tid, ""))
                if prefix.startswith(decoded):
                    result.add(tid)
        return list(result)
