# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   vocab.py                                            :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/05/10 22:54:13 by mtaheri            #+#    #+#             #
#   Updated: 2026/06/12 22:11:54 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

from collections import defaultdict
from pathlib import Path
from llm_sdk import Small_LLM_Model
from src.io_utils import read_json


def _decode_token(token: str) -> str:
    # BPE: Ġ, SentencePiece: ▁
    return token.replace("Ġ", " ").replace("▁", " ")


class Vocab:
    def __init__(self, model: Small_LLM_Model) -> None:
        raw: dict[str, int] = read_json(Path(model.get_path_to_vocab_file()))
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

    def encode(self, text: str) -> list[int]:
        encoded = text.replace(" ", "Ġ")
        result = []
        i = 0
        while i < len(encoded):
            j = len(encoded)
            while j > i:
                if encoded[i:j] in self.token_to_id:
                    result.append(self.token_to_id[encoded[i:j]])
                    i = j
                    break
                j -= 1
            else:
                i += 1
        return result

    def decode(self, ids: list[int]) -> str:
        return "".join(self.decode_token(i) for i in ids)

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
