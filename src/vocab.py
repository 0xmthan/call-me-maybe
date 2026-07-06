# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   vocab.py                                            :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/05/10 22:54:13 by mtaheri            #+#    #+#             #
#   Updated: 2026/07/06 15:00:49 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

from collections import defaultdict
from pathlib import Path
from pydantic import BaseModel, Field, model_validator
from llm_sdk import Small_LLM_Model
from src.io_utils import read_json


def _decode_token(token: str) -> str:
    """Convert a raw BPE/SentencePiece token into its display form."""
    # BPE: Ġ, SentencePiece: ▁
    return token.replace("Ġ", " ").replace("▁", " ")


class Vocab(BaseModel):
    """Vocabulary mapping tokens to ids, with a decoded-prefix index.

    Attributes:
        token_to_id: Mapping of raw token string to id.
        id_to_token: Reverse mapping, built automatically.
        prefix_index: Decoded prefix to ids of tokens starting with it.
    """

    token_to_id: dict[str, int]
    id_to_token: dict[int, str] = Field(default_factory=dict)
    prefix_index: dict[str, list[int]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _build_indexes(self) -> "Vocab":
        """Populate id_to_token and prefix_index from token_to_id."""
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}
        prefix_index: dict[str, list[int]] = defaultdict(list)
        for token_str, token_id in self.token_to_id.items():
            decoded = _decode_token(token_str)
            for i in range(1, len(decoded) + 1):
                prefix_index[decoded[:i]].append(token_id)
        self.prefix_index = dict(prefix_index)
        return self

    @classmethod
    def from_model(cls, model: Small_LLM_Model) -> "Vocab":
        """Build a Vocab from a model's vocabulary file.

        Args:
            model: Model to load the vocabulary file from.

        Returns:
            The constructed Vocab.
        """
        raw: dict[str, int] = read_json(Path(model.get_path_to_vocab_file()))
        return cls(token_to_id=raw)

    def decode_token(self, token_id: int) -> str:
        """Return the display string for a single token id."""
        token_str = self.id_to_token.get(token_id, "")
        return _decode_token(token_str)

    def encode(self, text: str) -> list[int]:
        """Greedily tokenize text using longest-match lookup.

        Args:
            text: Text to encode.

        Returns:
            List of token ids.
        """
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
        """Decode a list of token ids back into text."""
        return "".join(self.decode_token(i) for i in ids)

    def tokens_continuing_prefix(self, prefix: str) -> list[int]:
        """Find token ids whose decoded form matches or extends a prefix.

        Args:
            prefix: Prefix string to match against.

        Returns:
            List of matching token ids.
        """
        result = set(self.prefix_index.get(prefix, []))
        for i in range(1, len(prefix) + 1):
            sub = prefix[:i]
            if sub not in self.prefix_index:
                continue
            for tid in self.prefix_index[sub]:
                decoded = _decode_token(self.id_to_token.get(tid, ""))
                if prefix.startswith(decoded):
                    result.add(tid)
        return list(result)
