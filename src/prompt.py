# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   prompt.py                                           :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/06/08 19:40:35 by mtaheri            #+#    #+#             #
#   Updated: 2026/07/06 15:00:44 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

from src.models import FunctionDefinition
from src.vocab import Vocab


def tokenize(vocab: Vocab, text: str) -> list[int]:
    """Encode text into token ids.

    Args:
        vocab: Vocabulary used for encoding.
        text: Text to tokenize.

    Returns:
        List of token ids.
    """
    return vocab.encode(text)


def build_prompt(user_query: str, functions: list[FunctionDefinition]) -> str:
    """Build the instruction prompt listing available functions.

    Args:
        user_query: The user's natural-language request.
        functions: Function definitions available to the model.

    Returns:
        The full prompt text to send to the model.
    """
    lines = ["You are a function-calling assistant. "
             "Given a user request, select the correct function and output "
             "only a JSON object with the function name and its arguments. "
             "For regex parameters, use standard Python regex syntax "
             r"(e.g. \d+ for digits, [aeiou] for vowels, \w+ for words).",
             "Copy every string argument verbatim from the request, character "
             "for character. Inside a JSON string a double quote must be "
             r'escaped as \", so the text  Say "hi" {x}  becomes  '
             r'"Say \"hi\" {x}".',
             "",
             "Available functions:"]
    for fn in functions:
        params = ", ".join(f"{pname}: {pdef.type}"
                           for pname, pdef in fn.parameters.items())
        lines.append(f"- {fn.name}({params}): {fn.description}")
    lines += ["", f"User request: {user_query}", "", "JSON output:"]
    return "\n".join(lines)


def tokenize_prompt(vocab: Vocab, user_query: str,
                    functions: list[FunctionDefinition]) -> list[int]:
    """Build and tokenize the prompt for a user query.

    Args:
        vocab: Vocabulary used for encoding.
        user_query: The user's natural-language request.
        functions: Function definitions available to the model.

    Returns:
        List of token ids for the prompt.
    """
    return tokenize(vocab, build_prompt(user_query, functions))
