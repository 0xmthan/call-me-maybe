# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   prompt.py                                           :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/06/08 19:40:35 by mtaheri            #+#    #+#             #
#   Updated: 2026/07/03 04:05:20 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

from src.models import FunctionDefinition
from src.vocab import Vocab


def tokenize(vocab: Vocab, text: str) -> list[int]:
    return vocab.encode(text)


def build_prompt(user_query: str, functions: list[FunctionDefinition]) -> str:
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
    return tokenize(vocab, build_prompt(user_query, functions))
