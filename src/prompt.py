# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   prompt.py                                           :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/06/08 19:40:35 by mtaheri            #+#    #+#             #
#   Updated: 2026/06/12 22:05:46 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

from src.models import FunctionDefinition
from src.vocab import Vocab


def tokenize(vocab: Vocab, text: str) -> list[int]:
    return vocab.encode(text)


def tokenize_prompt(vocab: Vocab, user_query: str,
                    functions: list[FunctionDefinition]) -> list[int]:
    lines = ["You are a function-calling assistant. "
             "Given a user request, select the correct function and output "
             "only a JSON object with the function name and its arguments.",
             "",
             "Available functions:"]
    for fn in functions:
        params = ", ".join(f"{pname}: {pdef.type}"
                           for pname, pdef in fn.parameters.items())
        lines.append(f"- {fn.name}({params}): {fn.description}")
    lines += ["", f"User request: {user_query}", "", "JSON output:"]
    return tokenize(vocab, "\n".join(lines))
