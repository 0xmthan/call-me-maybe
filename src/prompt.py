# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   prompt.py                                           :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/06/08 19:40:35 by mtaheri            #+#    #+#             #
#   Updated: 2026/06/08 23:03:51 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

from llm_sdk import Small_LLM_Model
from src.models import FunctionDefinition


def build_prompt(user_query: str, functions: list[FunctionDefinition]) -> str:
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
    return "\n".join(lines)


def tokenize_prompt(model: Small_LLM_Model, user_query: str,
                    functions: list[FunctionDefinition]) -> list[int]:
    prompt = build_prompt(user_query, functions)
    # print(prompt)
    tokens: list[int] = (model.encode(prompt)[0].tolist())
    return tokens
