# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   models.py                                           :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/05/08 20:23:25 by mtaheri            #+#    #+#             #
#   Updated: 2026/06/15 10:52:37 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

from pydantic import BaseModel


class FunctionParameter(BaseModel):
    type: str


class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, FunctionParameter]
    returns: FunctionParameter


class Prompt(BaseModel):
    prompt: str


class FunctionCallRes(BaseModel):
    prompt: str
    name: str
    parameters: dict[str, str | bool | int | float]
