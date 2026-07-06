# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   models.py                                           :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/05/08 20:23:25 by mtaheri            #+#    #+#             #
#   Updated: 2026/07/06 15:00:34 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

from pydantic import BaseModel


class FunctionParameter(BaseModel):
    """Type descriptor for a function parameter or return value."""

    type: str


class FunctionDefinition(BaseModel):
    """Schema for a callable function exposed to the LLM.

    Attributes:
        name: Function name.
        description: Natural-language description of the function.
        parameters: Mapping of parameter name to its type descriptor.
        returns: Type descriptor of the return value.
    """

    name: str
    description: str
    parameters: dict[str, FunctionParameter]
    returns: FunctionParameter


class Prompt(BaseModel):
    """A single user request to be resolved to a function call."""

    prompt: str


class FunctionCallRes(BaseModel):
    """Result of resolving a prompt to a function call.

    Attributes:
        prompt: The original user request.
        name: Name of the selected function.
        parameters: Argument values extracted for the function.
    """

    prompt: str
    name: str
    parameters: dict[str, str | bool | int | float]
