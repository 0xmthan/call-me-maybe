# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   io_utils.py                                         :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/05/08 20:35:14 by mtaheri            #+#    #+#             #
#   Updated: 2026/07/06 15:00:28 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

import json
import sys
from pathlib import Path
from typing import Any
from pydantic import ValidationError
from src.models import FunctionCallRes, FunctionDefinition, Prompt


def read_json(path: Path) -> Any:
    """Read and parse a JSON file, exiting the process on failure.

    Args:
        path: Path to the JSON file.

    Returns:
        The parsed JSON content.
    """
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: file not found: {path}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: invalid JSON in {path}: {e}", file=sys.stderr)
        sys.exit(1)


def load_functions(path: Path) -> list[FunctionDefinition]:
    """Load and validate function definitions from a JSON file.

    Args:
        path: Path to the JSON file.

    Returns:
        List of validated function definitions.
    """
    try:
        return [FunctionDefinition.model_validate(item)
                for item in read_json(path)]
    except ValidationError as e:
        print(f"Error: schema mismatch in {path}: {e}", file=sys.stderr)
        sys.exit(1)


def load_prompts(path: Path) -> list[Prompt]:
    """Load and validate user prompts from a JSON file.

    Args:
        path: Path to the JSON file.

    Returns:
        List of validated prompts.
    """
    try:
        return [Prompt.model_validate(item) for item in read_json(path)]
    except ValidationError as e:
        print(f"Error: schema mismatch in {path}: {e}", file=sys.stderr)
        sys.exit(1)


def write_results(path: Path, results: list[FunctionCallRes]) -> None:
    """Write function-call results to a JSON file.

    Args:
        path: Destination path.
        results: Results to serialize.
    """
    try:
        with open(path, "w") as f:
            json.dump([r.model_dump() for r in results], f, indent=2)
    except OSError as e:
        print(f"Error: cannot write to {path}: {e}", file=sys.stderr)
        sys.exit(1)
