# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   io_utils.py                                         :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/05/08 20:35:14 by mtaheri            #+#    #+#             #
#   Updated: 2026/06/12 17:46:26 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

import json
import sys
from pathlib import Path
from typing import Any
from pydantic import ValidationError
from src.models import FunctionCallRes, FunctionDefinition, Prompt


def read_json(path: Path) -> Any:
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
    try:
        return [FunctionDefinition.model_validate(item)
                for item in read_json(path)]
    except ValidationError as e:
        print(f"Error: schema mismatch in {path}: {e}", file=sys.stderr)
        sys.exit(1)


def load_prompts(path: Path) -> list[Prompt]:
    try:
        return [Prompt.model_validate(item) for item in read_json(path)]
    except ValidationError as e:
        print(f"Error: schema mismatch in {path}: {e}", file=sys.stderr)
        sys.exit(1)


def write_results(path: Path, results: list[FunctionCallRes]) -> None:
    try:
        with open(path, "w") as f:
            json.dump([r.model_dump() for r in results], f, indent=2)
    except OSError as e:
        print(f"Error: cannot write to {path}: {e}", file=sys.stderr)
        sys.exit(1)
