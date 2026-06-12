# *************************************************************************** #
#                                                                             #
#                                                         :::      ::::::::   #
#   __main__.py                                         :+:      :+:    :+:   #
#                                                     +:+ +:+         +:+     #
#   By: mtaheri <mtaheri@student.42istanbul.com.tr> +#+  +:+       +#+        #
#                                                 +#+#+#+#+#+   +#+           #
#   Created: 2026/04/19 11:44:21 by mtaheri            #+#    #+#             #
#   Updated: 2026/06/12 20:03:27 by mtaheri           ###   ########.fr       #
#                                                                             #
# *************************************************************************** #

import argparse
import sys
from pathlib import Path
from src.pipeline import run


def parse_args() -> argparse.Namespace:
    m = "This project has been created as part of the 42 curriculum by mtaheri"
    parser = argparse.ArgumentParser(epilog=m)
    parser.add_argument("--functions_definition",
                        type=Path,
                        default=Path("data/input/functions_definition.json"),
                        help="Path to functions definition JSON")
    parser.add_argument("--input",
                        type=Path,
                        default=Path("data/input/function_calling_tests.json"),
                        help="Path to test prompts JSON")
    parser.add_argument("--output",
                        type=Path,
                        default=Path(
                            "data/output/function_calling_results.json"),
                        help="Path for output JSON")
    parser.add_argument("--model",
                        type=str,
                        default="Qwen/Qwen3-0.6B",
                        help="HuggingFace model ID (default: Qwen/Qwen3-0.6B)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args.functions_definition, args.input, args.output, args.model)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
