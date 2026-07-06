*This project has been created as part of the 42 curriculum by mtaheri.*

# call-me-maybe v1.5

## Description

Function-calling pipeline for small LLMs. Given a natural-language prompt and a set of function definitions, it selects the right function and extracts typed arguments as guaranteed-valid JSON... using constrained decoding, not prompting tricks.

## Algorithm

At each generation step the decoder:

1. Gets logits for all vocab tokens from the LLM
2. Masks every token that would break the schema (sets logit to `-inf`)
3. Takes argmax over the remaining valid tokens

Each field type has its own constraint:

- **name** — tokens that continue a known function name (via prefix index)
- **number** — tokens consisting only of `0-9 . e E + -`
- **string** — no unescaped `"` mid-value; ends when the model picks a token ending with `"`
- **boolean** — tokens spelling `true` or `false`
- **scaffold** — fixed JSON structure is force-fed via `Vocab.encode()`, the model never chooses it

## Design Decisions

- **Custom `Vocab` class** — reads `tokenizer.json` directly via `get_path_to_vocab_file()`. Builds a prefix index at init for fast name-constraint lookups without using the SDK's `encode`/`decode`.
- **Scaffold injection** — JSON structure tokens are injected deterministically, so the model never has to generate them and can't corrupt them.
- **No retry logic** — constraints make invalid output structurally impossible on the first pass.
- **Pydantic models** — `FunctionDefinition` and `ParameterDefinition` validate all input JSON at load time.

## Performance

- **JSON validity**: 100% — invalid output is structurally impossible
- **Function selection**: ~95%+ on standard cases with Qwen3-0.6B
- **Speed**: ~2–5s per prompt on CPU; full test suite under 5 minutes

## Challenges

- **BPE token boundaries** — `fn_add_numbers` splits across multiple tokens. Solved with a prefix index tracking which token IDs continue any partial name.
- **Number termination** — no explicit end token. Solved by checking if the unconstrained argmax would exit the numeric token set.
- **String repetition loops** — models can repeat substrings indefinitely. Solved with a repetition-detection check before each step.

## Instructions

### Prerequisites

- Python **≥ 3.10**
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (handles the virtual environment and dependencies)

The first `make run` will download the model weights from Hugging Face. They are cached under `.hf_cache/` so subsequent runs are instant.

### Installation

```sh
make install
```

This creates a `.venv` and installs all dependencies (including `llm_sdk`).

### Running

```sh
make run
```

By default the pipeline reads from `data/input/functions_definition.json` and `data/input/function_calling_tests.json`, and writes results to `data/output/function_calling_results.json` (created automatically).

To pass arguments, use the `ARGS` variable with `make run`:

```sh
make run ARGS="-v -m Qwen/Qwen3-1.7B"
```

Or invoke directly:

```sh
uv run python -m src \
  -f path/to/functions.json \
  -i path/to/tests.json \
  -o path/to/results.json \
  -m Qwen/Qwen3-1.7B \
  -v

# Step-by-step demo
make run ARGS="-d \"whats 29932+443252\""
```

### Flags

| Short | Long                     | Default                                     | Description                         |
|---    |---                       |---                                          |---                                  |
| `-f`  | `--functions_definition` | `data/input/functions_definition.json`      | Path to functions definition JSON   |
| `-i`  | `--input`                | `data/input/function_calling_tests.json`    | Path to test prompts JSON           |
| `-o`  | `--output`               | `data/output/function_calling_results.json` | Path for output JSON                |
| `-m`  | `--model`                | `Qwen/Qwen3-0.6B`                           | HuggingFace model ID                |
| `-v`  | `--visualize`            | false                                       | Stream tokens as they are generated |
| `-d`  | `--demo`                 | —                                           | Run step-by-step walkthrough        |

### Tested Models

| Model                                                                             | Size    | Notes                           |
|---                                                                                |---      |---                              |
| [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B)                       | ~1.5 GB | Default                         |
| [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B)                       | ~4 GB   | Stronger reasoning              |
| [`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | ~270 MB | Fastest, lowest RAM, bad output |

### Make Targets

| Target        | Description                                          |
|---            |---                                                   |
| `make debug`  | Run under `pdb`                                      |
| `make lint`   | Run `flake8` + `mypy`                                |
| `make clean`  | Remove `__pycache__`, `.mypy_cache`, `.pytest_cache` |
| `make fclean` | `clean` + delete `.venv` and `.hf_cache`             |

## Resources
- [argparse docs](https://docs.python.org/3/library/argparse.html) (used for geting/parsing the args)
- [Qwen/Qwen3-0.6B - huggingface](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Byte-Pair Encoding tokenization - huggingface](https://huggingface.co/learn/llm-course/chapter6/5)
- [Logits and next-token prediction](https://huggingface.co/learn/llm-course/chapter1/6)
- [Hugging Face `hf_hub_download`](https://huggingface.co/docs/huggingface_hub/guides/download)
- [Claude](https://claude.ai/) — used to understand BPE tokenization internals, constrained decoding concepts, logit masking, and how token-by-token LLM generation works. Code was mostly written by hand... AI was used for learning and clarification. Docstrings were written with Claude.
