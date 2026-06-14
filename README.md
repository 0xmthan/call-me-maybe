*This project has been created as part of the 42 curriculum by mtaheri.*

# call-me-maybe v1.5

**call-me-maybe** is a function-calling pipeline built on top of a small language model (default: Qwen3-0.6B via `llm_sdk`). Given a natural-language user request and a set of function definitions, the program selects the correct function and extracts its arguments... producing a structured JSON output guaranteed to be schema-valid.

The core challenge is that a vanilla LLM generates free-form text and can hallucinate function names or produce malformed JSON. This project solves that with **constrained decoding**: at each generation step, only the tokens that produce a structurally valid and schema-conforming continuation are allowed. The result is a deterministic, always-valid function call.. without any post-processing or retry logic.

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
  -m Qwen/Qwen3-0.6B \
  -v
```

All flags support both short and long forms:

| Short | Long                     | Default                                     | Description                               |
|---    |---                       |---                                          |---                                        |
| `-f`  | `--functions_definition` | `data/input/functions_definition.json`      | Path to functions definition JSON         |
| `-i`  | `--input`                | `data/input/function_calling_tests.json`    | Path to test prompts JSON                 |
| `-o`  | `--output`               | `data/output/function_calling_results.json` | Path for output JSON                      |
| `-m`  | `--model`                | `Qwen/Qwen3-0.6B`                           | HuggingFace model ID                      |
| `-v`  | `--visualize`            | false                                       | Stream tokens as they are being generated |

`--model` accepts any causal-LM model ID from the Hugging Face Hub that ships with a `tokenizer.json` (BPE and SentencePiece models are both supported).

### Tested models

| Model                                                                             | Size    | Notes                           |
|---                                                                                |---      |---                              |
| [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B)                       | ~1 GB   | Default                         |
| [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B)                       | ~4 GB   | Stronger reasoning              |
| [`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | ~270 MB | Fastest, lowest RAM, bad output |

### Other targets

| Target        | Description                                          |
|---            |---                                                   |
| `make debug`  | Run under `pdb` for step-through debugging           |
| `make lint`   | Run `flake8` + `mypy`                                |
| `make clean`  | Remove `__pycache__`, `.mypy_cache`, `.pytest_cache` |
| `make fclean` | `clean` + delete `.venv` and `.hf_cache`             |

## Resources
- [argparse docs](https://docs.python.org/3/library/argparse.html) (used for geting/parsing the args)
- [Qwen/Qwen3-0.6B - huggingface](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Byte-Pair Encoding tokenization - huggingface](https://huggingface.co/learn/llm-course/chapter6/5)
- [Logits and next-token prediction](https://huggingface.co/learn/llm-course/chapter1/6)
- [Hugging Face `hf_hub_download`](https://huggingface.co/docs/huggingface_hub/guides/download)
- [Claude](https://claude.ai/)

AI assistant used during development for learning concepts (BPE tokenization, constrained decoding, logit masking, how LLM generation works token-by-token), and answering questions about the Qwen3 model and tokenizer internals. Also generated a todo list for staying on track. Code was mostly handwritten.