_This project has been created as part of the 42 curriculum by mtaheri._

## call-me-maybe v1.4

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if you don't have it, then run:

```sh
make install
make run
```

## Resources
- [argparse docs](https://docs.python.org/3/library/argparse.html) (used for geting/parsing the args)
- [Qwen/Qwen3-0.6B - huggingface](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Byte-Pair Encoding tokenization - huggingface](https://huggingface.co/learn/llm-course/chapter6/5)
- [Claude](https://claude.ai/) by Anthropic — AI assistant used during development for learning concepts (BPE tokenization, constrained decoding, logit masking, how LLM generation works token-by-token), and answering questions about the Qwen3 model and tokenizer internals. Also generated a `TODO.md` for staying on track. Code was mostly handwritten.