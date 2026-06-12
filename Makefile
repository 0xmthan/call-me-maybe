export HF_HOME := $(CURDIR)/.hf_cache
export HF_HUB_VERBOSITY=error

llm_sdk:
	@echo "Downloading llm_sdk from intra..."
	@curl -fsSL -o llm_sdk.zip "https://cdn.intra.42.fr/document/document/49874/llm_sdk.zip"
	@unzip -q llm_sdk.zip
	@rm -f llm_sdk.zip

data:
	@echo "Downloading data from intra..."
	@curl -fsSL -o data.zip "https://cdn.intra.42.fr/document/document/49873/data.zip"
	@unzip -q data.zip
	@rm -f data.zip

install: llm_sdk data
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true

iclean:
	rm -rf llm_sdk data

fclean: clean iclean
	rm -rf .venv .hf_cache

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

.PHONY: install run debug clean iclean fclean lint lint-strict