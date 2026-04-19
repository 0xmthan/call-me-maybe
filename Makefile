.PHONY: install run debug clean fclean lint lint-strict

export HF_HOME := $(CURDIR)/.hf_cache

install:
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -c continue -m src

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true

fclean: clean
	rm -rf .venv .hf_cache

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict