export HF_HOME := $(CURDIR)/.hf_cache
export UV_CACHE_DIR := $(CURDIR)/.uv_cache
export HF_HUB_VERBOSITY=error

MOULINETTE_DIR := $(CURDIR)/moulinette/moulinette
DATA_DIR := $(MOULINETTE_DIR)/data

install:
	uv sync

run:
	uv run python -m src $(ARGS)

debug:
	uv run python -m pdb -m src

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .mypy_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true

fclean: clean
	rm -rf .venv .hf_cache .uv_cache moulinette

install-moulinette:
	@curl -L https://cdn.intra.42.fr/document/document/49872/moulinette.zip -o moulinette.zip
	@unzip -o moulinette.zip -d moulinette
	@rm -f moulinette.zip
	@cd $(MOULINETTE_DIR) && uv sync

moulinette:
	@cd $(MOULINETTE_DIR) && uv run python -m moulinette prepare_exercises --set private
	@uv run python -m src -f $(DATA_DIR)/input/functions_definition.json -i $(DATA_DIR)/input/function_calling_tests.json -o $(DATA_DIR)/output/function_calling_results.json
	@cd $(MOULINETTE_DIR) && uv run python -m moulinette grade_student_answers --set private --student_answer_path $(DATA_DIR)/output/function_calling_results.json

lint:
	uv run flake8 .
	uv run mypy . --exclude 'llm_sdk|moulinette' --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --exclude 'llm_sdk|moulinette' --strict

.PHONY: install run debug clean fclean lint lint-strict install-moulinette moulinette