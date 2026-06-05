.PHONY: install test run run-cpu clean help

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Install with dev deps
	pip install -e ".[dev]"
	python3 -m spacy download fr_core_news_sm

test: ## Run tests
	pytest tests/ -v

run: ## Full pipeline (GPU)
	python3 -m intertextmigra --config configs/default.yaml

run-cpu: ## CPU-only modules
	python3 -m intertextmigra --modules iaa lexical pos context hybrid analysis --no-gpu

clean: ## Remove results
	rm -rf results/ logs/ __pycache__
