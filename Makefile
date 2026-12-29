# Director Engine — developer commands. The repo path may contain spaces: every path is quoted.
# Usage: make setup | dev | backend | frontend | test | lint | types | golden | licenses | assets | eval-ev1 | eval-ev2

VENV     := $(CURDIR)/.venv
PY       := "$(VENV)/bin/python"
BACKEND  := "$(CURDIR)/backend"
FRONTEND := "$(CURDIR)/frontend"
PROVIDER ?= mock
LIMIT    ?=
EVAL_ARGS = --provider $(PROVIDER) $(if $(LIMIT),--limit $(LIMIT),)

# Python files outside backend/app that are typed and linted
PY_EXTRA := ../scripts ../eval/scorer.py ../assets_library/build_library.py ../assets_library/tools

export UV_PROJECT_ENVIRONMENT := $(VENV)

.PHONY: help setup dev backend frontend test test-backend test-frontend lint types golden licenses assets \
        eval-ev1 eval-ev2

help:
	@grep -E '^[a-z0-9-]+:.*?## ' $(firstword $(MAKEFILE_LIST)) | sed 's/:.*## /\t/'

setup: ## Install Python (uv, dev extra) and JS (npm ci) dependencies
	cd $(BACKEND) && uv sync --extra dev
	cd $(FRONTEND) && npm ci

dev: ## Backend (uvicorn :8000, reload) and frontend (vite :5173) together
	$(MAKE) -j2 backend frontend

backend: ## FastAPI dev server on :8000
	cd $(BACKEND) && $(PY) -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

frontend: ## Vite dev server on :5173 (proxies /api and /ws to :8000)
	cd $(FRONTEND) && npm run dev

test: test-backend test-frontend ## pytest (without Blender tests) + vitest

test-backend:
	cd $(BACKEND) && $(PY) -m pytest -q -m "not blender"

test-frontend:
	cd $(FRONTEND) && npm test

lint: ## ruff (check + format), mypy --strict, eslint, tsc
	cd $(BACKEND) && $(PY) -m ruff check . $(PY_EXTRA)
	cd $(BACKEND) && $(PY) -m ruff format --check . $(PY_EXTRA)
	cd $(BACKEND) && $(PY) -m mypy app $(PY_EXTRA)
	cd $(FRONTEND) && npm run lint
	cd $(FRONTEND) && npm run typecheck

types: ## Export JSON Schemas from Pydantic and generate the TS types
	$(PY) scripts/export_schema.py
	cd $(FRONTEND) && npm run gen:types

golden: ## Regenerate camera/transform golden vectors
	$(PY) scripts/gen_golden_vectors.py

licenses: ## Dependency license scan (FR-PLT-10) + self-test on a fake NC dependency
	$(PY) scripts/license_scan.py
	$(PY) scripts/license_scan.py --self-test

assets: ## Rebuild the procedural asset library and run the metadata check (FR-AST-04)
	$(PY) assets_library/build_library.py
	$(PY) scripts/check_assets.py

eval-ev1: ## EV-1 generation metrics -> eval/reports/ (PROVIDER=mock LIMIT=)
	$(PY) eval/scorer.py --suite ev1 $(EVAL_ARGS)

eval-ev2: ## EV-2 edit metrics -> eval/reports/ (PROVIDER=mock LIMIT=)
	$(PY) eval/scorer.py --suite ev2 $(EVAL_ARGS)
