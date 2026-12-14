.PHONY: help sync test vendor eval-parent dev-split caa deploy-repl smoke eval-blind audit

help:
	@echo "Available targets:"
	@echo "  make sync         - Sync Python 3.12 environment via uv"
	@echo "  make test         - Run pytest unit tests"
	@echo "  make vendor       - Vendor frozen assets from /Users/dan/whose-west (run from host terminal)"
	@echo "  make eval-parent  - Reproduce whose-west Qwen3.5-4B parent & prompt-steering calibration"
	@echo "  make dev-split    - Build strictly battery-disjoint dev_pilot.jsonl & val_pilot.jsonl"
	@echo "  make caa          - Step 1 (Gate 0): Run multi-layer weight-folded CAA on Modal L4"
	@echo "  make deploy-repl  - Step 2: Deploy stateful Modal L4 WSP REPL"
	@echo "  make smoke        - Step 2: Run 5-turn smoke test against Modal REPL"
	@echo "  make eval-blind   - Step 4: Single-shot blinded P1-P6 evaluation (post v1-prereg only)"
	@echo "  make audit        - Step 5: Blinded Phase 3 mechanistic & isolation audits"

sync:
	uv sync

test:
	uv run pytest -q

vendor:
	bash scripts/vendor_from_whose_west.sh

eval-parent:
	uv run python -m eval.verify_parent

dev-split:
	uv run python -m scripts.make_pilot_split

caa:
	uv run modal run baselines/caa.py

deploy-repl:
	uv run modal deploy harness/modal_repl.py

smoke:
	@echo "Run: uv run python -m scripts.smoke_repl --endpoint-url <URL_FROM_MAKE_DEPLOY_REPL>"

eval-blind:
	uv run modal run eval/run_eval.py

audit:
	uv run python -m audit.anatomy
	uv run python -m audit.convergence
	uv run modal run audit/dissociation.py
