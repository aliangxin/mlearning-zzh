.PHONY: sync hooks lint format format-check test check demo

sync:
	uv sync --frozen --extra dev

hooks:
	uv run pre-commit install

lint:
	uv run ruff check .

format:
	uv run ruff format .

format-check:
	uv run ruff format --check .

test:
	uv run pytest -q

check: lint format-check test

demo:
	uv run fabric-defect make-demo-data
	uv run fabric-defect train --config configs/demo.yaml --output outputs/demo
	uv run fabric-defect evaluate --model outputs/demo/model.joblib --output outputs/demo/test_metrics.json
