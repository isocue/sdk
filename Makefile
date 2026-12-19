.PHONY: test
test:
	uv run pytest -q && uv run lane0-audit --help >/dev/null
