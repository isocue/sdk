.PHONY: test check-slow build-check js-check

# Fast tier (< 5 s): every unit invariant; no network, no real weights.
test:
	uv run pytest -q -m "not slow and not integration" && uv run lane0-audit --help >/dev/null

# Opt-in: real Silero v5 ONNX via ISOCUE_WEIGHTS_DIR (offline) or a SHA-256-verified download.
check-slow:
	uv run pytest -q -m slow

# Build sdist + wheel into a throwaway dir and smoke-test a fresh-venv install (nothing is left in the repo).
build-check:
	@tmp=$$(mktemp -d) && trap 'rm -rf "$$tmp"' EXIT && \
	uv build -q --out-dir "$$tmp/dist" && \
	uv venv -q "$$tmp/venv" && \
	uv pip install -q --python "$$tmp/venv/bin/python" "$$tmp"/dist/*.whl && \
	"$$tmp/venv/bin/lane0-audit" --help >/dev/null && \
	"$$tmp/venv/bin/python" -c "import isocue.audio, isocue.stream, isocue.weights, isocue.voice_rcs, isocue.plugins.livekit" && \
	echo "[OK] sdist + wheel build; fresh-venv install runs lane0-audit and imports the kernels"

# npm packages: reproducible install, build, runtime smoke check, and tarball listing without publishing.
js-check:
	cd js && npm ci --no-audit --no-fund && npm pack --dry-run
	cd js-unscoped && npm ci --no-audit --no-fund && npm pack --dry-run && \
	node --input-type=module -e 'import * as m from "./dist/index.js"; if (m.SCHEMA !== "tables@1" || m.UNREAD_REASONS.length !== 17 || !m.isUnreadReason("SILENCE") || m.isUnreadReason("NOPE")) process.exit(1);'
