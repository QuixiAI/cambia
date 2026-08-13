# `make verify` is the full local gate, run on the training machine per stage:
# lint + format + the whole test suite, INCLUDING the tk_torch kernel-parity tests
# once they exist (those need full Xcode + MetalToolchain and do not run in CI —
# amendment §5). CI runs the eager-only subset.

.PHONY: verify lint test

verify: lint test

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest
