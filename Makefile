.PHONY: check test-all
# No hardware needed. About 20 seconds on a laptop.
check:
	python -m pytest -q -m "not slow"

# Also builds the paper's 600M and 1.2B shapes to compare parameter counts (about 8 GB of RAM).
test-all:
	python -m pytest -q
