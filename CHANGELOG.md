# Changelog

## Unreleased

- CI workflow that runs `make check` on every push and pull request.
- README wording brought in line with `results/`: the speedup range, how the GPU and chip timings differ, what the
  PCC check covers, where quality was scored, and which statements have no file behind them. No measured number
  changed.

## 0.2.0

- Package layout: `photon/` (model and chip code), `scripts/` (no Tenstorrent hardware), `chip/` (needs chips).
- Command-line names match the README: `hierarchical`, `normal`, `--mode closed|fast`. The old names still work.
- Closed-loop is now the default mode everywhere.
- Test suite that runs without hardware (`make check`), including a test that every README number matches
  `results/`.
- `AGENTS.md`, contributing and security notes.
- No change to the model, the chip math, the weights or any measured number.

## 0.1.0

- First release: reference model, training, chip code for one and four chips, benchmarks, side-by-side demo,
  trained weights.
