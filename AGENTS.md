# Guide for coding agents (and people in a hurry)

## What this repository is

A small hierarchical language model in two forms: a PyTorch reference (`photon/model.py`) and a TTNN version for
Tenstorrent Blackhole chips (`photon/tt_streams.py`). `README.md` has the measured results; `results/` has the raw
numbers behind every one of them.

## First command

```bash
pip install -e ".[dev]" && make check
```

Expected: `38 passed, 3 deselected` in under a minute, on any machine, no GPU and no Tenstorrent hardware. If this
fails, fix that before anything else.

## What needs what

| Folder | Needs | Notes |
|---|---|---|
| `tests/`, `make check` | CPU only | Safe to run any time |
| `scripts/prep_data.py` | CPU, about 4 GB of disk | Needs the two TinyStories text files, which you download yourself |
| `scripts/train.py` | One GPU for a real run (1 to 2 hours) | `--device cpu` works for a few steps |
| `scripts/eval_quality.py`, `scripts/bench_gpu.py` | One GPU | |
| `chip/*.py` | Blackhole chips and a built tt-metal tree | Start them with `./run_on_chips.sh` |

## Rules for the chip scripts

- Run **one at a time**. Each opens the chips for itself; a second one fails or hangs.
- They never reset or flash the chips. If a run hangs, stop the process; do not reach for a reset tool unasked.
- The first run compiles kernels and can take a few minutes before the first number appears.
- `chip/serve_tt.py` listens on 127.0.0.1 only and holds the chips until it is stopped.
- Tested on tt-metal commit `88318876`. On another commit, run
  `./run_on_chips.sh bench_tt.py --what check ...` (see the README) before trusting any speed.

## Names

The README and the command line say **hierarchical**, **normal**, **closed** and **fast**. The code and the result
files use older names. `photon/names.py` holds the mapping:

| README and command line | Code and result files |
|---|---|
| hierarchical | `photon`, class `Photon` |
| normal | `vanilla`, class `Vanilla` |
| closed-loop mode, `--mode closed` | `closed` |
| fast mode, `--mode fast` | `open` |
| weights trained for both modes | `photon_dual` |

## Changing things

- A number in the README must come from a file in `results/`. `tests/test_readme_numbers.py` fails if they drift.
- Do not edit files in `results/` by hand. They are outputs of the scripts.
- The chip code cannot be tested in CI. `tests/test_chip_code_imports.py` only proves it imports. Any change to
  `photon/tt_*.py` or `chip/` needs a `--what check` run on real chips before its numbers are quoted.
- Load checkpoints with `torch.load(..., weights_only=True)`.
- Formatting: black, line length 120.
