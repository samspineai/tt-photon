# Contributing

Issues and pull requests are welcome.

1. `pip install -e ".[dev]"` and `make check` must pass. It needs no special hardware.
2. If you change the chip code (`photon/tt_*.py`, `chip/`), say which tt-metal commit and which card you ran it on,
   and include the output of `./run_on_chips.sh bench_tt.py --what check ...`.
3. New numbers go in `results/` as the JSON the scripts write, and the README quotes them from there.
4. Report results that did not work, too. The fast decode mode is in this repository as a measured negative result.

Format with black (line length 120).
