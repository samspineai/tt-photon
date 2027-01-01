# tt-photon

[![checks](https://github.com/samspineai/tt-photon/actions/workflows/ci.yml/badge.svg)](https://github.com/samspineai/tt-photon/actions/workflows/ci.yml)

A small hierarchical language model in the style of Fujitsu's [PHOTON](https://arxiv.org/abs/2512.20687), trained
from scratch on TinyStories and running on **Tenstorrent Blackhole chips** with TTNN, next to a normal transformer of
the same size. Everything is measured: text quality, speed on one and four chips, and speed on one GPU.

This is an independent reimplementation from the paper. It is not affiliated with Fujitsu and uses none of their
code or weights (none were public when this was written).

![Side-by-side demo: the same prompt continued by both models on one chip](media/demo.gif)

*Both models continuing a typed prompt on one Blackhole chip. Playback is slowed 4 times so it can be followed; the
tokens/s and seconds shown are the real ones measured on the chip. A sharper copy is in
[media/demo.mp4](media/demo.mp4).*

## What this shows

1. A 61M-parameter hierarchical model writes readable stories on the chips about **3 to 3.7 times faster** than a
   59M-parameter normal transformer (3.0 for the trained models, 3.6 to 3.7 in the timing runs), for a moderate loss
   in text quality (perplexity 4.07 against 3.02, scored in PyTorch, not on the chips).
2. The paper's fully parallel decode (16 tokens per cycle) is faster still, but at this scale it **breaks the text**
   (perplexity about 10). We keep it in the repo as a measured negative result.
3. A GPU gets the same kind of speedup from the hierarchy. With enough parallel streams one GPU is ahead of four
   chips. This repo is not a "chips beat GPUs" claim.

## The model

Two levels with chunks of 4, as in the paper: an encoder over 4-token units, an encoder over groups of 4 units
(16 tokens), and two small local decoders that turn the top state back into units and then tokens. Each of the four
stacks has 4 layers, so one 16-token cycle costs far fewer layer passes than 16 steps of a 16-layer model.

Size used here ("tiny"): width 512, feed-forward 1536, 8 heads of 64, rotary positions, 4,096-piece BPE vocabulary.

Two ways to decode with the same weights:

| Mode | How it writes | Status |
|---|---|---|
| **Closed-loop** (`--mode closed`) | 4 tokens at a time. Each unit is encoded as soon as it is written, and the upper decoder reads those true states. | Recommended |
| **Fast** (`--mode fast`) | 16 tokens per cycle. The four units of a cycle are written without seeing each other's tokens. This is the paper's parallel decode. | Poor text at this scale |

The closed-loop mode is our own wiring and is not from the paper. The published weights are trained on both losses
at once (`--model hierarchical`), with a learned flag that tells the model which mode it is in.

## Text quality

Scored on the same 2,048 held-out windows of TinyStories, positions 16 to 511. "Judge" is how surprised the normal
model is by each model's greedy continuations of 256 story openings (lower means more natural; real text scores 1.08).
These scores come from the PyTorch models on a GPU. Quality was not scored at the chips' precision; how closely the
chips follow PyTorch is under [Speed on the chips](#speed-on-the-chips).

| Model | Parameters | Perplexity | Judge | Repeated 4-grams |
|---|---:|---:|---:|---:|
| Normal 16-layer transformer | 58.7M | 3.02 | 0.42 | 0.49 |
| Hierarchical, closed-loop | 61.4M | 4.07 | 0.64 | 0.54 |
| Hierarchical, fast mode | 61.4M | 9.81 | 3.00 | 0.61 |

In fast mode the loss is concentrated on the first token of the second, third and fourth unit of each cycle (4.1 to
4.9 nats against about 1.5 elsewhere): those tokens are written blind. A model trained only for fast mode does no
better (perplexity 10.4).

All three models: 8,000 steps, batch 128, 512 tokens, the same data order and seed. One training run takes 1.1 to 2
hours on one GPU.

Same prompt, all three written on the chips:

> **Closed-loop:** Max loved to play with his ball. One day, Max saw a big tree with a lot of leaves. He wanted to
> play with the leaves, so he ran to the tree. Max started to scatter the leaves with his paws.
>
> **Normal:** Max loved to play with his ball. One day, Max saw a big tree with a hole in it. He thought it would be
> fun to put his ball in the hole. Max put his ball in the hole and went to play.
>
> **Fast mode:** Max loved to play with his ball. One day,, Max saw a big ball. He. He wanted to. Max wanted to. Max
> wanted to play with the ball.

32 uncurated stories per model are in [samples/stories.md](samples/stories.md).

Both models decode greedily, so both sometimes fall into loops on longer stories; the hierarchical model does it
a little more often.

### Trained weights

The two trained models (`photon_dual.pt`, `vanilla.pt`, about 245 MB each) are attached to the repository's first
release; `tokenizer.json` is in the repository. They are plain PyTorch state dicts; load them with `weights_only=True`.

## Speed on the chips

Blackhole p300c cards, tt-metal commit `88318876`, 32 streams per chip, greedy decoding, traced, 8-bit block-float
weights (`bfp8`) with HiFi2 math. Tokens per second summed over all streams, tokens read back every cycle.

Trained tiny model writing stories (192 new tokens per stream):

| Model | One chip, 32 streams | Four chips, 128 streams |
|---|---:|---:|
| Normal 16-layer | not run | 33,700 |
| Hierarchical, closed-loop | 26,300 | 101,500 |
| Hierarchical, fast mode | not run | 144,900 |

Timing runs with random weights (128 tokens in; 384 out for tiny, 512 out for the 600M shape):

| Shape | Model | One chip | Four chips |
|---|---|---:|---:|
| tiny (about 60M) | Normal | not run | 27,500 |
| tiny | Closed-loop | 25,400 | 99,000 |
| tiny | Fast mode | not run | 140,200 |
| Paper's 600M shape | Normal 16-layer | 2,600 | 10,100 |
| Paper's 600M shape | Closed-loop | 9,600 | 37,600 |
| Paper's 600M shape | Fast mode | 13,100 | 50,900 |

The 600M rows are speed only. Nobody has trained that size here, so there is no quality number for it.

All four chips produce identical tokens for identical inputs. With the trained weights, against the same weights in
PyTorch (fp32) on the host, the first 16 generated tokens agree 92% of the time (closed-loop) and 89% (normal). After
that, greedy runs drift apart, because one near-tie resolved differently by the 8-bit weights changes the rest of
the story: over all 192 tokens the agreement is 46% (closed-loop) and 51.5% (normal).

The PCC check is a separate run with random weights, on the first cycle, without the trace: intermediate states and
logits match PyTorch at PCC 0.9993 or better (lowest 0.99938, `results/check_tiny_closed.json`). The traced path
behind the speed numbers is checked only by the token agreement above, and there is no PCC file for the tiny normal
model (the 600M one is in `results/check_600m_fast.json`).

## Speed on a GPU

One NVIDIA RTX PRO 5000 (72 GB), eager PyTorch 2.14, bfloat16, the same token counts. This is plain reference code,
not a tuned serving stack, so read these numbers as a floor for the GPU. The two sides are not timed the same way:
the GPU time includes reading the 128-token prompt and is the best of two timed runs, while the chip time starts
after the prompt and is one run.

| Shape | Model | 32 streams | 128 streams | 512 streams | 2,048 streams |
|---|---|---:|---:|---:|---:|
| tiny | Normal | 7,200 | 21,800 | 44,600 | 60,800 |
| tiny | Closed-loop | 19,500 | 67,000 | 182,100 | 308,500 |
| tiny | Fast mode | 45,100 | 139,200 | 288,200 | 387,400 |
| 600M shape | Normal | 4,500 | 10,300 | 14,800 | not run |
| 600M shape | Closed-loop | 12,800 | 38,100 | 68,900 | not run |
| 600M shape | Fast mode | 28,300 | 62,700 | 87,900 | not run |

How to read chip against GPU:

- At 32 streams, one chip runs the closed-loop tiny model faster than this GPU code does (25,400 against 19,500).
- The GPU keeps scaling with more streams. The chip code tops out at 32 streams per chip, because the cached
  attention ops used here take at most 32 users, and running several groups of 32 on one chip gave no gain (seen in
  our runs, not recorded in `results/`).
- At the 600M shape, one GPU at 128 streams matches four chips at 128 streams (about 38,000), and passes them at 512.

(The GPU 600M runs used a 32,768-entry vocabulary and the chip runs 32,000. The difference is in the output layer
only.)

## Run it

### 1. Check the setup (any machine, no GPU, no Tenstorrent hardware)

```bash
git clone https://github.com/samspineai/tt-photon && cd tt-photon
pip install -e ".[dev]"
make check
```

Expected, in under a minute:

```
38 passed, 3 deselected
```

This covers the reference model (cached generation equals the training pass in both modes, nothing sees the
future), a two-step training run of each model, that the chip code imports, and that every number in this README
equals the one in `results/`. `make test-all` also builds the paper's 600M and 1.2B shapes and compares their
parameter counts with the paper (about 8 GB of RAM).

### 2. Train and score (one GPU)

Download `TinyStoriesV2-GPT4-train.txt` and `TinyStoriesV2-GPT4-valid.txt` from the
[TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories) into `raw/`, then:

```bash
python scripts/prep_data.py raw data
python scripts/train.py --model hierarchical --data data --out runs/hierarchical
python scripts/train.py --model normal --data data --out runs/normal
python scripts/eval_quality.py --mode closed --data data --hierarchical runs/hierarchical/last.pt --normal runs/normal/last.pt
python scripts/bench_gpu.py --size tiny --batches 32,128,512
```

Training prints the validation perplexity every 500 steps; the last line of a full run should be close to 4.2
(hierarchical, closed-loop) and 3.1 (normal). Or skip training and take `photon_dual.pt` and `vanilla.pt` from the
[release](https://github.com/samspineai/tt-photon/releases).

### 3. On the chips

Needs Blackhole chips and a built [tt-metal](https://github.com/tenstorrent/tt-metal) tree (tested on commit
`88318876`) in `TT_METAL_HOME`. Run one script at a time: each opens the chips for itself.

```bash
# side-by-side page: type a prompt, both models continue it; then open http://127.0.0.1:8377
./run_on_chips.sh serve_tt.py --hierarchical photon_dual.pt --normal vanilla.pt
```

```bash
# stories from the trained models, with agreement against the same weights on the host
./run_on_chips.sh demo_tt.py --model hierarchical --chips 4 --ckpt photon_dual.pt --data data
./run_on_chips.sh demo_tt.py --model normal --chips 4 --ckpt vanilla.pt --data data
```

Expected from the first `demo_tt.py` line on a four-chip box (speeds vary a few percent):

```
{"model": "photon_closed", "chips": 4, "streams": 128, "n_out": 192, ..., "tok_s": 101531.7, "chips_agree": true, "same_as_host_first_16": 0.9238, ...}
```

```bash
# check the chip against PyTorch, then time it, with random weights (no checkpoint needed)
./run_on_chips.sh bench_tt.py --what check --model hierarchical --size tiny --vocab 4096 --wdtype bfp8 --fidelity hifi2
./run_on_chips.sh bench_tt.py --what bench --model both --chips 4 --size tiny --vocab 4096 --n-out 384 --wdtype bfp8 --fidelity hifi2
```

The check should print PCC values of 0.999 or higher, as in `results/check_tiny_closed.json`. `demo_tt.py` needs
`data/` from step 2 for its prompts; `serve_tt.py` and `bench_tt.py` do not. Add `--mode fast` to any of them for
the fast mode.

## Layout

| Path | What it is | Needs |
|---|---|---|
| `photon/model.py` | PyTorch reference: both models, cached generation, training pass, both decode modes | CPU |
| `photon/tt_streams.py` | TTNN version: 32 streams per chip, several chips, rotary step on chip | chips |
| `photon/tt_single.py` | Earlier single-stream TTNN version; shared settings live here | chips |
| `photon/names.py` | README names (hierarchical, normal, closed, fast) to code names (photon, vanilla, closed, open) | |
| `scripts/` | `prep_data.py`, `train.py`, `eval_quality.py`, `bench_gpu.py` | CPU or one GPU |
| `chip/` | `bench_tt.py` (check and timing), `demo_tt.py` (stories), `serve_tt.py` (side-by-side page), `op_floor.py` | chips |
| `tests/` | The no-hardware suite behind `make check` | CPU |
| `results/` | Raw JSON for every number above; model names in these files use the code names | |
| `samples/`, `media/`, `web/` | Uncurated stories, the demo clip, the demo page | |
| `AGENTS.md` | Short guide for coding agents: what to run first, what needs hardware, the rules for chip runs | |

## Notes for TTNN users

- Local decoders run as one whole-sequence pass with a block mask, rows laid out position-major so every concat and
  slice is whole tiles.
- Rotary positions cost no extra matmul: the QKV weight is widened with pre-swapped copies of the Q and K rows, so
  the rotation is two multiplies and an add.
- `bfp8` with HiFi2 keeps PCC at 0.9993 or better (random weights, see above). `bfp4` with LoFi did not (0.976, not
  recorded in `results/`; both the weight format and the math setting changed, so it does not say which one did it).
- The cheapest op measured inside a trace, an add, takes about 5 microseconds (`results/op_floor.json`), so the
  per-op launch cost is at most that. The ops in one cycle were not counted, so this alone does not show what limits
  these small models.
- All speeds are wall-clock times on the host. Position and rotary inputs are written from the host at every step
  (3 writes per token for the normal model, 15 per 16 tokens for the hierarchical one), and the time of the chip
  work alone was not separated.

## Limits

- TinyStories only, about 60M parameters. Whether the closed-loop quality gap shrinks or grows at larger scale is
  not tested.
- One training run per model; no repeat seeds.
- Greedy decoding only on the chips.
- The GPU baseline is eager PyTorch.
- The chip code was measured on tt-metal commit `88318876`. It is not retested against newer commits automatically.
- Improvements are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache-2.0 for the code. TinyStories is by Ronen Eldan and Yuanzhi Li (CDLA-Sharing-1.0). PHOTON is described in
"PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation" (Fujitsu).
