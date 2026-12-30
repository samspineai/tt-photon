# tt-photon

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

1. A 61M-parameter hierarchical model writes readable stories on the chips about **3 to 3.5 times faster** than a
   59M-parameter normal transformer, for a moderate loss in text quality (perplexity 4.07 against 3.02).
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
| **Fast** (`--mode open`) | 16 tokens per cycle. The four units of a cycle are written without seeing each other's tokens. This is the paper's parallel decode. | Poor text at this scale |

The closed-loop mode is our own wiring and is not from the paper. The published weights are trained on both losses
at once (`--model photon_dual`), with a learned flag that tells the model which mode it is in.

## Text quality

Scored on the same 2,048 held-out windows of TinyStories, positions 16 to 511. "Judge" is how surprised the normal
model is by each model's greedy continuations of 256 story openings (lower means more natural; real text scores 1.08).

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

All four chips produce identical tokens for identical inputs. Against the same weights in PyTorch (fp32) on the host,
intermediate states and logits match at PCC 0.9994 or better, and the first 16 generated tokens agree 92% of the time
(closed-loop) and 89% (normal). After that, greedy runs drift apart, because one near-tie resolved differently by the
8-bit weights changes the rest of the story.

## Speed on a GPU

One NVIDIA RTX PRO 5000 (72 GB), eager PyTorch 2.14, bfloat16, the same token counts. This is plain reference code,
not a tuned serving stack, so read these numbers as a floor for the GPU.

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
  attention ops used here take at most 32 users, and running several groups of 32 on one chip gave no gain.
- At the 600M shape, one GPU at 128 streams matches four chips at 128 streams (about 38,000), and passes them at 512.

(The GPU 600M runs used a 32,768-entry vocabulary and the chip runs 32,000. The difference is in the output layer
only.)

## Run it

Reference model, checks and training need only PyTorch, NumPy and `tokenizers`:

```bash
python check_ref.py      # parameter counts equal the paper's (plus two small vectors of ours); cached and full passes agree
python check_train.py    # training pass reproduces generation in both modes; no future leaks
```

Data: download `TinyStoriesV2-GPT4-train.txt` and `TinyStoriesV2-GPT4-valid.txt` from the
[TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories) into `raw/`, then:

```bash
python prep_data.py raw data
python train.py --model photon_dual --data data --out runs/photon_dual
python train.py --model vanilla --data data --out runs/vanilla
python eval_quality.py --mode closed --data data --photon runs/photon_dual/last.pt --vanilla runs/vanilla/last.pt
python bench_gpu.py --size tiny --batches 32,128,512
```

On the chips, with `TT_METAL_HOME` set to a built tt-metal tree:

```bash
# stories from the trained model, with agreement against the host
./run_on_chips.sh demo_tt.py --model photon --mode closed --chips 4 --ckpt runs/photon_dual/last.pt --data data
./run_on_chips.sh demo_tt.py --model vanilla --chips 4 --ckpt runs/vanilla/last.pt --data data
# side-by-side page: type a prompt, both models continue it; open http://127.0.0.1:8377
./run_on_chips.sh serve_tt.py --photon photon_dual.pt --vanilla vanilla.pt   # weights from the release
# check against PyTorch, then time it, with random weights
./run_on_chips.sh bench_tt.py --what check --model photon --mode closed --size tiny --vocab 4096 --wdtype bfp8 --fidelity hifi2
./run_on_chips.sh bench_tt.py --what bench --model both --chips 4 --size tiny --vocab 4096 --n-out 384 --wdtype bfp8 --fidelity hifi2
```

## Files

| File | What it is |
|---|---|
| `photon_ref.py` | PyTorch reference: both models, cached generation, training pass, both decode modes |
| `train.py`, `prep_data.py`, `eval_quality.py` | Training, tokenizer and data, quality scoring |
| `check_ref.py`, `check_train.py` | Self-checks for the reference |
| `tt_photon_b.py` | TTNN version for many streams and several chips, with the rotary step on chip |
| `tt_photon.py` | Earlier single-stream TTNN version (shared helpers live here) |
| `bench_tt.py`, `demo_tt.py`, `op_floor.py` | Chip checks and timing, story demo, per-op timing |
| `serve_tt.py`, `web/index.html` | Side-by-side prompt demo (local web page) |
| `bench_gpu.py` | GPU timing |
| `results/` | Raw JSON for every number above |

## Notes for TTNN users

- Local decoders run as one whole-sequence pass with a block mask, rows laid out position-major so every concat and
  slice is whole tiles.
- Rotary positions cost no extra matmul: the QKV weight is widened with pre-swapped copies of the Q and K rows, so
  the rotation is two multiplies and an add.
- `bfp8` with HiFi2 keeps PCC at 0.9994 or better. `bfp4` with LoFi did not (0.976).
- Per-op launch cost measured inside a trace is about 5 microseconds (`results/op_floor.json`), so op count is not
  what limits these small models.

## Limits

- TinyStories only, about 60M parameters. Whether the closed-loop quality gap shrinks or grows at larger scale is
  not tested.
- One training run per model; no repeat seeds.
- Greedy decoding only on the chips.
- The GPU baseline is eager PyTorch.
- Improvements are welcome.

## License

Apache-2.0 for the code. TinyStories is by Ronen Eldan and Yuanzhi Li (CDLA-Sharing-1.0). PHOTON is described in
"PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation" (Fujitsu).
