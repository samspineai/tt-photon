"""Train a 4096-token BPE on TinyStories and encode train/valid to uint16 arrays.
usage: scripts/prep_data.py <dir with TinyStoriesV2-GPT4-{train,valid}.txt> <out dir>"""

import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
EOS = "<|endoftext|>"


def stories(path, limit_bytes=None):
    buf, n = [], 0
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            n += len(line)
            if line.strip() == EOS:
                if buf:
                    yield " ".join(buf)
                buf = []
                if limit_bytes and n > limit_bytes:
                    return
            elif line.strip():
                buf.append(line.strip())
    if buf:
        yield " ".join(buf)


tok_path = out / "tokenizer.json"
if not tok_path.exists():
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=4096, special_tokens=[EOS], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(stories(src / "TinyStoriesV2-GPT4-train.txt", 300_000_000), tr)
    tok.save(str(tok_path))
tok = Tokenizer.from_file(str(tok_path))
eos = tok.token_to_id(EOS)
assert eos == 0 and tok.get_vocab_size() == 4096
for split in ("valid", "train"):
    ids, batch, n_st = [], [], 0
    for s in stories(src / f"TinyStoriesV2-GPT4-{split}.txt"):
        batch.append(s)
        if len(batch) == 20000:
            for e in tok.encode_batch(batch):
                ids.append(np.array([eos] + e.ids, dtype=np.uint16))
            n_st += len(batch)
            batch = []
    for e in tok.encode_batch(batch):
        ids.append(np.array([eos] + e.ids, dtype=np.uint16))
    n_st += len(batch)
    arr = np.concatenate(ids)
    np.save(out / f"{split}.npy", arr)
    print(split, "stories", n_st, "tokens", len(arr), flush=True)
