"""Q3.1 - Text preprocessing: tokenizer, vocabulary, encode function and statistics.

Only the standard library (re, collections) and PyTorch are used (no numpy).

What this file provides (used by problem3_2.py and problem3_3.py):
    tokenize         caption string -> list of word/punctuation tokens
    Vocab            word-level vocabulary (built from TRAINING captions only), encode / decode
    unk_fraction     fraction of <unk> tokens in a set of captions (Q3.1: validation)
    length_stats     caption-length statistics and histogram (Q3.1)
    caption_loss     token-level cross-entropy that ignores padding
"""
import re
import sys
from collections import Counter
from pathlib import Path

# data.py and load_data.py live in the parent folder of problem3/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

# Special tokens. <pad> MUST be index 0 (it is the id used by the loaders to pad
# batches and by the loss to ignore padded positions).
PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]  # PAD must be index 0
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3

# Tokenizer regular expression (applied to the lowercased caption). Alternatives, in order:
#   [a-z]+(?:'[a-z]+)?   a word, optionally with an internal apostrophe (e.g. "it's")
#   [0-9]+               a number
#   [^\sa-z0-9]          any single punctuation mark (each one becomes its own token)
# Whitespace is never matched, so it simply separates tokens.
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\sa-z0-9]")


def tokenize(caption: str) -> list[str]:
    """Lowercase, separate punctuation from words, split on whitespace."""
    return _TOKEN_RE.findall(caption.lower().strip())


class Vocab:
    """Word-level vocabulary built from the TRAINING captions only."""

    def __init__(self, train_captions: list[str], min_freq: int = 3):
        # Count every token in the training captions (never validation/test: no leakage).
        counts = Counter(tok for cap in train_captions for tok in tokenize(cap))
        # Keep only words seen at least `min_freq` times; the rest will map to <unk>.
        words = sorted(w for w, c in counts.items() if c >= min_freq)  # sorted -> reproducible
        # Special tokens come first so that their ids are fixed (PAD=0, BOS=1, EOS=2, UNK=3).
        self.itos = SPECIALS + words                                   # id -> string
        self.stoi = {w: i for i, w in enumerate(self.itos)}            # string -> id
        self.min_freq = min_freq
        self.counts = counts

    def __len__(self):
        return len(self.itos)

    def encode(self, caption: str) -> list[int]:
        """<bos> w1 ... wn <eos>, with out-of-vocabulary words mapped to <unk>."""
        ids = [self.stoi.get(tok, UNK_ID) for tok in tokenize(caption)]
        return [BOS_ID] + ids + [EOS_ID]

    def decode(self, ids, skip_special: bool = True) -> str:
        """ids (list or 1-D tensor) -> string; stops at <eos>."""
        words = []
        for i in (ids.tolist() if torch.is_tensor(ids) else ids):
            if i == EOS_ID:          # the caption ends at the first <eos>; ignore what follows
                break
            if skip_special and i in (PAD_ID, BOS_ID):
                continue
            words.append(self.itos[i])
        return " ".join(words)


def unk_fraction(vocab: Vocab, captions: list[str]) -> float:
    """Fraction of word tokens (excluding <bos>/<eos>) mapped to <unk>."""
    # [1:-1] drops <bos> and <eos>, so only real word tokens are counted.
    ids = torch.tensor([i for c in captions for i in vocab.encode(c)[1:-1]])
    return (ids == UNK_ID).float().mean().item()


def length_stats(vocab: Vocab, captions: list[str]) -> dict:
    """Caption lengths (counting <bos> and <eos>) and their histogram."""
    lengths = torch.tensor([len(vocab.encode(c)) for c in captions])
    hist = torch.bincount(lengths)  # hist[l] = number of captions with length l
    return {
        "mean": lengths.float().mean().item(),
        "min": lengths.min().item(),
        "max": lengths.max().item(),
        "p95": torch.quantile(lengths.float(), 0.95).item(),  # 95% of captions are at most this long
        "hist": hist,
    }


def plot_length_distribution(hist: torch.Tensor, path: str = "caption_lengths.png"):
    """Bar plot of the caption-length histogram (figure for the report)."""
    import matplotlib.pyplot as plt  # plots only
    plt.figure(figsize=(5, 3))
    plt.bar(range(len(hist)), hist.tolist())
    plt.xlabel("caption length (tokens, incl. <bos>/<eos>)")
    plt.ylabel("number of captions")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def flatten(captions: list[list[str]]) -> list[str]:
    """data[split]["captions"] is a list of N lists of 5 strings -> flat list of 5N strings."""
    return [c for image_captions in captions for c in image_captions]


def caption_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Token-level cross-entropy that ignores padding.
    logits: (B, L, V); targets: (B, L) with PAD_ID at padded positions."""
    # Flatten (B, L, V) -> (B*L, V) and (B, L) -> (B*L), the shape cross_entropy expects.
    # ignore_index=PAD_ID: padded positions contribute neither to the sum nor to the
    # average, so the loss is the mean over real (non-pad) tokens only.
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=PAD_ID
    )


if __name__ == "__main__":
    from data import caption_loaders, channel_stats
    from load_data import load_coco_dominant10

    data = load_coco_dominant10()
    train_caps = flatten(data["train"]["captions"])        # 32,500 captions
    val_caps = flatten(data["validation"]["captions"])     # 5,000 captions

    # Q3.1: vocabulary built from the training captions only; compare a few thresholds
    for min_freq in (1, 2, 3, 5):
        v = Vocab(train_caps, min_freq=min_freq)
        print(f"min_freq={min_freq}: vocab size={len(v)}, "
              f"<unk> in validation = {unk_fraction(v, val_caps):.4f}")

    vocab = Vocab(train_caps, min_freq=3)                  # <- your choice
    stats = length_stats(vocab, train_caps)
    print("lengths (train, incl. <bos>/<eos>):", {k: v for k, v in stats.items() if k != "hist"})
    plot_length_distribution(stats["hist"])

    # Sanity check of encode/decode on a made-up caption
    ex = vocab.encode("A cat sitting on a sofa!")
    print(ex, "->", vocab.decode(ex))

    # the provided loaders: encode is passed as a function, pad_id is the id of <pad>
    # (the loaders pad every caption of a batch with PAD_ID up to the longest one in the batch)
    mean, std = channel_stats(data["train"]["images"])
    train_loader, val_loader, test_loader = caption_loaders(
        data, vocab.encode, PAD_ID, batch_size=64, mean=mean, std=std)
    images, captions = next(iter(train_loader))            # (B, 3, 64, 64), (B, T)
    print(images.shape, captions.shape)
    print("example row:", captions[0].tolist())

    # teacher forcing: input = captions[:, :-1], target = captions[:, 1:]; padding is ignored
    logits = torch.randn(captions.size(0), captions.size(1) - 1, len(vocab))
    print("loss (random logits, ~log V =", round(torch.tensor(float(len(vocab))).log().item(), 2),
          "):", caption_loss(logits, captions[:, 1:]).item())
