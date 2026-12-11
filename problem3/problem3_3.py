"""Q3.3 - Analysis: which encoder makes the best captioner?

Runs the captioner of Q3.2 (problem3_2.run) with several encoders, 3 seeds each:

    mlp_joint     MLP encoder, trained jointly with the GRU (from scratch)
    cnn_joint     CNN of Q2.5, trained jointly with the GRU (from scratch)
    mlp_frozen    MLP encoder pretrained on classification, then frozen
    cnn_frozen    CNN of Q2.5 trained on classification (problem2_5.py weights), then frozen
    cnn_finetune  CNN of Q2.5 initialised with those weights, then trained jointly with the GRU

For each model it reports (mean +- std over seeds): parameters, BLEU-4, test perplexity,
class mention accuracy (Q3.3b), distinct 1/2-grams, and the classification accuracy of the
encoder, measured with a linear probe on its features (the same protocol for every encoder,
whether it was trained for classification or not).

Needs problem2/results/q2_5_cnn_seed{0,1,2}.pt for cnn_frozen / cnn_finetune (run problem2_5.py).
Run from the project root:   python3 -u problem3/problem3_3.py | tee problem3/results/q3_3_output.txt
(never tee into the .json: the script writes problem3/results/q3_3_results.json itself).
Configs already in the .json are kept; --configs re-runs only the ones you list.
"""
import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(HERE))

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import caption_loaders, channel_stats, image_loaders
from load_data import CLASSES, load_coco_dominant10
from metrics import accuracy, class_mention_accuracy, distinct_ngrams
from problem3_1 import PAD_ID, Vocab, flatten, tokenize
from problem3_2 import run
from train import get_device

# The five experimental settings. Each spec is translated by make_args into the options of
# problem3_2.run:
#   encoder="mlp"/"cnn25"  which image encoder
#   pretrain=True          pretrain the encoder on classification first (MLP case)
#   weights=True           load the Q2.5 CNN weights (problem2_5.py)
#   freeze=True            keep the encoder fixed while the GRU is trained
CONFIGS = {
    "mlp_joint":    dict(encoder="mlp"),
    "cnn_joint":    dict(encoder="cnn25"),
    "mlp_frozen":   dict(encoder="mlp", pretrain=True, freeze=True),
    "cnn_frozen":   dict(encoder="cnn25", weights=True, freeze=True),
    "cnn_finetune": dict(encoder="cnn25", weights=True),
}


# ----------------------------------------------------------------------------- linear probe
@torch.no_grad()
def extract(encoder, loader, device):
    """Features and labels of a split, taken from the same batches (so they stay aligned)."""
    encoder.eval()
    feats, labels = [], []
    for images, y in loader:
        feats.append(encoder(images.to(device)).cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def linear_probe(encoder, image_loaders_, device, steps=300):
    """Classification accuracy of the encoder: train a linear classifier on its (fixed)
    features, on the training split; keep the step with the best validation accuracy and
    return (test accuracy, validation accuracy)."""
    # features of the three splits (train, validation, test), computed once with the encoder fixed
    (tr_x, tr_y), (va_x, va_y), (te_x, te_y) = [extract(encoder, l, device) for l in image_loaders_]
    # standardize each feature with TRAINING statistics only (applied to all three splits)
    mu, sd = tr_x.mean(0), tr_x.std(0).clamp(min=1e-6)
    tr_x, va_x, te_x = [(x - mu) / sd for x in (tr_x, va_x, te_x)]
    torch.manual_seed(0)                       # same probe initialization for every encoder
    linear = nn.Linear(tr_x.size(1), len(CLASSES))
    optimizer = torch.optim.Adam(linear.parameters(), lr=1e-2, weight_decay=1e-4)
    best_val, best_test = -1.0, 0.0
    for step in range(steps):                  # full-batch training of the linear classifier
        optimizer.zero_grad()
        F.cross_entropy(linear(tr_x), tr_y).backward()
        optimizer.step()
        if (step + 1) % 10 == 0:               # every 10 steps: model selection on validation
            with torch.no_grad():
                val = accuracy(linear(va_x).argmax(-1), va_y)
                if val > best_val:             # test accuracy is recorded only at the best val step
                    best_val, best_test = val, accuracy(linear(te_x).argmax(-1), te_y)
    return best_test, best_val


# ----------------------------------------------------------------------------- one run
def make_args(spec, a):
    """Build the Namespace that problem3_2.run expects, from a config spec and the CLI options."""
    return Namespace(
        encoder=spec["encoder"], epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
        enc_dim=a.enc_dim, emb_dim=a.emb_dim, hid_dim=a.hid_dim, dropout=a.dropout,
        max_len=a.max_len, freeze=spec.get("freeze", False),
        encoder_weights=a.cnn_weights if spec.get("weights") else None,
        pretrain_epochs=a.pretrain_epochs if spec.get("pretrain") else 0)


def evaluate_run(r, data, loaders, device):
    """Turn the result of problem3_2.run into the numbers of this analysis."""
    model = r["model"]
    # classification accuracy of the (final) encoder, via the linear probe
    probe_test, probe_val = linear_probe(model.encoder, loaders["image"], device)
    out = {
        "params_total": sum(p.numel() for p in model.parameters()),
        "params_trainable": r["params"],
        "val_bleu4": r["validation_bleu4"], "test_bleu4": r["test_bleu4"],
        "val_loss": r["validation_loss"], "test_loss": r["test_loss"],
        "test_ppl": torch.tensor(r["test_loss"]).exp().item(),   # perplexity = exp(loss)
        "probe_test_acc": probe_test, "probe_val_acc": probe_val,
        "curves": r["curves"],
        "examples": r["test_captions"][:12],
    }
    # Caption-level metrics computed from the generated captions of each split
    for split, key in (("validation", "val"), ("test", "test")):
        hyps = [g.split() for g in r[f"{split}_captions"]]
        out[f"{key}_class_mention"] = class_mention_accuracy(hyps, data[split]["labels"])
        out[f"{key}_distinct1"] = distinct_ngrams(hyps, 1)
        out[f"{key}_distinct2"] = distinct_ngrams(hyps, 2)
    return out


def reference_class_mention(data, split="test"):
    """Class mention accuracy of the human reference captions (all 5 per image): a ceiling."""
    caps = data[split]["captions"]
    refs = [tokenize(c) for image_caps in caps for c in image_caps]
    # each image label is repeated once per caption (5x) so labels align with the flat caption list
    labels = data[split]["labels"].repeat_interleave(len(caps[0]))
    return class_mention_accuracy(refs, labels)


# ----------------------------------------------------------------------------- report
def mean_std(values):
    """Mean and sample standard deviation over seeds (std is 0 with a single seed)."""
    t = torch.tensor(values, dtype=torch.float)
    return t.mean().item(), (t.std().item() if len(values) > 1 else 0.0)


def fmt(runs, key, digits=2):
    """Format metric `key` over the runs as 'mean ± std'."""
    m, s = mean_std([r[key] for r in runs])
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def print_table(results):
    """Print the comparison table (one row per config, mean ± std over seeds)."""
    cols = [("config", None), ("params", None), ("trainable", None),
            ("val BLEU-4", "val_bleu4"), ("test BLEU-4", "test_bleu4"), ("test ppl", "test_ppl"),
            ("class mention", "test_class_mention"), ("probe acc", "probe_test_acc"),
            ("distinct-1", "test_distinct1"), ("distinct-2", "test_distinct2")]
    rows = []
    for name in CONFIGS:
        if name not in results:
            continue
        runs = results[name]["runs"]
        rows.append([name, f"{runs[0]['params_total']:,}", f"{runs[0]['params_trainable']:,}",
                     fmt(runs, "val_bleu4"), fmt(runs, "test_bleu4"), fmt(runs, "test_ppl"),
                     fmt(runs, "test_class_mention", 3), fmt(runs, "probe_test_acc", 3),
                     fmt(runs, "test_distinct1", 0), fmt(runs, "test_distinct2", 0)])
    header = [c for c, _ in cols]
    widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))]
    line = lambda row: "  ".join(v.ljust(w) for v, w in zip(row, widths))
    print("\n" + line(header))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(line(row))


def plot_relations(results, path):
    """Encoder classification accuracy (linear probe) vs. BLEU-4 and vs. class mention accuracy."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    # three scatter plots: (x key, y key, x label, y label)
    pairs = [("probe_test_acc", "test_bleu4", "encoder accuracy (linear probe)", "test BLEU-4"),
             ("probe_test_acc", "test_class_mention", "encoder accuracy (linear probe)",
              "class mention accuracy"),
             ("test_class_mention", "test_bleu4", "class mention accuracy", "test BLEU-4")]
    for ax, (kx, ky, lx, ly) in zip(axes, pairs):
        for name in CONFIGS:
            if name not in results:
                continue
            runs = results[name]["runs"]
            (mx, sx), (my, sy) = mean_std([r[kx] for r in runs]), mean_std([r[ky] for r in runs])
            ax.errorbar(mx, my, xerr=sx, yerr=sy, fmt="o", capsize=3)   # one point per config, error bars = std
            ax.annotate(name, (mx, my), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.set_xlabel(lx)
        ax.set_ylabel(ly)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--pretrain_epochs", type=int, default=20,
                        help="classification epochs of the MLP encoder before freezing it")
    parser.add_argument("--cnn_weights", default=str(PROJECT / "problem2/results/q2_5_cnn_seed{seed}.pt"))
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--enc_dim", type=int, default=256)
    parser.add_argument("--emb_dim", type=int, default=128)
    parser.add_argument("--hid_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--min_freq", type=int, default=3)
    parser.add_argument("--max_len", type=int, default=20)
    parser.add_argument("--out", default=str(HERE / "results"))
    a = parser.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "q3_3_results.json"

    for name in a.configs:                          # fail early if the Q2.5 weights are missing
        if CONFIGS[name].get("weights"):
            missing = [s for s in a.seeds if not Path(a.cnn_weights.format(seed=s)).exists()]
            assert not missing, (f"{name}: no Q2.5 weights for seeds {missing} "
                                 f"({a.cnn_weights}); run problem2/problem2_5.py first")

    device = get_device()
    print("device:", device, flush=True)
    data = load_coco_dominant10()
    # normalization statistics and vocabulary from the training split only
    mean, std = channel_stats(data["train"]["images"])
    vocab = Vocab(flatten(data["train"]["captions"]), min_freq=a.min_freq)
    loaders = {
        "caption": caption_loaders(data, vocab.encode, PAD_ID, a.batch_size, mean=mean, std=std),
        "image": image_loaders(data, a.batch_size, mean=mean, std=std),
    }

    # Keep results of configs already computed in a previous run (--configs re-runs only some)
    results = json.loads(json_path.read_text()) if json_path.exists() else {}
    results["reference_class_mention"] = {s: reference_class_mention(data, s)
                                          for s in ("validation", "test")}
    print("class mention accuracy of the reference captions:", results["reference_class_mention"])

    for name in a.configs:
        spec = CONFIGS[name]
        print(f"\n===== {name}: {spec} =====", flush=True)
        runs = []
        for seed in a.seeds:
            r = run(seed, make_args(spec, a), data, vocab, loaders, device)   # train + evaluate (Q3.2)
            m = evaluate_run(r, data, loaders, device)                        # extra analysis metrics
            m["seed"] = seed
            print(f"[{name} seed {seed}] val BLEU-4 {m['val_bleu4']:.2f} | test BLEU-4 "
                  f"{m['test_bleu4']:.2f} | class mention {m['test_class_mention']:.3f} | "
                  f"probe acc {m['probe_test_acc']:.3f} | params {m['params_total']:,} "
                  f"(trainable {m['params_trainable']:,})", flush=True)
            runs.append(m)
            del r                                    # free the model before the next run
            if device.type == "cuda":
                torch.cuda.empty_cache()
        results[name] = {"spec": spec, "runs": runs}
        json_path.write_text(json.dumps(results, indent=2))   # saved after every config

    print_table(results)
    ref = results["reference_class_mention"]["test"]
    print(f"\nreference captions mention the class in {ref:.3f} of the test captions (ceiling)")
    plot_relations(results, out_dir / "q3_3_relations.png")
    print("saved", json_path, "and", out_dir / "q3_3_relations.png")