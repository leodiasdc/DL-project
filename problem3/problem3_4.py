"""Q3.4 (a) - Decoding: beam search vs. greedy decoding.

"Implement beam search and compare it with greedy decoding for beam sizes 1, 3, and 5, ranking
the finished captions either by their log-probability or by their log-probability divided by
their length (length normalization). Compare these settings in terms of BLEU-4, average caption
length, and diversity (the number of distinct words and bigrams over all generated captions,
distinct_ngrams in metrics.py). Discuss the trade-offs you observe."

The captioner is the best model of Q3.3 (cnn_finetune: the CNN of Q2.5 initialised with the
problem2_5.py weights and trained jointly with the GRU), retrained here with problem3_2.run for
each seed, since no captioner is saved to disk. Every decoding setting is applied to the same
trained models. Beam size 1 gives the same caption with either ranking (only one caption
finishes), so it appears once.

Needs problem2/results/q2_5_cnn_seed{0,1,2}.pt (run problem2_5.py).
Run from the project root:   python3 -u problem3/problem3_4.py | tee problem3/results/q3_4_output.txt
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
import torch.nn.functional as F

from data import caption_loaders, channel_stats, image_loaders
from load_data import CLASSES, load_coco_dominant10
from metrics import class_mention_accuracy, distinct_ngrams
from problem3_1 import BOS_ID, EOS_ID, PAD_ID, Vocab, flatten, tokenize
from problem3_2 import bleu_score, run
from train import get_device

# (name, beam size, length normalization); "greedy" uses Captioner.greedy of Q3.2
SETTINGS = [("greedy", None, False), ("beam1", 1, False),
            ("beam3", 3, False), ("beam3_norm", 3, True),
            ("beam5", 5, False), ("beam5_norm", 5, True)]


# ----------------------------------------------------------------------------- beam search
@torch.no_grad()
def beam_search(model, image, beam_size, length_norm, max_len=20):
    """Beam search for one image (1, 3, 64, 64) -> (word ids ending with <eos>, log-probability).

    At each step every alive caption is extended by every word, and the best candidates by total
    log-probability are kept. A candidate that ends with <eos> is finished and leaves the beam,
    so the beam shrinks until beam_size captions are finished (or max_len words are reached).
    The finished captions are ranked by log p(y|x), or by log p(y|x) / length (length
    normalization), where the length counts the words and the final <eos>."""
    h = model.init_state(image)                           # (1, 1, hid): one row per alive caption
    alive = [([BOS_ID], 0.0)]                             # (tokens, log-probability)
    finished = []
    for _ in range(max_len):
        last = torch.tensor([[tokens[-1]] for tokens, _ in alive], device=image.device)
        o, h = model.gru(model.embed(last), h)
        logp = F.log_softmax(model.out(o[:, -1]), dim=-1)                    # (k, V)
        scores = torch.tensor([s for _, s in alive], device=image.device).unsqueeze(1) + logp
        top = scores.flatten().topk(beam_size - len(finished))
        new_alive, keep = [], []
        for score, index in zip(top.values.tolist(), top.indices.tolist()):
            beam, word = divmod(index, logp.size(1))
            tokens = alive[beam][0] + [word]
            if word == EOS_ID:
                finished.append((tokens[1:], score))      # drop <bos>
            else:
                new_alive.append((tokens, score))
                keep.append(beam)
        alive, h = new_alive, h[:, keep]
        if not alive:
            break
    finished += [(tokens[1:], s) for tokens, s in alive]  # reached max_len without <eos>

    def rank(caption):
        tokens, score = caption
        return score / len(tokens) if length_norm else score

    return max(finished, key=rank)


def beam_captions(model, image_loader, vocab, beam_size, length_norm, max_len=20):
    """Beam-search captions for every image of a split (strings) and their mean log-probability."""
    model.eval()
    device = next(model.parameters()).device
    captions, logps = [], []
    for images, _ in image_loader:
        for image in images:
            tokens, score = beam_search(model, image.unsqueeze(0).to(device), beam_size,
                                        length_norm, max_len)
            captions.append(vocab.decode(tokens))
            logps.append(score)
    return captions, sum(logps) / len(logps)


# ----------------------------------------------------------------------------- metrics
def caption_metrics(captions, data, split):
    hyps = [c.split() for c in captions]
    return {"bleu4": bleu_score(captions, data[split]["captions"]),
            "length": sum(len(h) for h in hyps) / len(hyps),
            "distinct1": distinct_ngrams(hyps, 1),
            "distinct2": distinct_ngrams(hyps, 2),
            "class_mention": class_mention_accuracy(hyps, data[split]["labels"])}


def mean_std(values):
    t = torch.tensor(values, dtype=torch.float)
    return t.mean().item(), (t.std().item() if len(values) > 1 else 0.0)


def fmt(runs, key, digits=2):
    m, s = mean_std([r[key] for r in runs])
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def print_table(results):
    header = ["setting", "val BLEU-4", "test BLEU-4", "test length", "distinct-1", "distinct-2",
              "class mention", "test log p"]
    rows = []
    for name, _, _ in SETTINGS:
        runs = results[name]
        rows.append([name, fmt(runs, "val_bleu4"), fmt(runs, "test_bleu4"),
                     fmt(runs, "test_length"), fmt(runs, "test_distinct1", 0),
                     fmt(runs, "test_distinct2", 0), fmt(runs, "test_class_mention", 3),
                     fmt(runs, "test_logp") if "test_logp" in runs[0] else "-"])
    widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))]
    line = lambda row: "  ".join(v.ljust(w) for v, w in zip(row, widths))
    print("\n" + line(header))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(line(row))


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--cnn_weights", default=str(PROJECT / "problem2/results/q2_5_cnn_seed{seed}.pt"))
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--min_freq", type=int, default=3)
    parser.add_argument("--max_len", type=int, default=20)
    parser.add_argument("--out", default=str(HERE / "results"))
    a = parser.parse_args()

    missing = [s for s in a.seeds if not Path(a.cnn_weights.format(seed=s)).exists()]
    assert not missing, f"no Q2.5 weights for seeds {missing}; run problem2/problem2_5.py first"
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print("device:", device, flush=True)
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])
    vocab = Vocab(flatten(data["train"]["captions"]), min_freq=a.min_freq)
    loaders = {
        "caption": caption_loaders(data, vocab.encode, PAD_ID, a.batch_size, mean=mean, std=std),
        "image": image_loaders(data, a.batch_size, mean=mean, std=std),
    }
    ref_lengths = [len(tokenize(c)) for caps in data["test"]["captions"] for c in caps]
    print(f"reference test captions: mean length {sum(ref_lengths) / len(ref_lengths):.2f} words")

    # the cnn_finetune captioner of Q3.3, with the same hyperparameters
    train_args = Namespace(encoder="cnn25", epochs=a.epochs, batch_size=a.batch_size, lr=1e-3,
                           enc_dim=256, emb_dim=128, hid_dim=256, dropout=0.3, max_len=a.max_len,
                           freeze=False, encoder_weights=a.cnn_weights, pretrain_epochs=0)

    results = {name: [] for name, _, _ in SETTINGS}
    examples = {}
    for seed in a.seeds:
        r = run(seed, train_args, data, vocab, loaders, device)
        model = r["model"].eval()
        for name, beam_size, length_norm in SETTINGS:
            m = {"seed": seed}
            for split, key, loader in (("validation", "val", loaders["image"][1]),
                                       ("test", "test", loaders["image"][2])):
                if beam_size is None:
                    captions = r[f"{split}_captions"]          # greedy, from problem3_2.run
                else:
                    captions, logp = beam_captions(model, loader, vocab, beam_size, length_norm,
                                                   a.max_len)
                    m[f"{key}_logp"] = logp
                for k, v in caption_metrics(captions, data, split).items():
                    m[f"{key}_{k}"] = v
                if split == "test":
                    test_captions = captions
            results[name].append(m)
            if seed == a.seeds[0]:
                examples[name] = test_captions[:12]
            if name == "beam1":
                same = sum(g == b for g, b in zip(r["test_captions"], test_captions))
                print(f"[seed {seed}] beam 1 = greedy on {same}/{len(test_captions)} test images")
            print(f"[seed {seed}] {name:10s} | val BLEU-4 {m['val_bleu4']:.2f} | test BLEU-4 "
                  f"{m['test_bleu4']:.2f} | length {m['test_length']:.2f} | distinct-1/2 "
                  f"{m['test_distinct1']}/{m['test_distinct2']}", flush=True)
        del r, model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print_table(results)
    best = max(SETTINGS, key=lambda s: mean_std([r["val_bleu4"] for r in results[s[0]]])[0])[0]
    print(f"\nbest setting on validation BLEU-4: {best}")

    print(f"\ncaptions of the first test images (seed {a.seeds[0]}):")
    for i in range(8):
        print(f"\n[{i}, {CLASSES[data['test']['labels'][i]]}] REF: {data['test']['captions'][i][0]}")
        for name, _, _ in SETTINGS:
            print(f"  {name:10s} {examples[name][i]}")

    json_path = out_dir / "q3_4_results.json"
    json_path.write_text(json.dumps({"results": results, "examples": examples, "best": best},
                                    indent=2))
    print("\nsaved", json_path)
