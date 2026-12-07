"""
Q4.2 (10 points, bonus) Pretrained models.

Use pretrained models as the image encoder (e.g., a ResNet or a ViT [Dosovitskiy et al., 2021]
from torchvision.models or timm, or the CLIP image encoder) and/or as the language decoder
(e.g., GPT-2 [Radford et al., 2019] from Hugging Face transformers, conditioned on the image
through a learned prefix as in [Mokady et al., 2021]). Compare them with your models trained
from scratch, and discuss where the improvements come from and at what computational cost.
Off-the-shelf captioning models (e.g., BLIP) may be used as a reference point, but not as your
system.

Needs problem2/results/q2_5_cnn_seed{0,1,2}.pt (run problem2/problem2_5.py first).
Run from the project root:  python3 -u problem4/problem4_2.py | tee problem4/results/q4_2_output.txt
"""
import json
import os
import sys
import time

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "problem3"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from data import caption_loaders, channel_stats, image_loaders
from load_data import CLASSES, load_coco_dominant10
from metrics import class_mention_accuracy, distinct_ngrams
from problem3_1 import PAD_ID, Vocab, caption_loss, flatten
from problem3_2 import (CNN25Encoder, Captioner, bleu_score, generate_captions,
                        load_cnn25_weights, validation_loss)
from train import count_parameters, get_device, set_seed, train

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
Q2_5_WEIGHTS = os.path.join(PROJECT_DIR, "problem2", "results", "q2_5_cnn_seed{seed}.pt")
SEEDS = [0, 1, 2]
BATCH_SIZE = 64
EPOCHS = 20
MAX_LEN = 20


# ===========================================================================
# Data and vocabulary: same as Part 3 (Q3.1).
# ===========================================================================
device = get_device()
print("device:", device, flush=True)
data = load_coco_dominant10()
vocab = Vocab(flatten(data["train"]["captions"]), min_freq=3)

# Our CNN: per-channel statistics of the training set. ResNet: the ImageNet statistics it
# was pretrained with.
mean, std = channel_stats(data["train"]["images"])
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])
loaders = {}
for norm, (m, s) in [("dataset", (mean, std)), ("imagenet", (IMAGENET_MEAN, IMAGENET_STD))]:
    loaders[norm] = {"caption": caption_loaders(data, vocab.encode, PAD_ID, BATCH_SIZE, mean=m, std=s),
                     "image": image_loaders(data, BATCH_SIZE, mean=m, std=s)}


# ===========================================================================
# "Use pretrained models as the image encoder (e.g., a ResNet ... from torchvision.models)"
# ===========================================================================
# ResNet-18 pretrained on ImageNet, without its classification layer: (B, 512).
IMAGE_SIZE = 112


class ResNetEncoder(nn.Module):
    feat_dim = 512

    def __init__(self):
        super().__init__()
        self.resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.resnet.fc = nn.Identity()

    def forward(self, x):                                   # (B, 3, 64, 64)
        x = F.interpolate(x, size=IMAGE_SIZE, mode="bilinear", align_corners=False)
        return self.resnet(x)                               # (B, 512)


# ===========================================================================
# "Compare them with your models trained from scratch"
# ===========================================================================
# Same GRU decoder as Part 3 in every model: only the encoder changes.
# cnn_q25_finetune: our best RNN captioner (Q3.3), the Q2.5 CNN fine-tuned with the GRU.
# resnet18_frozen: pretrained ResNet-18, fixed.
# resnet18_finetune: pretrained ResNet-18, fine-tuned with a 10x smaller learning rate.
def build(config, seed):
    set_seed(seed)
    if config == "cnn_q25_finetune":
        encoder = CNN25Encoder()
        load_cnn25_weights(encoder, Q2_5_WEIGHTS.format(seed=seed))
    else:
        encoder = ResNetEncoder()
    model = Captioner(encoder, len(vocab), enc_dim=encoder.feat_dim, emb_dim=128, hid_dim=256,
                      dropout=0.3, freeze_encoder=(config == "resnet18_frozen"))
    decoder_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    if config == "resnet18_frozen":
        optimizer = torch.optim.Adam(decoder_params, lr=1e-3)
    elif config == "resnet18_finetune":
        optimizer = torch.optim.Adam([{"params": model.encoder.parameters(), "lr": 1e-4},
                                      {"params": decoder_params, "lr": 1e-3}])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    return model, optimizer


CONFIGS = {"cnn_q25_finetune": "dataset", "resnet18_frozen": "imagenet",
           "resnet18_finetune": "imagenet"}


# ===========================================================================
# Training: teacher forcing + token-level cross-entropy, best epoch on validation loss.
# ===========================================================================
def loss_fn(model, batch):
    images, caps = batch
    return caption_loss(model(images, caps[:, :-1]), caps[:, 1:])


def evaluate(model, cap_loaders, img_loaders):
    result = {}
    for split, idx in [("val", 1), ("test", 2)]:
        name = "validation" if split == "val" else "test"
        start = time.time()
        generated = generate_captions(model, img_loaders[idx], vocab, MAX_LEN)
        result[f"{split}_generation_s"] = time.time() - start
        hyps = [g.split() for g in generated]
        result[f"{split}_bleu4"] = bleu_score(generated, data[name]["captions"])
        result[f"{split}_loss"] = validation_loss(model, cap_loaders[idx])
        result[f"{split}_class_mention"] = class_mention_accuracy(hyps, data[name]["labels"])
        result[f"{split}_distinct1"] = distinct_ngrams(hyps, 1)
        result[f"{split}_distinct2"] = distinct_ngrams(hyps, 2)
    result["test_ppl"] = torch.tensor(result["test_loss"]).exp().item()
    result["test_examples"] = generated[:12]
    return result


results = {name: [] for name in CONFIGS}
for name, norm in CONFIGS.items():
    cap_loaders, img_loaders = loaders[norm]["caption"], loaders[norm]["image"]
    for seed in SEEDS:
        print(f"\n===== {name}, seed {seed} =====", flush=True)
        model, optimizer = build(name, seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        history = train(model, optimizer, loss_fn, cap_loaders[0],
                        lambda m: -validation_loss(m, cap_loaders[1]), EPOCHS, device=device)
        r = evaluate(model, cap_loaders, img_loaders)
        r.update(seed=seed,
                 params_total=sum(p.numel() for p in model.parameters()),
                 params_trainable=count_parameters(model),
                 seconds_per_epoch=sum(history["seconds"]) / len(history["seconds"]),
                 seconds_total=sum(history["seconds"]),
                 best_epoch=history["best_epoch"],
                 gpu_memory_mb=(torch.cuda.max_memory_allocated() / 2**20
                                if device.type == "cuda" else 0.0),
                 train_loss=history["train_loss"],
                 val_loss=[-s for s in history["val_score"]])
        print(f"[{name} seed {seed}] val BLEU-4 {r['val_bleu4']:.2f} | test BLEU-4 "
              f"{r['test_bleu4']:.2f} | class mention {r['test_class_mention']:.3f} | "
              f"{r['seconds_per_epoch']:.1f} s/epoch", flush=True)
        results[name].append(r)
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
    with open(os.path.join(RESULTS_DIR, "q4_2_results.json"), "w") as f:
        json.dump(results, f, indent=2)


# ===========================================================================
# "... discuss where the improvements come from and at what computational cost."
# ===========================================================================
def mean_std(values):
    t = torch.tensor(values, dtype=torch.float)
    return t.mean().item(), t.std().item()


columns = [("val BLEU-4", "val_bleu4", 2), ("test BLEU-4", "test_bleu4", 2),
           ("test ppl", "test_ppl", 2), ("class mention", "test_class_mention", 3),
           ("distinct-1", "test_distinct1", 0), ("distinct-2", "test_distinct2", 0),
           ("s/epoch", "seconds_per_epoch", 1), ("train s", "seconds_total", 0),
           ("test gen s", "test_generation_s", 1), ("GPU MB", "gpu_memory_mb", 0),
           ("best epoch", "best_epoch", 1)]
print(f"\n{'model':18s} {'params':>11s} {'trainable':>11s} "
      + " ".join(f"{c:>15s}" for c, _, _ in columns))
for name, runs in results.items():
    cells = []
    for _, key, digits in columns:
        m, s = mean_std([r[key] for r in runs])
        cells.append(f"{m:.{digits}f} ± {s:.{digits}f}")
    print(f"{name:18s} {runs[0]['params_total']:>11,d} {runs[0]['params_trainable']:>11,d} "
          + " ".join(f"{c:>15s}" for c in cells))

print("\nTest captions (seed 0):")
for i in range(12):
    print(f"{i:2d} {CLASSES[data['test']['labels'][i]]}")
    for name in CONFIGS:
        print(f"   {name:18s} | {results[name][0]['test_examples'][i]}")

fig, ax = plt.subplots(figsize=(5.5, 3.5))
for name in CONFIGS:
    r = results[name][0]
    ax.plot(range(1, EPOCHS + 1), r["val_loss"], label=f"{name} validation")
    ax.plot(range(1, EPOCHS + 1), r["train_loss"], "--", color=ax.lines[-1].get_color(),
            label=f"{name} train")
ax.set_xlabel("epoch")
ax.set_ylabel("cross-entropy (nats/token)")
ax.grid(alpha=0.3)
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "q4_2_curves.png"), dpi=150)
plt.close(fig)
print("\nsaved", RESULTS_DIR + "/q4_2_results.json, q4_2_curves.png")
