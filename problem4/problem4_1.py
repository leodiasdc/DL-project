"""
Q4.1 (10 points, bonus) A Transformer captioner.

Replace the RNN decoder with a small Transformer decoder [Vaswani et al., 2017] trained from
scratch (e.g., a few layers, in the style of a tiny GPT-2 [Radford et al., 2019]), with causal
self-attention over the caption and either cross-attention to a grid of CNN features or the
image representation used as a prefix. You may use nn.MultiheadAttention, but you must
implement the decoder blocks yourself. Compare it with your best RNN captioner (caption
metrics, number of parameters, and training time). If you use cross-attention, visualize the
attention over image regions for a few generated words.

Needs problem2/results/q2_5_cnn_seed{0,1,2}.pt (run problem2/problem2_5.py first).
Run from the project root:  python3 -u problem4/problem4_1.py | tee problem4/results/q4_1_output.txt
"""
import json
import os
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, os.path.join(PROJECT_DIR, "problem3"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import caption_loaders, channel_stats, image_loaders
from load_data import CLASSES, load_coco_dominant10
from metrics import class_mention_accuracy, distinct_ngrams
from problem3_1 import BOS_ID, EOS_ID, PAD_ID, Vocab, caption_loss, flatten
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
mean, std = channel_stats(data["train"]["images"])
vocab = Vocab(flatten(data["train"]["captions"]), min_freq=3)
cap_train, cap_val, cap_test = caption_loaders(data, vocab.encode, PAD_ID, BATCH_SIZE,
                                               mean=mean, std=std)
img_train, img_val, img_test = image_loaders(data, BATCH_SIZE, mean=mean, std=std)
print("vocabulary size:", len(vocab))


# ===========================================================================
# "... cross-attention to a grid of CNN features"
# ===========================================================================
# The CNN of Q2.5 without global average pooling: one 128-d vector per region of an 8x8 grid.
class CNNGridEncoder(CNN25Encoder):
    def forward(self, x):                                  # (B, 3, 64, 64)
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)         # (B, 128, 8, 8)
        return x.flatten(2).transpose(1, 2)                # (B, 64, 128)


# ===========================================================================
# "You may use nn.MultiheadAttention, but you must implement the decoder blocks yourself."
# "... with causal self-attention over the caption"
# ===========================================================================
# Pre-LayerNorm block, as in GPT-2, with a cross-attention sub-layer between the two.
class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout,
                                               batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout,
                                                batch_first=True)
        self.ln3 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, causal_mask):
        h = self.ln1(x)
        x = x + self.drop(self.self_attn(h, h, h, attn_mask=causal_mask, need_weights=False)[0])
        h = self.ln2(x)
        out, attention = self.cross_attn(h, memory, memory)   # attention: (B, L, 64)
        x = x + self.drop(out)
        x = x + self.drop(self.mlp(self.ln3(x)))
        return x, attention


# ===========================================================================
# "Replace the RNN decoder with a small Transformer decoder ... trained from scratch
#  (e.g., a few layers, in the style of a tiny GPT-2)"
# ===========================================================================
D_MODEL = 128
NUM_LAYERS = 3
NUM_HEADS = 4
D_FF = 512
DROPOUT = 0.2
MAX_POSITIONS = 64


class TransformerCaptioner(nn.Module):
    def __init__(self, encoder, vocab_size):
        super().__init__()
        self.encoder = encoder
        self.img_proj = nn.Linear(128, D_MODEL)
        self.img_pos = nn.Parameter(0.02 * torch.randn(1, 64, D_MODEL))
        self.img_ln = nn.LayerNorm(D_MODEL)
        self.embed = nn.Embedding(vocab_size, D_MODEL, padding_idx=PAD_ID)
        self.pos = nn.Embedding(MAX_POSITIONS, D_MODEL)
        self.drop = nn.Dropout(DROPOUT)
        self.blocks = nn.ModuleList([DecoderBlock(D_MODEL, NUM_HEADS, D_FF, DROPOUT)
                                     for _ in range(NUM_LAYERS)])
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.out = nn.Linear(D_MODEL, vocab_size)

    def encode(self, images):
        return self.img_ln(self.img_proj(self.encoder(images)) + self.img_pos)   # (B, 64, D)

    def decode(self, memory, tokens):
        L = tokens.size(1)
        x = self.drop(self.embed(tokens) + self.pos(torch.arange(L, device=tokens.device)))
        causal_mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=tokens.device),
                                 diagonal=1)                # True = may not attend
        attention = []
        for block in self.blocks:
            x, a = block(x, memory, causal_mask)
            attention.append(a)
        return self.out(self.ln_f(x)), attention

    def forward(self, images, tokens_in):                   # teacher forcing, as the RNN
        return self.decode(self.encode(images), tokens_in)[0]

    @torch.no_grad()
    def greedy(self, images, max_len=MAX_LEN, return_attention=False):
        memory = self.encode(images)
        tokens = torch.full((images.size(0), 1), BOS_ID, dtype=torch.long, device=images.device)
        finished = torch.zeros(images.size(0), dtype=torch.bool, device=images.device)
        for _ in range(max_len):
            logits, attention = self.decode(memory, tokens)
            word = logits[:, -1].argmax(-1, keepdim=True)
            word = word.masked_fill(finished.unsqueeze(1), PAD_ID)
            tokens = torch.cat([tokens, word], dim=1)
            finished = finished | (word.squeeze(1) == EOS_ID)
            if finished.all():
                break
        if return_attention:
            return tokens[:, 1:], attention[-1]             # last layer: (B, T, 64)
        return tokens[:, 1:]


# ===========================================================================
# "Compare it with your best RNN captioner"
# ===========================================================================
# Best RNN of Q3.3 on validation (cnn_finetune): Q2.5 CNN weights, fine-tuned with the GRU.
# The Transformer uses the same CNN and the same initialization.
def build_rnn(seed):
    set_seed(seed)
    encoder = CNN25Encoder()
    load_cnn25_weights(encoder, Q2_5_WEIGHTS.format(seed=seed))
    model = Captioner(encoder, len(vocab), enc_dim=128, emb_dim=128, hid_dim=256, dropout=0.3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    return model, optimizer, None, None


TRANSFORMER_LR = 5e-4


def build_transformer(seed):
    set_seed(seed)
    encoder = CNNGridEncoder()
    load_cnn25_weights(encoder, Q2_5_WEIGHTS.format(seed=seed))
    model = TransformerCaptioner(encoder, len(vocab))
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRANSFORMER_LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    return model, optimizer, scheduler, 1.0


# ===========================================================================
# Training: teacher forcing + token-level cross-entropy, best epoch on validation loss.
# ===========================================================================
def loss_fn(model, batch):
    images, caps = batch
    return caption_loss(model(images, caps[:, :-1]), caps[:, 1:])


def val_score_fn(model):
    return -validation_loss(model, cap_val)


def evaluate(model):
    result = {}
    for split, img_loader, cap_loader in [("val", img_val, cap_val), ("test", img_test, cap_test)]:
        generated = generate_captions(model, img_loader, vocab, MAX_LEN)
        hyps = [g.split() for g in generated]
        name = "validation" if split == "val" else "test"
        result[f"{split}_bleu4"] = bleu_score(generated, data[name]["captions"])
        result[f"{split}_loss"] = validation_loss(model, cap_loader)
        result[f"{split}_class_mention"] = class_mention_accuracy(hyps, data[name]["labels"])
        result[f"{split}_distinct1"] = distinct_ngrams(hyps, 1)
        result[f"{split}_distinct2"] = distinct_ngrams(hyps, 2)
    result["test_ppl"] = torch.tensor(result["test_loss"]).exp().item()
    result["test_examples"] = generated[:12]
    return result


results = {"rnn": [], "transformer": []}
models = {}
for name, build in [("rnn", build_rnn), ("transformer", build_transformer)]:
    for seed in SEEDS:
        print(f"\n===== {name}, seed {seed} =====", flush=True)
        model, optimizer, scheduler, grad_clip = build(seed)
        history = train(model, optimizer, loss_fn, cap_train, val_score_fn, EPOCHS,
                        scheduler=scheduler, grad_clip=grad_clip, device=device)
        r = evaluate(model)
        r.update(seed=seed, params=count_parameters(model),
                 seconds_per_epoch=sum(history["seconds"]) / len(history["seconds"]),
                 seconds_total=sum(history["seconds"]),
                 seconds_to_best=sum(history["seconds"][:history["best_epoch"]]),
                 best_epoch=history["best_epoch"],
                 train_loss=history["train_loss"],
                 val_loss=[-s for s in history["val_score"]])
        print(f"[{name} seed {seed}] val BLEU-4 {r['val_bleu4']:.2f} | test BLEU-4 "
              f"{r['test_bleu4']:.2f} | class mention {r['test_class_mention']:.3f} | "
              f"{r['seconds_per_epoch']:.1f} s/epoch", flush=True)
        results[name].append(r)
        if seed == SEEDS[0]:
            models[name] = model

with open(os.path.join(RESULTS_DIR, "q4_1_results.json"), "w") as f:
    json.dump(results, f, indent=2)


# ===========================================================================
# "(caption metrics, number of parameters, and training time)"
# ===========================================================================
def mean_std(values):
    t = torch.tensor(values, dtype=torch.float)
    return t.mean().item(), t.std().item()


columns = [("val BLEU-4", "val_bleu4", 2), ("test BLEU-4", "test_bleu4", 2),
           ("test ppl", "test_ppl", 2), ("class mention", "test_class_mention", 3),
           ("distinct-1", "test_distinct1", 0), ("distinct-2", "test_distinct2", 0),
           ("s/epoch", "seconds_per_epoch", 1), ("train s", "seconds_total", 0),
           ("best epoch", "best_epoch", 1)]
print(f"\n{'model':12s} {'params':>10s} " + " ".join(f"{c:>16s}" for c, _, _ in columns))
for name in ["rnn", "transformer"]:
    runs = results[name]
    cells = []
    for _, key, digits in columns:
        m, s = mean_std([r[key] for r in runs])
        cells.append(f"{m:.{digits}f} ± {s:.{digits}f}")
    print(f"{name:12s} {runs[0]['params']:>10,d} " + " ".join(f"{c:>16s}" for c in cells))

print("\nTest captions (seed 0):")
for i in range(12):
    print(f"{i:2d} {CLASSES[data['test']['labels'][i]]:10s} | RNN: {results['rnn'][0]['test_examples'][i]}")
    print(f"{'':13s} | TRF: {results['transformer'][0]['test_examples'][i]}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
for name in ["rnn", "transformer"]:
    r = results[name][0]
    epochs = range(1, len(r["train_loss"]) + 1)
    axes[0].plot(epochs, r["train_loss"], label=f"{name} train")
    axes[0].plot(epochs, r["val_loss"], "--", label=f"{name} validation")
    axes[1].plot(epochs, [torch.tensor(v).exp().item() for v in r["val_loss"]], label=name)
axes[0].set_ylabel("cross-entropy (nats/token)")
axes[1].set_ylabel("validation perplexity")
for ax in axes:
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
    ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "q4_1_curves.png"), dpi=150)
plt.close(fig)


# ===========================================================================
# "If you use cross-attention, visualize the attention over image regions for a few
#  generated words."
# ===========================================================================
VIS_IMAGES = [3, 5, 10]
VIS_WORDS = 8
model = models["transformer"].eval()
fig, axes = plt.subplots(len(VIS_IMAGES), VIS_WORDS + 1,
                         figsize=(1.8 * (VIS_WORDS + 1), 2.0 * len(VIS_IMAGES)))
for row, i in enumerate(VIS_IMAGES):
    image = img_test.dataset[i][0].unsqueeze(0).to(device)
    ids, attention = model.greedy(image, return_attention=True)
    words = vocab.decode(ids[0]).split()
    picture = data["test"]["images"][i].permute(1, 2, 0)
    axes[row, 0].imshow(picture)
    axes[row, 0].set_title(f"[{i}] {CLASSES[data['test']['labels'][i]]}", fontsize=8)
    for col in range(VIS_WORDS):
        ax = axes[row, col + 1]
        if col < len(words):
            heat = attention[0, col].reshape(1, 1, 8, 8)
            heat = F.interpolate(heat, size=(64, 64), mode="bilinear", align_corners=False)
            ax.imshow(picture)
            ax.imshow(heat[0, 0].cpu(), cmap="jet", alpha=0.5)
            ax.set_title(words[col], fontsize=9)
    for ax in axes[row]:
        ax.axis("off")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "q4_1_attention.png"), dpi=150)
plt.close(fig)
print("\nsaved", RESULTS_DIR + "/q4_1_results.json, q4_1_curves.png, q4_1_attention.png")
