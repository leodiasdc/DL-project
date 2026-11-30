"""
Q2.3 (10 points) A rigorous empirical study.

Study the effect of at least three design choices, e.g., depth, width, learning rate and
optimizer, regularization (dropout or weight decay), input normalization, data augmentation,
or batch size. Change one factor at a time with respect to your best configuration, keep
everything else fixed, and give all runs the same budget (number of epochs or updates).
Present the results in tables with mean ± std over 3 seeds, and discuss which differences
are meaningful given the variability across seeds, and where you observe underfitting or
overfitting. For your best model, report the per-class accuracies and the confusion matrix.
Which classes get confused, and why might that be?

Needs results/q2_2_best.json (run problem2_2.py first).
Run from the project root:  python3 problem2/problem2_3.py
"""
import json
import os
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import data
import load_data
from load_data import CLASSES
from metrics import accuracy, confusion_matrix, per_class_accuracy
from train import set_seed, train


# ===========================================================================
# Data: same as Q2.1.
# ===========================================================================
load_data.download()
split = load_data.load_coco_dominant10()
mean, std = data.channel_stats(split["train"]["images"])

BATCH_SIZE = 64
train_loader, val_loader, test_loader = data.image_loaders(split, batch_size=BATCH_SIZE,
                                                           mean=mean, std=std)

# Unshuffled training loader, for the training accuracy.
train_eval_loader = DataLoader(
    data.ImageDataset(split["train"]["images"], split["train"]["labels"], mean, std),
    batch_size=BATCH_SIZE, shuffle=False)


# ===========================================================================
# Model and training: same as Q2.2.
# ===========================================================================
class MLP(nn.Module):
    def __init__(self, in_features, num_classes, hidden_sizes=(), activation=nn.ReLU,
                 dropout=0.0):
        super().__init__()
        layers = []
        prev_size = in_features
        for size in hidden_sizes:
            layers.append(nn.Linear(prev_size, size))
            layers.append(activation())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_size = size
        layers.append(nn.Linear(prev_size, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = x.flatten(1)          # (B, 3, 64, 64) -> (B, 12288)
        return self.net(x)


ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}


def build_mlp(config):
    hidden_sizes = [config["width"]] * config["depth"]
    return MLP(3 * 64 * 64, len(CLASSES), hidden_sizes,
               ACTIVATIONS[config["activation"]], config["dropout"])


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def loss_fn(model, batch):
    images, labels = batch
    return F.cross_entropy(model(images), labels)


def predict(model, loader):
    model.eval()
    preds = []
    with torch.no_grad():
        for images, _ in loader:
            logits = model(images.to(DEVICE))
            preds.append(logits.argmax(dim=1).cpu())
    return torch.cat(preds)


def evaluate_accuracy(model, loader, labels):
    return accuracy(predict(model, loader), labels)


def make_optimizer(config, model):
    if config["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=config["lr"], momentum=config["momentum"])
    return torch.optim.Adam(model.parameters(), lr=config["lr"])


def make_scheduler(config, optimizer):
    if config["scheduler"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    return None


def run(config, seed):
    """Returns the accuracies and the test predictions of one training run."""
    set_seed(seed)
    model = build_mlp(config)
    optimizer = make_optimizer(config, model)
    scheduler = make_scheduler(config, optimizer)
    history = train(model, optimizer, loss_fn, train_loader,
                    val_score_fn=lambda m: evaluate_accuracy(m, val_loader,
                                                             split["validation"]["labels"]),
                    epochs=config["epochs"], scheduler=scheduler,
                    patience=config["patience"], device=DEVICE, verbose=False)
    test_preds = predict(model, test_loader)
    result = {
        "seed": seed,
        "train_acc": evaluate_accuracy(model, train_eval_loader, split["train"]["labels"]),
        "val_acc": max(history["val_score"]),
        "test_acc": accuracy(test_preds, split["test"]["labels"]),
        "best_epoch": history["best_epoch"],
    }
    return result, test_preds


def mean_std(values):
    values = torch.tensor(values, dtype=torch.float)
    return values.mean().item(), values.std().item()


# ===========================================================================
# "Study the effect of at least three design choices ... Change one factor at
#  a time with respect to your best configuration, keep everything else fixed,
#  and give all runs the same budget (number of epochs)."
# ===========================================================================
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
with open(os.path.join(RESULTS_DIR, "q2_2_best.json")) as f:
    BASE = json.load(f)["best_config"]
BASE["patience"] = None        # no early stopping: every run trains BASE["epochs"] epochs

lr = BASE["lr"]
FACTORS = {
    "lr": [lr / 4, lr / 2, lr, lr * 2, lr * 4],
    "depth": [1, 2, 3],
    "dropout": [0.0, 0.2, 0.5],
}
SEEDS = [0, 1, 2]

print("Base configuration:", BASE)
print(f"Seeds {SEEDS}\n")

# The base configuration is trained once and reused in every table.
base_runs = [run(BASE, seed) for seed in SEEDS]

all_configs = [(BASE, base_runs)]
for factor, values in FACTORS.items():

    # =======================================================================
    # "Present the results in tables with mean ± std over 3 seeds."
    # =======================================================================
    print(f"Factor: {factor}   (* = base configuration)")
    print(f"  {'value':>9s}  {'train acc':>15s}  {'val acc':>15s}  {'test acc':>15s}")
    for value in values:
        if value == BASE[factor]:
            runs = base_runs
        else:
            config = dict(BASE)
            config[factor] = value
            runs = [run(config, seed) for seed in SEEDS]
            all_configs.append((config, runs))

        train_m, train_s = mean_std([r["train_acc"] for r, _ in runs])
        val_m, val_s = mean_std([r["val_acc"] for r, _ in runs])
        test_m, test_s = mean_std([r["test_acc"] for r, _ in runs])
        mark = "*" if value == BASE[factor] else " "
        print(f" {mark}{value:>9.3g}  {train_m:.4f} ± {train_s:.4f}  {val_m:.4f} ± {val_s:.4f}"
              f"  {test_m:.4f} ± {test_s:.4f}", flush=True)
    print()


# ===========================================================================
# "For your best model, report the per-class accuracies and the confusion matrix."
# ===========================================================================
# Best model = highest mean validation accuracy.
best_config, best_runs = max(all_configs,
                             key=lambda c: mean_std([r["val_acc"] for r, _ in c[1]])[0])
print("Best configuration:", best_config)

test_labels = split["test"]["labels"]
per_class = torch.stack([per_class_accuracy(preds, test_labels) for _, preds in best_runs])
print("\nPer-class test accuracy (mean ± std over seeds):")
for c, class_name in enumerate(CLASSES):
    print(f"  {class_name:12s} {per_class[:, c].mean():.4f} ± {per_class[:, c].std():.4f}")

# Confusion matrix summed over the 3 seeds.
matrix = sum(confusion_matrix(preds, test_labels) for _, preds in best_runs)

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(matrix, cmap="Blues")
ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
ax.set_yticks(range(len(CLASSES)), CLASSES)
ax.set_xlabel("predicted class")
ax.set_ylabel("true class")
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
        ax.text(j, i, int(matrix[i, j]), ha="center", va="center", color=color, fontsize=8)
fig.colorbar(im, ax=ax)
ax.set_title("Best MLP: test confusion matrix (sum over 3 seeds)")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "q2_3_confusion_matrix.png"), dpi=150)
plt.close(fig)


# ===========================================================================
# "Which classes get confused?"
# ===========================================================================
off_diagonal = matrix.clone()
off_diagonal.fill_diagonal_(0)
counts, positions = off_diagonal.flatten().sort(descending=True)
print("\nMost frequent confusions (true -> predicted, count over 3 seeds):")
for count, position in zip(counts[:5].tolist(), positions[:5].tolist()):
    i, j = divmod(position, len(CLASSES))
    print(f"  {CLASSES[i]:12s} -> {CLASSES[j]:12s} {count}")

# Q2.4 and Q2.5 start from this configuration.
with open(os.path.join(RESULTS_DIR, "q2_3_best.json"), "w") as f:
    json.dump({"best_config": best_config, "best_runs": [r for r, _ in best_runs]}, f, indent=2)
