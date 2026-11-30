"""
Q2.2 (10 points) MLP.

Implement an MLP whose depth, width, activation function, and dropout probability are
configurable, and train it with the provided training loop, choosing the optimizer, the
learning-rate schedule (if any), the maximum number of epochs, and the early-stopping
patience. Tune the MLP on the validation set. Report the configuration you selected, how you
searched for it, its learning curves, and its test accuracy (mean ± std over 3 seeds). How
does it compare with the linear baseline?

Run from the project root:  python3 problem2/problem2_2.py [--trials 16]
"""
import argparse
import json
import math
import os
import random
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

import matplotlib
matplotlib.use("Agg")                 
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

import data
import load_data
from load_data import CLASSES
from metrics import accuracy
from train import count_parameters, set_seed, train


# ===========================================================================
# Data: same as Q2.1 (per-channel statistics from the training set only).
# ===========================================================================
load_data.download()
split = load_data.load_coco_dominant10()
mean, std = data.channel_stats(split["train"]["images"])

BATCH_SIZE = 64
train_loader, val_loader, test_loader = data.image_loaders(split, batch_size=BATCH_SIZE,
                                                           mean=mean, std=std)


# ===========================================================================
# "Implement an MLP whose depth, width, activation function, and dropout
#  probability are configurable."
# ===========================================================================
# Each hidden layer: Linear -> activation -> Dropout. Last layer: Linear (logits).
# With hidden_sizes=() it is exactly the linear classifier of Q2.1.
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
        x = x.flatten(1)          # (B, 3, 64, 64) -> (B, 12288): image as a flat vector
        return self.net(x)


ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}


def build_mlp(config):
    hidden_sizes = [config["width"]] * config["depth"]
    return MLP(3 * 64 * 64, len(CLASSES), hidden_sizes,
               ACTIVATIONS[config["activation"]], config["dropout"])


# ===========================================================================
# "... and train it with the provided training loop, choosing the optimizer,
#  the learning-rate schedule (if any), the maximum number of epochs, and the
#  early-stopping patience."
# ===========================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- The loss: train() calls loss_fn(model, batch) for every mini-batch (same as Q2.1). ---
def loss_fn(model, batch):
    images, labels = batch
    return F.cross_entropy(model(images), labels)


# --- The validation score: train() calls it after every epoch (same as Q2.1). ---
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


# --- "choosing the optimizer": SGD (with momentum) or Adam. ---
def make_optimizer(config, model):
    if config["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=config["lr"], momentum=config["momentum"])
    return torch.optim.Adam(model.parameters(), lr=config["lr"])


# --- "the learning-rate schedule (if any)": none or cosine annealing. ---
def make_scheduler(config, optimizer):
    if config["scheduler"] == "cosine":    
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    return None


# --- One training run ---
def run(config, seed, evaluate_test=False):
    set_seed(seed)
    model = build_mlp(config)
    optimizer = make_optimizer(config, model)
    scheduler = make_scheduler(config, optimizer)

    val_labels = split["validation"]["labels"]
    history = train(model, optimizer, loss_fn, train_loader,
                    val_score_fn=lambda m: evaluate_accuracy(m, val_loader, val_labels),
                    epochs=config["epochs"],            # maximum number of epochs
                    scheduler=scheduler,
                    patience=config["patience"],        # early stopping (None = off)
                    device=DEVICE, verbose=False)
    # train() restores the best validation epoch, so the test accuracy is for that checkpoint.

    result = {"seed": seed, "val_acc": max(history["val_score"]), "history": history}
    if evaluate_test:
        result["test_acc"] = evaluate_accuracy(model, test_loader, split["test"]["labels"])
    return result


def mean_std(values):
    """Mean and standard deviation over seeds, with torch (numpy is not allowed)."""
    values = torch.tensor(values)
    return values.mean().item(), values.std().item()


def describe(config):
    hidden = [config["width"]] * config["depth"]
    return (f"hidden={hidden} {config['activation']} dropout={config['dropout']} "
            f"{config['optimizer']} lr={config['lr']:.1e} scheduler={config['scheduler']}")


# ===========================================================================
# "Tune the MLP on the validation set. Report ... how you searched for it."
# ===========================================================================
# Random search in two steps:
#   1. sample --trials configurations and train each one with seed 0;
#   2. retrain the TOP_K best with the 3 seeds and keep the best validation mean.
# Only validation accuracy is used to choose; test accuracy is just reported.

MAX_EPOCHS = 30
PATIENCE = 6
TOP_K = 3


def sample_config(rng):
    optimizer = rng.choice(["sgd", "adam"])
    if optimizer == "sgd":
        low, high = 1e-3, 1e-1
    else:
        low, high = 1e-5, 1e-3
    return {
        "depth": rng.choice([1, 2, 3]),
        "width": rng.choice([128, 256, 512]),
        "activation": rng.choice(["relu", "gelu", "tanh"]),
        "dropout": rng.choice([0.0, 0.2, 0.4, 0.5]),
        "optimizer": optimizer,
        "lr": math.exp(rng.uniform(math.log(low), math.log(high))),
        "momentum": 0.9,                    
        "scheduler": rng.choice(["none", "cosine"]),
        "epochs": MAX_EPOCHS,
        "patience": PATIENCE,
    }


# Step 1
parser = argparse.ArgumentParser()
parser.add_argument("--trials", type=int, default=16, help="configurations in the random search")
args = parser.parse_args()

print(f"Random search: {args.trials} configurations, seed 0")
rng = random.Random(1234)
search = []
for i in range(args.trials):
    config = sample_config(rng)
    result = run(config, seed=0)
    search.append({"config": config, "val_acc": result["val_acc"],
                   "best_epoch": result["history"]["best_epoch"]})
    print(f"  [{i + 1}/{args.trials}] val {result['val_acc']:.4f}  {describe(config)}",
          flush=True)

search.sort(key=lambda s: s["val_acc"], reverse=True)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
with open(os.path.join(RESULTS_DIR, "q2_2_search.json"), "w") as f:
    json.dump(search, f, indent=2)

# Step 2
SEEDS = [0, 1, 2]
print(f"\nTop {TOP_K} configurations with seeds {SEEDS}")
best = None
for s in search[:TOP_K]:
    runs = [run(s["config"], seed, evaluate_test=True) for seed in SEEDS]
    val_mean, val_std = mean_std([r["val_acc"] for r in runs])
    print(f"  val {val_mean:.4f} ± {val_std:.4f}  {describe(s['config'])}", flush=True)
    if best is None or val_mean > best["val_mean"]:
        best = {"config": s["config"], "runs": runs, "val_mean": val_mean}


# ===========================================================================
# "How does it compare with the linear baseline?"
# ===========================================================================
# Linear classifier of Q2.1, with the same 3 seeds (seed 0 = Q2.1).
LINEAR_CONFIG = {"depth": 0, "width": 0, "activation": "relu", "dropout": 0.0,
                 "optimizer": "sgd", "lr": 0.01, "momentum": 0.0,
                 "scheduler": "none", "epochs": 20, "patience": None}
print(f"\nLinear baseline with seeds {SEEDS}")
linear_runs = [run(LINEAR_CONFIG, seed, evaluate_test=True) for seed in SEEDS]

# ===========================================================================
# "Report the configuration you selected ... and its test accuracy
#  (mean ± std over 3 seeds)."
# ===========================================================================
print("\nSelected configuration:", describe(best["config"]))
print(f"Max epochs {MAX_EPOCHS}, patience {PATIENCE}, batch size {BATCH_SIZE}")
print(f"\n{'model':10s} {'params':>10s} {'val acc':>16s} {'test acc':>16s}")
for name, config, runs in [("linear", LINEAR_CONFIG, linear_runs),
                           ("best MLP", best["config"], best["runs"])]:
    val_mean, val_std = mean_std([r["val_acc"] for r in runs])
    test_mean, test_std = mean_std([r["test_acc"] for r in runs])
    print(f"{name:10s} {count_parameters(build_mlp(config)):>10d} "
          f"{val_mean:.4f} ± {val_std:.4f} {test_mean:.4f} ± {test_std:.4f}")

with open(os.path.join(RESULTS_DIR, "q2_2_best.json"), "w") as f:
    json.dump({"best_config": best["config"], "best_runs": best["runs"],
               "linear_runs": linear_runs}, f, indent=2)


# ===========================================================================
# "... its learning curves."  (best MLP and linear baseline, one line per seed)
# ===========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
for name, runs, color in [("MLP", best["runs"], "tab:blue"),
                          ("linear", linear_runs, "tab:orange")]:
    for r in runs:
        epochs = range(1, len(r["history"]["train_loss"]) + 1)
        label = f"{name} seed {r['seed']}"
        ax1.plot(epochs, r["history"]["train_loss"], color=color, alpha=0.7, label=label)
        ax2.plot(epochs, r["history"]["val_score"], color=color, alpha=0.7, label=label)
ax1.set_title("Training loss")
ax1.set_xlabel("epoch")
ax1.set_ylabel("cross-entropy")
ax2.set_title("Validation accuracy")
ax2.set_xlabel("epoch")
ax2.set_ylabel("accuracy")
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle("Best MLP vs. linear baseline")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "q2_2_mlp_curves.png"), dpi=150)
plt.close(fig)
