"""
Q2.4 (7 points) Inductive biases of MLPs.

Visualize the first-layer weights of some hidden units (and the class templates of your
linear baseline) as images, and comment on the patterns you see. Then run two controlled
experiments: (i) evaluate your trained MLP on test images shifted by 1, 2, ... pixels;
(ii) choose one fixed random permutation of the pixel positions, apply it to all images
(training, validation, and test), and retrain your best MLP from scratch. Explain the
results: what do they say about the assumptions an MLP makes about images? Keep this code,
since you will repeat these experiments with a CNN in Question 2.5.

Needs results/q2_3_best.json (run problem2_3.py first).
Run from the project root:  python3 problem2/problem2_4.py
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
from torch.utils.data import DataLoader, Dataset, TensorDataset

import data
import load_data
from load_data import CLASSES
from metrics import accuracy
from train import set_seed, train


# ===========================================================================
# Data: same as Q2.1 (per-channel statistics from the training set only).
# ===========================================================================
load_data.download()
split = load_data.load_coco_dominant10()
mean, std = data.channel_stats(split["train"]["images"])
BATCH_SIZE = 64


# ===========================================================================
# The model and training: same code as Q2.3.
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


def run(config, seed, loaders):
    """Train build_mlp(config) on the given (train, val, test) loaders. Returns the model
    (best validation epoch restored) and its validation and test accuracy."""
    train_loader, val_loader, test_loader = loaders
    set_seed(seed)
    model = build_mlp(config)
    optimizer = make_optimizer(config, model)
    scheduler = make_scheduler(config, optimizer)
    history = train(model, optimizer, loss_fn, train_loader,
                    val_score_fn=lambda m: evaluate_accuracy(m, val_loader,
                                                             split["validation"]["labels"]),
                    epochs=config["epochs"], scheduler=scheduler,
                    patience=config["patience"], device=DEVICE, verbose=False)
    result = {"seed": seed, "val_acc": max(history["val_score"]),
              "test_acc": evaluate_accuracy(model, test_loader, split["test"]["labels"])}
    return model, result


def mean_std(values):
    values = torch.tensor(values)
    return values.mean().item(), values.std().item()


RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
with open(os.path.join(RESULTS_DIR, "q2_3_best.json")) as f:
    best_config = json.load(f)["best_config"]
SEEDS = [0, 1, 2]

loaders = data.image_loaders(split, batch_size=BATCH_SIZE, mean=mean, std=std)
print("Training the best MLP with seeds", SEEDS, flush=True)
mlp_models = []
normal_results = []
for seed in SEEDS:
    model, result = run(best_config, seed, loaders)
    mlp_models.append(model)
    normal_results.append(result)


# ===========================================================================
# "Visualize the first-layer weights of some hidden units (and the class
#  templates of your linear baseline) as images."
# ===========================================================================
# Each row of the first layer (12288 weights) reshaped to 3x64x64 and rescaled to [0, 1].
def weights_as_images(weight):
    """weight: (n, 12288) -> (n, 64, 64, 3) in [0, 1], ready for plt.imshow."""
    images = weight.detach().reshape(-1, 3, 64, 64)
    low = images.amin(dim=(1, 2, 3), keepdim=True)
    high = images.amax(dim=(1, 2, 3), keepdim=True)
    images = (images - low) / (high - low)
    return images.permute(0, 2, 3, 1)          # (n, 3, H, W) -> (n, H, W, 3)


def plot_image_grid(images, titles, filename, suptitle, columns=5):
    rows = (len(images) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(2 * columns, 2.2 * rows))
    for ax in axes.flatten():
        ax.axis("off")
    for ax, image, title in zip(axes.flatten(), images, titles):
        ax.imshow(image)
        ax.set_title(title, fontsize=9)
    fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, filename), dpi=150)
    plt.close(fig)


# Linear baseline of Q2.1 (seed 0).
LINEAR_CONFIG = {"depth": 0, "width": 0, "activation": "relu", "dropout": 0.0,
                 "optimizer": "sgd", "lr": 0.01, "momentum": 0.0,
                 "scheduler": "none", "epochs": 20, "patience": None}
linear_loaders = data.image_loaders(split, batch_size=BATCH_SIZE, mean=mean, std=std)
print("Training the linear baseline (seed 0)", flush=True)
linear_model, _ = run(LINEAR_CONFIG, 0, linear_loaders)
linear_weight = linear_model.net[0].weight.cpu()                  # (10, 12288)
plot_image_grid(weights_as_images(linear_weight), CLASSES, "q2_4_linear_templates.png",
                "Linear baseline: class templates")

# Best MLP (seed 0): first 20 hidden units.
NUM_UNITS = 20
mlp_weight = mlp_models[0].net[0].weight[:NUM_UNITS].cpu()        # (20, 12288)
plot_image_grid(weights_as_images(mlp_weight), [f"unit {u}" for u in range(NUM_UNITS)],
                "q2_4_mlp_first_layer.png", "Best MLP: first-layer weights (seed 0)")


# ===========================================================================
# "(i) evaluate your trained MLP on test images shifted by 1, 2, ... pixels."
# ===========================================================================
# Empty border filled with 0 (= mean training color after normalization).
def shift_images(images, k, direction):
    if k == 0:
        return images
    shifted = torch.zeros_like(images)
    if direction == "horizontal":
        shifted[:, :, :, k:] = images[:, :, :, :-k]       # move right
    else:
        shifted[:, :, k:, :] = images[:, :, :-k, :]       # move down
    return shifted


SHIFTS = list(range(0, 9))                                # 0, 1, ..., 8 pixels
test_images = data.ImageDataset(split["test"]["images"], split["test"]["labels"],
                                mean, std).images        # (1000, 3, 64, 64), normalized
test_labels = split["test"]["labels"]

shift_results = {}
print("\nTest accuracy of the trained MLP on shifted test images (mean ± std over seeds):")
for direction in ["horizontal", "vertical"]:
    shift_results[direction] = []
    for k in SHIFTS:
        shifted = shift_images(test_images, k, direction)
        loader = DataLoader(TensorDataset(shifted, test_labels), batch_size=BATCH_SIZE)
        accs = [evaluate_accuracy(model, loader, test_labels) for model in mlp_models]
        acc_mean, acc_std = mean_std(accs)
        shift_results[direction].append({"shift": k, "mean": acc_mean, "std": acc_std})
        print(f"  {direction:10s} shift {k}: {acc_mean:.4f} ± {acc_std:.4f}")

fig, ax = plt.subplots(figsize=(6, 4))
for direction in ["horizontal", "vertical"]:
    means = [r["mean"] for r in shift_results[direction]]
    stds = [r["std"] for r in shift_results[direction]]
    ax.errorbar(SHIFTS, means, yerr=stds, marker="o", capsize=3, label=f"{direction} shift")
ax.axhline(1 / len(CLASSES), color="gray", linestyle="--", label="chance (0.1)")
ax.set_xlabel("shift (pixels)")
ax.set_ylabel("test accuracy")
ax.set_title("Best MLP on shifted test images")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "q2_4_shift.png"), dpi=150)
plt.close(fig)


# ===========================================================================
# "(ii) choose one fixed random permutation of the pixel positions, apply it to
#  all images (training, validation, and test), and retrain your best MLP from
#  scratch."
# ===========================================================================
# One fixed permutation of the 64*64 pixel positions (channels move together).
PERMUTATION_SEED = 0
generator = torch.Generator().manual_seed(PERMUTATION_SEED)
permutation = torch.randperm(64 * 64, generator=generator)


def permute_pixels(images):
    """Works for one image (3, 64, 64) or a batch (N, 3, 64, 64)."""
    flat = images.flatten(-2)                 # (..., 3, 4096)
    return flat[..., permutation].unflatten(-1, (64, 64))


class PermutedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        image, label = self.dataset[i]
        return permute_pixels(image), label


datasets = data.image_datasets(split, mean, std)
permuted_loaders = tuple(
    DataLoader(PermutedDataset(datasets[name]), batch_size=BATCH_SIZE, shuffle=name == "train")
    for name in data.SPLITS)

examples = split["train"]["images"][:5]
fig, axes = plt.subplots(2, 5, figsize=(10, 4.4))
for i in range(5):
    axes[0, i].imshow(examples[i].permute(1, 2, 0))
    axes[1, i].imshow(permute_pixels(examples[i]).permute(1, 2, 0))
    axes[0, i].set_title(CLASSES[split["train"]["labels"][i].item()], fontsize=9)
for ax in axes.flatten():
    ax.axis("off")
fig.suptitle("Original (top) and pixel-permuted (bottom) training images")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "q2_4_permuted_examples.png"), dpi=150)
plt.close(fig)

print("\nRetraining the best MLP from scratch on permuted images, seeds", SEEDS, flush=True)
permuted_results = [run(best_config, seed, permuted_loaders)[1] for seed in SEEDS]

print(f"\n{'images':10s} {'val acc':>16s} {'test acc':>16s}")
for name, results in [("normal", normal_results), ("permuted", permuted_results)]:
    val_m, val_s = mean_std([r["val_acc"] for r in results])
    test_m, test_s = mean_std([r["test_acc"] for r in results])
    print(f"{name:10s} {val_m:.4f} ± {val_s:.4f} {test_m:.4f} ± {test_s:.4f}")

# Q2.5 compares the CNN with these numbers.
with open(os.path.join(RESULTS_DIR, "q2_4_results.json"), "w") as f:
    json.dump({"config": best_config, "shift": shift_results, "normal": normal_results,
               "permuted": permuted_results}, f, indent=2)
