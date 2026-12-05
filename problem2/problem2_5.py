"""
Q2.5 (8 points) From MLPs to CNNs.

Implement a small CNN for the same classification task, with a number of parameters
comparable to (or smaller than) that of your best MLP, and train it with the same protocol.
Compare the test accuracies of the linear baseline, your best MLP, and the CNN
(mean ± std over 3 seeds). Then repeat the shift and pixel-permutation experiments of
Question 2.4 with the CNN. Explain the differences using your answers to Question 1.1.

Needs results/q2_2_best.json, q2_3_best.json and q2_4_results.json
(run problem2_2.py, problem2_3.py and problem2_4.py first).
Run from the project root:  python3 problem2/problem2_5.py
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
from train import count_parameters, set_seed, train


# ===========================================================================
# Data: same as Q2.1 (per-channel statistics from the training set only).
# ===========================================================================
load_data.download()
split = load_data.load_coco_dominant10()
mean, std = data.channel_stats(split["train"]["images"])
BATCH_SIZE = 64


# ===========================================================================
# "Implement a small CNN for the same classification task."
# ===========================================================================
# 3 x (conv 3x3 -> ReLU -> max-pool 2x2), global average pooling, linear.
class CNN(nn.Module):
    def __init__(self, num_classes=len(CLASSES)):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):                              # x: (B, 3, 64, 64)
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)     # (B, 32, 32, 32)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)     # (B, 64, 16, 16)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)     # (B, 128, 8, 8)
        x = x.mean(dim=(2, 3))                         # global average pooling: (B, 128)
        return self.classifier(x)                      # (B, 10)


# ===========================================================================
# "... with a number of parameters comparable to (or smaller than) that of your
#  best MLP."
# ===========================================================================
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
with open(os.path.join(RESULTS_DIR, "q2_3_best.json")) as f:
    best_mlp = json.load(f)
best_config = best_mlp["best_config"]


def mlp_parameters(config, in_features=3 * 64 * 64, num_classes=len(CLASSES)):
    """Parameters of the MLP of Q2.2/Q2.3: weights + biases of each nn.Linear."""
    sizes = [in_features] + [config["width"]] * config["depth"] + [num_classes]
    return sum(n_in * n_out + n_out for n_in, n_out in zip(sizes[:-1], sizes[1:]))


cnn_params = count_parameters(CNN())
mlp_params = mlp_parameters(best_config)
linear_params = mlp_parameters({"width": 0, "depth": 0})
print(f"Parameters: linear {linear_params}, best MLP {mlp_params}, CNN {cnn_params}")
assert cnn_params <= mlp_params, "the CNN must not have more parameters than the best MLP"


# ===========================================================================
# "... and train it with the same protocol."
# ===========================================================================
# Same training settings as the best MLP (best_config from Q2.3), except the learning rate.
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
    """Train a CNN with the training settings of `config`. Returns the model (best validation
    epoch restored) and its validation and test accuracy."""
    train_loader, val_loader, test_loader = loaders
    set_seed(seed)
    model = CNN()
    optimizer = make_optimizer(config, model)
    scheduler = make_scheduler(config, optimizer)
    history = train(model, optimizer, loss_fn, train_loader,
                    val_score_fn=lambda m: evaluate_accuracy(m, val_loader,
                                                             split["validation"]["labels"]),
                    epochs=config["epochs"], scheduler=scheduler,
                    patience=config["patience"], device=DEVICE, verbose=False)
    result = {"seed": seed, "val_acc": max(history["val_score"]),
              "test_acc": evaluate_accuracy(model, test_loader, split["test"]["labels"]),
              "history": history}
    return model, result


def mean_std(values):
    values = torch.tensor(values)
    return values.mean().item(), values.std().item()


loaders = data.image_loaders(split, batch_size=BATCH_SIZE, mean=mean, std=std)

# Same protocol as the MLP: the learning rate is chosen by the mean validation accuracy
# over the 3 seeds.
CNN_LRS = [3e-4, 1e-3, 3e-3]
SEEDS = [0, 1, 2]
print("Choosing the CNN learning rate on validation, seeds", SEEDS, flush=True)
lr_search = []
for lr in CNN_LRS:
    models, results = [], []
    for seed in SEEDS:
        model, result = run(dict(best_config, lr=lr), seed, loaders)
        models.append(model)
        results.append(result)
    val_m, val_s = mean_std([r["val_acc"] for r in results])
    lr_search.append({"lr": lr, "val_mean": val_m, "val_std": val_s,
                      "models": models, "results": results})
    print(f"  lr {lr:.0e}: val {val_m:.4f} ± {val_s:.4f}", flush=True)

best = max(lr_search, key=lambda s: s["val_mean"])
cnn_config = dict(best_config, lr=best["lr"])
cnn_models = best["models"]
cnn_results = best["results"]
print(f"Chosen CNN learning rate: {best['lr']:.0e}")
for r in cnn_results:
    print(f"  seed {r['seed']}: val {r['val_acc']:.4f}  test {r['test_acc']:.4f}")

# Save the trained CNNs (best validation epoch, one per seed) so that Q3.2 can use them as image
# encoder: problem3/problem3_2.py --encoder cnn25 --encoder_weights problem2/results/q2_5_cnn_seed{seed}.pt
for seed, model in zip(SEEDS, cnn_models):
    torch.save({k: v.cpu() for k, v in model.state_dict().items()},
               os.path.join(RESULTS_DIR, f"q2_5_cnn_seed{seed}.pt"))
print("Saved the CNN weights to", os.path.join(RESULTS_DIR, "q2_5_cnn_seed{0,1,2}.pt"))


# ===========================================================================
# "Compare the test accuracies of the linear baseline, your best MLP, and the
#  CNN (mean ± std over 3 seeds)."
# ===========================================================================
with open(os.path.join(RESULTS_DIR, "q2_2_best.json")) as f:
    linear_results = json.load(f)["linear_runs"]
mlp_results = best_mlp["best_runs"]

print(f"\n{'model':10s} {'params':>10s} {'val acc':>16s} {'test acc':>16s}")
for name, params, results in [("linear", linear_params, linear_results),
                              ("best MLP", mlp_params, mlp_results),
                              ("CNN", cnn_params, cnn_results)]:
    val_m, val_s = mean_std([r["val_acc"] for r in results])
    test_m, test_s = mean_std([r["test_acc"] for r in results])
    print(f"{name:10s} {params:>10d} {val_m:.4f} ± {val_s:.4f} {test_m:.4f} ± {test_s:.4f}")


# ===========================================================================
# "Then repeat the shift ... experiment of Question 2.4 with the CNN."
# (same code as Q2.4)
# ===========================================================================
def shift_images(images, k, direction):
    if k == 0:
        return images
    shifted = torch.zeros_like(images)       # empty border = 0 = mean training color
    if direction == "horizontal":
        shifted[:, :, :, k:] = images[:, :, :, :-k]       # move right
    else:
        shifted[:, :, k:, :] = images[:, :, :-k, :]       # move down
    return shifted


SHIFTS = list(range(0, 9))
test_images = data.ImageDataset(split["test"]["images"], split["test"]["labels"],
                                mean, std).images
test_labels = split["test"]["labels"]

cnn_shift = {}
print("\nTest accuracy of the trained CNN on shifted test images (mean ± std over seeds):")
for direction in ["horizontal", "vertical"]:
    cnn_shift[direction] = []
    for k in SHIFTS:
        shifted = shift_images(test_images, k, direction)
        loader = DataLoader(TensorDataset(shifted, test_labels), batch_size=BATCH_SIZE)
        accs = [evaluate_accuracy(model, loader, test_labels) for model in cnn_models]
        acc_mean, acc_std = mean_std(accs)
        cnn_shift[direction].append({"shift": k, "mean": acc_mean, "std": acc_std})
        print(f"  {direction:10s} shift {k}: {acc_mean:.4f} ± {acc_std:.4f}")

# Plot the CNN next to the MLP numbers of Q2.4.
with open(os.path.join(RESULTS_DIR, "q2_4_results.json")) as f:
    q2_4 = json.load(f)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, direction in zip(axes, ["horizontal", "vertical"]):
    for name, shift_results in [("best MLP", q2_4["shift"][direction]),
                                ("CNN", cnn_shift[direction])]:
        ax.errorbar(SHIFTS, [r["mean"] for r in shift_results],
                    yerr=[r["std"] for r in shift_results], marker="o", capsize=3, label=name)
    ax.axhline(1 / len(CLASSES), color="gray", linestyle="--", label="chance (0.1)")
    ax.set_title(f"{direction} shift")
    ax.set_xlabel("shift (pixels)")
    ax.grid(alpha=0.3)
    ax.legend()
axes[0].set_ylabel("test accuracy")
fig.suptitle("Shifted test images: MLP vs. CNN")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "q2_5_shift.png"), dpi=150)
plt.close(fig)


# ===========================================================================
# "... and pixel-permutation experiments of Question 2.4 with the CNN."
# (same permutation and code as Q2.4: same PERMUTATION_SEED)
# ===========================================================================
PERMUTATION_SEED = 0
generator = torch.Generator().manual_seed(PERMUTATION_SEED)
permutation = torch.randperm(64 * 64, generator=generator)


def permute_pixels(images):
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

print("\nRetraining the CNN from scratch on permuted images, seeds", SEEDS, flush=True)
cnn_permuted = [run(cnn_config, seed, permuted_loaders)[1] for seed in SEEDS]

print(f"\n{'model':10s} {'images':10s} {'test acc':>16s}")
for name, normal, permuted in [("best MLP", q2_4["normal"], q2_4["permuted"]),
                               ("CNN", cnn_results, cnn_permuted)]:
    for images, results in [("normal", normal), ("permuted", permuted)]:
        test_m, test_s = mean_std([r["test_acc"] for r in results])
        print(f"{name:10s} {images:10s} {test_m:.4f} ± {test_s:.4f}")

with open(os.path.join(RESULTS_DIR, "q2_5_results.json"), "w") as f:
    json.dump({"config": cnn_config,
               "lr_search": [{"lr": s["lr"], "val_mean": s["val_mean"], "val_std": s["val_std"]}
                             for s in lr_search],
               "cnn_params": cnn_params, "mlp_params": mlp_params,
               "cnn": cnn_results, "shift": cnn_shift, "permuted": cnn_permuted}, f, indent=2)