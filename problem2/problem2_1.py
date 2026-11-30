"""
Q2.1 (5 points) Data and a linear baseline.

Load the data with the provided data loaders, normalizing the inputs with per-channel
statistics computed on the training set only (channel_stats in data.py). Report the number
of examples in each split, the class distribution, and the normalization statistics. Then
train a linear classifier, i.e., an MLP with no hidden layer (multinomial logistic
regression), with mini-batch SGD and the provided training loop, and plot the training loss
and the validation accuracy per epoch. Report the test accuracy of the checkpoint with the
best validation accuracy.

Run from the project root:  python3 problem2/problem2_1.py
"""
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

import data
import load_data
from load_data import CLASSES
from metrics import accuracy
from train import count_parameters, set_seed, train


# ===========================================================================
# "Load the data with the provided data loaders, normalizing the inputs with
#  per-channel statistics computed on the training set only (channel_stats)."
# ===========================================================================
load_data.download()
split = load_data.load_coco_dominant10()

mean, std = data.channel_stats(split["train"]["images"])   # training set only

BATCH_SIZE = 64
train_loader, val_loader, test_loader = data.image_loaders(split, batch_size=BATCH_SIZE,
                                                           mean=mean, std=std)


# ===========================================================================
# "Report the number of examples in each split, the class distribution,
#  and the normalization statistics."
# ===========================================================================
print("Examples per split:")
for name in data.SPLITS:
    print(f"  {name}: {len(split[name]['labels'])}")

print("\nClass distribution:")
print("  class         train  validation  test")
for c, class_name in enumerate(CLASSES):
    counts = [(split[name]["labels"] == c).sum().item() for name in data.SPLITS]
    print(f"  {class_name:12s} {counts[0]:5d} {counts[1]:11d} {counts[2]:5d}")

print("\nNormalization statistics (training set):")
print("  mean (R, G, B):", [round(x, 4) for x in mean.tolist()])
print("  std  (R, G, B):", [round(x, 4) for x in std.tolist()])


# ===========================================================================
# "Train a linear classifier, i.e., an MLP with no hidden layer (multinomial
#  logistic regression), with mini-batch SGD and the provided training loop."
# ===========================================================================

class LinearClassifier(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.linear = nn.Linear(in_features, num_classes)

    def forward(self, x):
        x = x.flatten(1)          # (B, 3, 64, 64) -> (B, 12288): image as a flat vector
        return self.linear(x)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- The loss: train() calls loss_fn(model, batch) for every mini-batch. ---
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


# --- The validation score: train() calls it after every epoch to pick the best epoch. ---
def evaluate_accuracy(model, loader, labels):
    return accuracy(predict(model, loader), labels)


SEED = 0
LR = 0.01
EPOCHS = 20

set_seed(SEED)
model = LinearClassifier(in_features=3 * 64 * 64, num_classes=len(CLASSES))
optimizer = torch.optim.SGD(model.parameters(), lr=LR)    

print(f"\nLinear model parameters: {count_parameters(model)}")
print(f"Training: SGD lr={LR}, batch size {BATCH_SIZE}, {EPOCHS} epochs, seed {SEED}")

val_labels = split["validation"]["labels"]
history = train(model, optimizer, loss_fn, train_loader,
                val_score_fn=lambda m: evaluate_accuracy(m, val_loader, val_labels),
                epochs=EPOCHS, device=DEVICE)


# ===========================================================================
# "Plot the training loss and the validation accuracy per epoch."
# ===========================================================================
epochs = range(1, len(history["train_loss"]) + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(epochs, history["train_loss"])
ax1.set_title("Training loss")
ax1.set_xlabel("epoch")
ax1.set_ylabel("cross-entropy")
ax2.plot(epochs, history["val_score"])
ax2.axvline(history["best_epoch"], color="gray", linestyle="--", label="best epoch")
ax2.set_title("Validation accuracy")
ax2.set_xlabel("epoch")
ax2.set_ylabel("accuracy")
ax2.legend()
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
fig.suptitle("Linear classifier")
fig.tight_layout()

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
fig.savefig(os.path.join(RESULTS_DIR, "q2_1_linear.png"), dpi=150)
plt.close(fig)


# ===========================================================================
# "Report the test accuracy of the checkpoint with the best validation accuracy."
# ===========================================================================
test_acc = evaluate_accuracy(model, test_loader, split["test"]["labels"])
print(f"\nBest epoch: {history['best_epoch']}")
print(f"Validation accuracy: {max(history['val_score']):.4f}")
print(f"Test accuracy: {test_acc:.4f}")
