"""Q3.2 - RNN captioner: image encoder + GRU decoder.

The default encoder (`--encoder cnn25`) is the CNN of Q2.5 (problem2_5.py) without its
classification layer: the GRU receives the penultimate layer, i.e. the 128 values obtained
after global average pooling, which are what the Q2.5 classifier used as input.

Training: teacher forcing + token-level cross-entropy (padding ignored).
Generation: greedy decoding. Evaluation: BLEU-4 on validation and test.

Run (in the folder with the skeleton code and problem3_1.py):
    python problem3_2.py --encoder cnn25 --epochs 20                    # CNN of Q2.5, end-to-end
    python problem3_2.py --encoder cnn25 --pretrain_epochs 20 --freeze  # classify first (Q2.5), then freeze
    # the CNNs trained and saved by problem2_5.py ({seed} is replaced by each seed):
    python problem3_2.py --encoder cnn25 --encoder_weights ../problem2/results/q2_5_cnn_seed{seed}.pt [--freeze]

Overview of the model (see Captioner below):
    image -> encoder -> features -> Linear+tanh -> initial hidden state h0 of the GRU
    tokens (<bos> w1 ... ) -> embedding -> GRU(h0) -> Linear -> logits over the vocabulary
"""
import argparse
import sys
import textwrap
from pathlib import Path

# data.py, load_data.py, metrics.py and train.py live in the parent folder of problem3/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import caption_loaders, channel_stats, image_loaders
from load_data import CLASSES, load_coco_dominant10
from metrics import accuracy, bleu4
from problem3_1 import (BOS_ID, EOS_ID, PAD_ID, Vocab, caption_loss, flatten,
                                tokenize)
from train import count_parameters, get_device, set_seed, train

# Extra keyword arguments for train(...): gradient clipping, early-stopping patience, scheduler...
# Check the names in train.py and fill them in, e.g. {"clip_grad_norm": 5.0, "patience": 5}.
# (Left empty here: no gradient clipping, no early stopping, no scheduler; the training loop
#  still restores the best epoch on the validation set. State this in the report.)
TRAIN_KWARGS = {}


# ----------------------------------------------------------------------------- encoders
class CNN25Encoder(nn.Module):
    """The CNN of Q2.5 without the classifier: 3 x (conv 3x3 -> ReLU -> max-pool 2x2) and global
    average pooling. images (B, 3, 64, 64) -> penultimate-layer features (B, 128)."""
    feat_dim = 128   # size of the output vector; Captioner uses it to size its init_h layer

    def __init__(self):
        super().__init__()
        # Attribute names (conv1..conv3) must match the keys of the state_dict saved by
        # problem2_5.py, so that load_cnn25_weights can load them.
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)   # (B, 32, 32, 32)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)   # (B, 64, 16, 16)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)   # (B, 128, 8, 8)
        return x.mean(dim=(2, 3))                    # (B, 128): the input of the Q2.5 classifier


class CNN25Classifier(nn.Module):
    """CNN25Encoder + the linear classification layer of Q2.5 (only for the optional pretraining)."""

    def __init__(self, encoder, num_classes=len(CLASSES)):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(encoder.feat_dim, num_classes)

    def forward(self, x):
        return self.classifier(self.encoder(x))


def load_cnn25_weights(encoder, path):
    """Load the conv weights saved by problem2_5.py (a state_dict of its CNN, which also holds the
    classifier). The classifier keys are ignored; every conv weight must be present."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    # strict=False: the file also contains the classifier weights, which the encoder lacks.
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    # Safety checks: no conv weight may be missing, and the only extra keys allowed are the
    # classifier ones (otherwise the architectures do not match).
    assert not missing, f"{path}: missing keys {missing}"
    assert all(k.startswith("classifier.") for k in unexpected), f"{path}: unexpected {unexpected}"
    print(f"loaded the Q2.5 CNN from {path}", flush=True)


def pretrain_encoder(encoder, data, img_loaders, device, epochs, seed, lr=1e-3):
    """Train the encoder on the Q2.1-Q2.5 classification task (10 classes), keeping the epoch with
    the best validation accuracy. Uses the training images only (no pretrained weights)."""
    img_train, img_val, _ = img_loaders
    clf = CNN25Classifier(encoder)   # shares the encoder module, so the encoder is trained in place

    @torch.no_grad()
    def val_acc(model):
        """Validation accuracy (the score the training loop maximizes to pick the best epoch)."""
        preds = torch.cat([model(x.to(device)).argmax(-1).cpu() for x, _ in img_val])
        return accuracy(preds, data["validation"]["labels"])

    set_seed(seed)
    optimizer = torch.optim.Adam(clf.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    # loss: cross-entropy between the 10-class logits and the class labels
    history = train(clf, optimizer, lambda m, b: F.cross_entropy(m(b[0]), b[1]), img_train,
                    val_score_fn=val_acc, epochs=epochs, scheduler=scheduler, device=device,
                    verbose=False)
    print(f"[seed {seed}] encoder pretrained on classification: "
          f"best val acc {max(history['val_score']):.4f} (epoch {history['best_epoch']})", flush=True)


class CNNEncoder(nn.Module):
    """images (B, 3, 64, 64) -> vector (B, out_dim). Replace by your CNN from Part 2
    (without the classification layer) if you prefer."""

    def __init__(self, out_dim=256, width=32):
        super().__init__()

        def block(i, o):
            # conv 3x3 (keeps the size) -> batch-norm -> ReLU -> max-pool (halves the size)
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))

        # 4 blocks: 64x64 -> 32 -> 16 -> 8 -> 4 spatially; channels 3 -> w -> 2w -> 4w -> 4w
        self.features = nn.Sequential(block(3, width), block(width, 2 * width),
                                      block(2 * width, 4 * width), block(4 * width, 4 * width))
        self.fc = nn.Linear(4 * width, out_dim)

    def forward(self, x):
        return self.fc(self.features(x).mean(dim=(2, 3)))  # global average pooling


class MLPEncoder(nn.Module):
    """images (B, 3, 64, 64) -> vector (B, out_dim), on the flattened pixels."""

    def __init__(self, out_dim=256, hidden=512, dropout=0.2):
        super().__init__()
        # flatten to 3*64*64 = 12288 values -> hidden layer -> out_dim vector
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 64 * 64, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, out_dim))

    def forward(self, x):
        return self.net(x)


# ----------------------------------------------------------------------------- captioner
class Captioner(nn.Module):
    """The image vector initializes the hidden state of a GRU, which reads the previous word and
    predicts the next one."""

    def __init__(self, encoder, vocab_size, enc_dim=256, emb_dim=128, hid_dim=256, dropout=0.3,
                 freeze_encoder=False):
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            # a frozen encoder receives no gradients and is never updated by the optimizer
            for p in encoder.parameters():
                p.requires_grad = False
        self.init_h = nn.Linear(enc_dim, hid_dim)                      # image features -> h0
        self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)  # <pad> embedding stays 0
        self.gru = nn.GRU(emb_dim, hid_dim, batch_first=True)          # inputs are (B, L, emb_dim)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hid_dim, vocab_size)                      # hidden state -> word scores

    def init_state(self, images):
        """Initial hidden state h0 of the GRU, computed from the image: (1, B, hid_dim)."""
        if self.freeze_encoder:
            # model.train() would put the encoder back in training mode (dropout/batch-norm
            # statistics), so a frozen encoder is forced to eval() at every call.
            self.encoder.eval()                 # a frozen encoder must not use dropout / batch-norm stats
        # No gradient graph through the encoder when it is frozen (saves time and memory).
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_encoder):
            features = self.encoder(images)
        # tanh keeps h0 in (-1, 1), the range of a GRU state; unsqueeze(0) adds the "number of
        # layers" dimension that nn.GRU expects for h0.
        return torch.tanh(self.init_h(features)).unsqueeze(0)  # (1, B, hid)

    def forward(self, images, tokens_in):
        """Teacher forcing: tokens_in (B, L) -> scores (B, L, V) for the next word."""
        # embed the (correct) previous words, run the GRU from h0, project every hidden state
        # to vocabulary scores. All L positions are computed in parallel.
        out, _ = self.gru(self.drop(self.embed(tokens_in)), self.init_state(images))
        return self.out(self.drop(out))

    @torch.no_grad()
    def greedy(self, images, max_len=20):
        """Greedy decoding: at each step take the most probable word. Returns (B, <=max_len) ids;
        positions after <eos> are filled with <pad>."""
        B, device = images.size(0), images.device
        h = self.init_state(images)
        word = torch.full((B, 1), BOS_ID, dtype=torch.long, device=device)  # start with <bos>
        finished = torch.zeros(B, dtype=torch.bool, device=device)  # which captions already ended
        generated = []
        for _ in range(max_len):
            o, h = self.gru(self.embed(word), h)                # one GRU step: (B, 1, hid)
            word = self.out(o[:, -1]).argmax(-1, keepdim=True)  # (B, 1) most probable next word
            word = word.masked_fill(finished.unsqueeze(1), PAD_ID)  # captions that ended: pad
            generated.append(word)
            finished = finished | (word.squeeze(1) == EOS_ID)   # mark captions that just emitted <eos>
            if finished.all():                                  # stop early if every caption ended
                break
        return torch.cat(generated, dim=1)


# ----------------------------------------------------------------------------- loss / eval
@torch.no_grad()
def validation_loss(model, caption_loader):
    """Token-level cross-entropy (nats per token) over a whole split, ignoring padding."""
    was_training = model.training
    model.eval()                                   # no dropout during evaluation
    device = next(model.parameters()).device
    total, count = 0.0, 0
    for images, caps in caption_loader:
        images, caps = images.to(device), caps.to(device)
        logits = model(images, caps[:, :-1])       # teacher forcing: input = all but the last token
        targets = caps[:, 1:]                      # target = all but the first token
        # reduction="sum" + a global token count gives the exact per-token average over the split
        # (an average of per-batch means would weight batches with fewer tokens too much).
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                                 ignore_index=PAD_ID, reduction="sum").item()
        count += (targets != PAD_ID).sum().item()
    model.train(was_training)                      # restore the previous mode
    return total / count


@torch.no_grad()
def generate_captions(model, image_loader, vocab, max_len=20):
    """Greedy captions for every image of a split, in dataset order (list of strings)."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    captions = []
    for images, _ in image_loader:
        ids = model.greedy(images.to(device), max_len).cpu()
        captions += [vocab.decode(row) for row in ids]   # ids -> words, stopping at <eos>
    model.train(was_training)
    return captions


def bleu_score(generated, references):
    """generated: list of N strings; references: data[split]["captions"] (N lists of 5 strings).
    NOTE: check the expected argument format in metrics.py (help(bleu4)) and adapt if needed."""
    hyps = [g.split() for g in generated]                       # generated words are already tokens
    refs = [[tokenize(c) for c in caps] for caps in references]  # same tokenizer as the vocabulary
    return bleu4(hyps, refs)


# ----------------------------------------------------------------------------- one run
def run(seed, args, data, vocab, loaders, device):
    """Train and evaluate one captioner for one seed. Returns a dict with the parameter count,
    learning curves, the trained model, and captions / BLEU-4 / loss for validation and test.
    (Also called by problem3_3.py.)"""
    cap_train, cap_val, _ = loaders["caption"]
    img_train, img_val, img_test = loaders["image"]

    set_seed(seed)
    if args.encoder == "cnn25":
        encoder = CNN25Encoder()                       # feat_dim 128 = penultimate layer of Q2.5
    else:
        encoder = (CNNEncoder if args.encoder == "cnn" else MLPEncoder)(out_dim=args.enc_dim)
        encoder.feat_dim = args.enc_dim
    enc_dim = encoder.feat_dim
    if args.encoder_weights:                    # the trained CNN of Q2.5 (problem2_5.py)
        load_cnn25_weights(encoder, args.encoder_weights.format(seed=seed))
    elif args.pretrain_epochs > 0:              # pretrain the encoder on classification
        encoder.to(device)
        pretrain_encoder(encoder, data, loaders["image"], device, args.pretrain_epochs, seed)
        set_seed(seed)                          # same init of the rest of the model for every setting
    model = Captioner(encoder, len(vocab), enc_dim=enc_dim, emb_dim=args.emb_dim,
                      hid_dim=args.hid_dim, dropout=args.dropout,
                      freeze_encoder=args.freeze).to(device)
    # Only trainable parameters go to the optimizer (the encoder is excluded when frozen).
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    train_log = []                                   # (sum of token losses, #tokens) per batch
    curves = {"train_loss": [], "val_loss": []}      # one entry per epoch

    def loss_fn(model, batch):                       # teacher forcing
        images, caps = batch
        # input = caps without the last token; target = caps without <bos> (shift by one)
        loss = caption_loss(model(images, caps[:, :-1]), caps[:, 1:])
        n = (caps[:, 1:] != PAD_ID).sum().item()     # number of real tokens in this batch
        train_log.append((loss.item() * n, n))       # to compute the exact per-token training loss
        return loss

    def val_score_fn(model):                         # higher is better -> minus the val loss
        val_loss = validation_loss(model, cap_val)
        # token-weighted average of the training loss over the epoch (dropout is on during training)
        n = sum(c for _, c in train_log)
        curves["train_loss"].append(sum(s for s, _ in train_log) / max(n, 1))
        curves["val_loss"].append(val_loss)
        train_log.clear()                            # reset for the next epoch
        print(f"[seed {seed}] epoch {len(curves['val_loss']):2d} | "
              f"train loss {curves['train_loss'][-1]:.3f} | val loss {val_loss:.3f} | "
              f"val ppl {torch.exp(torch.tensor(val_loss)).item():.1f}", flush=True)
        return -val_loss

    train(model, optimizer, loss_fn=loss_fn, train_loader=cap_train, val_score_fn=val_score_fn,
          epochs=args.epochs, **TRAIN_KWARGS)       # restores the best epoch (see train.py)

    # After training the model holds the best epoch (lowest validation loss); evaluate it.
    result = {"params": count_parameters(model), "curves": curves, "model": model}
    for split, loader in (("validation", img_val), ("test", img_test)):
        gen = generate_captions(model, loader, vocab, args.max_len)   # greedy captions
        result[f"{split}_captions"] = gen
        result[f"{split}_bleu4"] = bleu_score(gen, data[split]["captions"])
        result[f"{split}_loss"] = validation_loss(
            model, loaders["caption"][1 if split == "validation" else 2])
    return result


# ----------------------------------------------------------------------------- plots / examples
def plot_curves(curves, path="learning_curves.png"):
    """Training and validation loss (left) and perplexity = exp(loss) (right) per epoch."""
    import matplotlib.pyplot as plt
    epochs = range(1, len(curves["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    for key, label in (("train_loss", "train"), ("val_loss", "validation")):
        ax[0].plot(epochs, curves[key], label=label)
        ax[1].plot(epochs, [torch.exp(torch.tensor(v)).item() for v in curves[key]], label=label)
    ax[0].set_ylabel("cross-entropy (nats/token)")
    ax[1].set_ylabel("perplexity")
    for a in ax:
        a.set_xlabel("epoch")
        a.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def show_examples(data, generated, indices, path="examples.png"):
    """Grid with test images, the generated caption, and the first reference."""
    import matplotlib.pyplot as plt
    cols = 4
    rows = (len(indices) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.6 * rows))
    for ax in axes.flatten():
        ax.axis("off")
    for ax, i in zip(axes.flatten(), indices):
        ax.imshow(data["test"]["images"][i].permute(1, 2, 0))
        cls = CLASSES[data["test"]["labels"][i]]
        txt = f"[{i}, {cls}]\nGEN: {generated[i]}\nREF: {data['test']['captions'][i][0]}"
        ax.set_title("\n".join(textwrap.fill(line, 38) for line in txt.split("\n")), fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=["cnn25", "cnn", "mlp"], default="cnn25")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--enc_dim", type=int, default=256)
    parser.add_argument("--emb_dim", type=int, default=128)
    parser.add_argument("--hid_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--pretrain_epochs", type=int, default=0,
                        help="epochs of classification training (Q2.5 task) of the encoder before "
                             "captioning; 0 = the encoder is trained from scratch, with the captioner")
    parser.add_argument("--encoder_weights", default=None,
                        help="cnn25 only: file with the trained CNN of Q2.5 (saved by problem2_5.py); "
                             "'{seed}' in the path is replaced by the run's seed")
    parser.add_argument("--freeze", action="store_true",
                        help="keep the encoder fixed while training the GRU (needs --encoder_weights "
                             "or --pretrain_epochs > 0)")
    parser.add_argument("--min_freq", type=int, default=3)
    parser.add_argument("--max_len", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    # Invalid combinations of options
    if args.encoder_weights and (args.encoder != "cnn25" or args.pretrain_epochs > 0):
        parser.error("--encoder_weights needs --encoder cnn25 and cannot be combined with --pretrain_epochs")
    if args.freeze and not (args.encoder_weights or args.pretrain_epochs > 0):
        parser.error("--freeze needs --encoder_weights or --pretrain_epochs > 0")

    device = get_device()
    print("device:", device, flush=True)
    data = load_coco_dominant10()
    # normalization statistics and vocabulary come from the TRAINING split only
    mean, std = channel_stats(data["train"]["images"])
    vocab = Vocab(flatten(data["train"]["captions"]), min_freq=args.min_freq)
    loaders = {
        "caption": caption_loaders(data, vocab.encode, PAD_ID, args.batch_size, mean=mean, std=std),
        "image": image_loaders(data, args.batch_size, mean=mean, std=std),
    }

    # One full train + evaluation per seed
    results = []
    for s in args.seeds:
        r = run(s, args, data, vocab, loaders, device)
        print(f"seed {s} done: val BLEU-4 {r['validation_bleu4']:.4f}, "
              f"test BLEU-4 {r['test_bleu4']:.4f}", flush=True)
        results.append(r)

    # Summary: mean +- std over seeds
    for split in ("validation", "test"):
        b = torch.tensor([r[f"{split}_bleu4"] for r in results])
        print(f"{split} BLEU-4: {b.mean():.4f} +- {b.std():.4f}   (seeds {args.seeds})")
    for split in ("validation", "test"):
        l = torch.tensor([r[f"{split}_loss"] for r in results])
        print(f"{split} loss: {l.mean():.3f} +- {l.std():.3f}   perplexity: {l.exp().mean():.2f}")
    print("parameters:", results[0]["params"])

    plot_curves(results[0]["curves"])                       # curves of the first seed
    show_examples(data, results[0]["test_captions"], list(range(12)))
    for i in range(12):
        print(i, CLASSES[data["test"]["labels"][i]], "|", results[0]["test_captions"][i])