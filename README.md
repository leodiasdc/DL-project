# Deep Learning 2026-27 Course Project: Image Classification -> Image Captioning

Code for all parts of the project on COCO-Dominant10-64 (64x64 images, 10 classes, 5 captions
per image). Every number in the report is produced by the scripts below, with seeds 0, 1 and 2.

## Setup

Python 3.10 or newer, then, from the project root:

```
pip install -r requirements.txt
python3 load_data.py          # downloads the dataset (~80 MB) into data/
```

Part 2 runs on a laptop CPU. Parts 3 and 4 were run on a GPU (Google Colab, T4); see
[Running on Colab](#running-on-colab).

## Layout

| Path | Contents |
|---|---|
| `load_data.py`, `data.py`, `train.py`, `metrics.py` | Skeleton code, **unchanged** (data loading, training loop, metrics). |
| `problem2/` | Part 2: classification with linear models, MLPs and a CNN. |
| `problem3/` | Part 3: captioning with a CNN/MLP encoder and a GRU decoder. |
| `problem4/` | Part 4 (bonus): Transformer decoder and pretrained ResNet-18 encoder. |
| `problem*/results/` | Outputs (JSON, logs, figures), created by the scripts (not versioned). |

Run every script **from the project root**. Each script is self-contained: its docstring quotes
the question it answers and says which files it needs.

## Part 2: Image classification (CPU)

The scripts must run in this order, because each reads the best configuration chosen (on
validation) by the previous one:

```
python3 problem2/problem2_1.py   # Q2.1 linear classifier
python3 problem2/problem2_2.py   # Q2.2 MLP random search        -> results/q2_2_best.json
python3 problem2/problem2_3.py   # Q2.3 one-factor study         -> results/q2_3_best.json
python3 problem2/problem2_4.py   # Q2.4 weights, shift, permutation -> results/q2_4_results.json
python3 problem2/problem2_5.py   # Q2.5 CNN                       -> results/q2_5_cnn_seed{0,1,2}.pt
```

Outputs go to `problem2/results/`. The CNN weights saved by `problem2_5.py`
(`q2_5_cnn_seed{0,1,2}.pt`) are reused as the image encoder in Parts 3 and 4.

## Part 3: Image captioning with an RNN (GPU recommended)

Needs `problem2/results/q2_5_cnn_seed{0,1,2}.pt` (run `problem2_5.py` first).

```
# Q3.1 tokenizer, vocabulary, caption lengths (writes caption_lengths.png in the current folder)
python3 problem3/problem3_1.py

# Q3.2 RNN captioner: Q2.5 CNN fine-tuned with a GRU decoder, 3 seeds
# (writes learning_curves.png and examples.png in the current folder)
python3 -u problem3/problem3_2.py --encoder_weights problem2/results/q2_5_cnn_seed{seed}.pt \
    | tee problem3/results/q3_2_output.txt

# Q3.3 encoder comparison (MLP vs CNN, frozen vs joint) and class mention accuracy
python3 -u problem3/problem3_3.py | tee problem3/results/q3_3_output.txt

# Q3.4 greedy vs beam search (sizes 1, 3, 5, with and without length normalization)
python3 -u problem3/problem3_4.py | tee problem3/results/q3_4_output.txt
```

`{seed}` in `--encoder_weights` is written literally: the script replaces it by each seed.
Other modes of `problem3_2.py` are listed in its docstring, for example `--pretrain_epochs 20
--freeze`. `problem3_3.py` writes `q3_3_results.json` and `q3_3_relations.png`;
`problem3_4.py` writes `q3_4_results.json`. Both are in `problem3/results/`.

## Part 4 (bonus): Transformers and pretrained models (GPU)

Needs `problem2/results/q2_5_cnn_seed{0,1,2}.pt`.

```
# Q4.1 GRU vs Transformer decoder (cross-attention to the 8x8 CNN grid), 3 seeds
python3 -u problem4/problem4_1.py | tee problem4/results/q4_1_output.txt

# Q4.2 Q2.5 CNN vs pretrained ResNet-18 (frozen / fine-tuned) with the GRU decoder, 3 seeds
python3 -u problem4/problem4_2.py | tee problem4/results/q4_2_output.txt
```

Outputs go to `problem4/results/`: `q4_1_results.json`, `q4_1_curves.png`, `q4_1_attention.png`,
`q4_2_results.json` and `q4_2_curves.png`. Q4.2 uses `torchvision.models.resnet18` with the
ImageNet weights, which are downloaded on the first run (~45 MB); this is allowed in Part 4 only.

## Running on Colab

Select *Runtime > Change runtime type > T4 GPU*, then in a cell:

```python
%cd /content
!git clone -q https://github.com/leodiasdc/DL-project.git
%cd /content/DL-project
!pip install -q -r requirements.txt
!mkdir -p problem2/results problem3/results problem4/results
# Part 2 first (or upload problem2/results/q2_5_cnn_seed*.pt if you already have them):
!python3 problem2/problem2_2.py && python3 problem2/problem2_3.py && python3 problem2/problem2_4.py && python3 problem2/problem2_5.py
!python3 -u problem3/problem3_3.py | tee problem3/results/q3_3_output.txt
```

The Colab disk is erased when the session ends. Copy `problem*/results/` to Google Drive or
download it.

## Reproducibility

- Seeds 0, 1, 2 (`train.set_seed`). The reported values are mean ± sample standard deviation
  over these seeds.
- Model selection (hyperparameters, best epoch, decoding setting) uses the validation split
  only. The test split is used only for the final numbers.
- On GPU, cuDNN is not deterministic, so a rerun can differ slightly from the reported values.

## Rules followed

Parts 2 and 3 use only `torch` (`nn`, `functional`, `optim`, `utils.data`),
`torchvision.transforms`, `matplotlib` (plots only), `tqdm` and the skeleton code: no `numpy`,
`scikit-learn`, training frameworks, pretrained weights or pretrained tokenizers. Part 4 adds
`torchvision.models` (Q4.2) and builds the Transformer blocks by hand from
`nn.MultiheadAttention`, without `nn.TransformerDecoderLayer` or similar ready-made blocks.
`pyarrow` and `Pillow` are used only inside `load_data.py`, to read the data files.
