# ResNet-18 transfer learning: Pokémon classification (150 classes)

This part fine-tunes an ImageNet-pretrained ResNet-18 (from Torchvision) on the Kaggle
[Pokemon Classification](https://www.kaggle.com/datasets/lantian773030/pokemonclassification) dataset.

## Files

| File | Purpose |
|---|---|
| `data_utils.py` | Finds and downloads the dataset, cleans it (unreadable files, duplicates), makes a stratified 70/15/15 split, and provides the Dataset class and transforms. **Shared with the custom CNN.** |
| `train_resnet18.py` | Trains, validates and tests the model, and writes the metrics and plots. |
| `predict.py` | Gives the top-5 predictions with confidence scores for any image. |
| `requirements.txt` | Dependencies. |

## Running on Google Colab

Set **Runtime → Change runtime type → GPU** first.

```python
!git clone https://github.com/<your-team>/<your-repo>.git
%cd <your-repo>
!pip install -q kagglehub

# Option A: download automatically (Colab may ask for your Kaggle login)
!python train_resnet18.py

# Option B: you already have the unzipped data
!python train_resnet18.py --data_dir /content/PokemonData
```

The first run writes `splits.json`. **Commit this file** so that everyone, and the custom CNN,
trains and tests on exactly the same images. Later runs reuse it automatically.

A full run of about 20 epochs should take roughly 10–15 minutes on a Colab T4 GPU.

## Useful options

| Flag | Default | Notes |
|---|---|---|
| `--epochs` | 20 | Early stopping is set with `--patience` (default 6). |
| `--freeze_epochs` | 2 | Trains only the new 150-way head first, then fine-tunes the whole network. |
| `--backbone_lr` / `--head_lr` | 1e-4 / 1e-3 | AdamW with cosine LR decay. |
| `--train_frac` | 1.0 | Use e.g. 0.25 / 0.5 / 0.75 for the training-set-size experiment. Val and test sets are unchanged. |
| `--no_pretrained` | off | Same ResNet-18 trained from random weights: an ablation showing how much transfer learning helps. |
| `--out_dir` | `outputs/resnet18` | Use a different folder for each experiment. |

Training-set-size experiment:

```bash
for f in 0.25 0.5 0.75 1.0; do
  python train_resnet18.py --train_frac $f --out_dir outputs/resnet18_frac$f
done
```

## Outputs (`--out_dir`)

- `test_metrics.json`: test top-1 accuracy, top-5 accuracy, macro-F1 and loss
- `loss_curves.png`, `accuracy_curves.png`, `history.csv`: training and validation curves
- `confusion_matrix.png`: 150×150 row-normalised confusion matrix
- `most_confused_pairs.csv`: the most frequent true → predicted mistakes
- `classification_report.txt`: precision, recall and F1 for each class
- `dataset_report.json`: images per class, removed duplicates and unreadable files
- `best_model.pt`: best checkpoint by validation accuracy. **Don't commit it to git (~45 MB).** Add `*.pt` to `.gitignore` and share it with Google Drive or GitHub Releases.

## Top-5 prediction

```bash
python predict.py my_pokemon.png --checkpoint outputs/resnet18/best_model.pt
```

```python
from predict import load_model, predict_top5
model, names, tf = load_model("outputs/resnet18/best_model.pt")
predict_top5("my_pokemon.png", model, names, tf)
# [('Pikachu', 0.93), ('Raichu', 0.03), ...]
```

## Design notes (for the report)

- **Cleaning:** exact duplicate files (by MD5) are removed *before* the split, so no image can be in both train and test. Files that appear identically in two different class folders are dropped because their label is ambiguous.
- **Transparent PNGs** are flattened onto a white background rather than black.
- **Augmentation** (training only): random resized crop (70–100%), horizontal flip, ±15° rotation and colour jitter. Images are normalised with ImageNet mean and std, as the pretrained weights expect.
- **Label smoothing** (0.1) is used in the training objective. The reported training and validation losses are plain cross-entropy, so the curves can be compared directly.
- **Mixed precision** is turned on automatically when a GPU is present.
