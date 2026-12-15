# Pokémon classification with a custom CNN

The [PyTorch notebook](Pokemon_CNN_Baseline.ipynb) trains a 150-class classifier from scratch. Four convolutional blocks transform a 64 × 64 RGB image into a 2 × 2 × 192 feature map. The classifier flattens it to 768 features, applies dropout (0.3), and produces 150 logits.

![CNN architecture and repeated convolutional block](cnn_baseline_70_15_15/figures/cnn_architecture.png)

## Recorded experiment

We trained the CNN from random weights for 20 epochs with seed **1214**, AdamW, a one-cycle schedule and batch size 128. Epoch 18 achieved the highest single-view validation accuracy (73.14%). The saved model makes one prediction per image without test-time mirroring.

| Test metric | Result |
| --- | ---: |
| Top-1 accuracy | 71.99% (735 of 1,021) |
| Top-5 accuracy | 90.79% (927 of 1,021) |
| Macro F1 | 0.7072 |

The [image assignments](cnn_baseline_70_15_15/split.csv) match the team’s ResNet-18 manifest in path, label and order. Its original split seed is 42. There are 4,762 training, 1,020 validation and 1,021 test images across 150 classes. All 6,803 preprocessed inputs had distinct SHA-256 hashes.

## Predict with the saved checkpoint

1. From the repository root, run `python -m pip install -r ResNet_70_15_15/requirements.txt jupyterlab` and then `python -m jupyterlab`.
2. Open the notebook and run the first two code cells followed by the first code cell in section 6.
3. Call `classify(Path("my_image.png"))` in a new cell for the top five predictions. The [checkpoint](cnn_baseline_70_15_15/best_cnn.pt) contains the weights and class order. You can predict without downloading the training dataset.

## Reproduce training

The notebook reads [splits.json](ResNet_70_15_15/splits.json) and downloads [Pokémon Classification](https://www.kaggle.com/datasets/lantian773030/pokemonclassification) via KaggleHub. To use an extracted copy, set `ROOT` to the directory containing the 150 class folders. Change `OUT` to `Path("outputs/cnn")` before running all cells to preserve the committed results. Compare the generated split CSV against the recorded one. Scores can vary across hardware and library versions.

## Saved outputs

- [Run settings and versions](cnn_baseline_70_15_15/run.json)
- [Training history](cnn_baseline_70_15_15/history.json) and [learning curves](cnn_baseline_70_15_15/figures/learning_curves.pdf)
- [Test metrics](cnn_baseline_70_15_15/test_metrics.json), [per-class results](cnn_baseline_70_15_15/per_class.csv) and [confusion matrix](cnn_baseline_70_15_15/confusion.csv)
- [Figures](cnn_baseline_70_15_15/figures/) and [editable architecture diagram](cnn_baseline_70_15_15/figures/cnn_architecture.drawio)
