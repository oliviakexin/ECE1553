# Pokémon classification with a custom CNN

The [PyTorch notebook](Pokemon_CNN_Baseline.ipynb) trains a 150-class classifier from scratch. Four convolutional blocks transform a 64 × 64 RGB image into a 2 × 2 × 192 feature map. The classifier flattens it to 768 features, applies dropout (0.3), and produces 150 logits.

![CNN architecture and repeated convolutional block](cnn_baseline_70_15_15/figures/cnn_architecture.png)

## Baseline at 64 × 64

We trained the CNN from random weights for 20 epochs with seed **1214**, AdamW, a one-cycle schedule and batch size 128. Epoch 18 achieved the highest single-view validation accuracy (73.14%). The saved model makes one prediction per image without test-time mirroring.

| Test metric | Result |
| --- | ---: |
| Top-1 accuracy | 71.99% (735 of 1,021) |
| Top-5 accuracy | 90.79% (927 of 1,021) |
| Macro F1 | 0.7072 |

The [image assignments](cnn_baseline_70_15_15/split.csv) match the team’s ResNet-18 manifest in path, label and order. Its original split seed is 42. There are 4,762 training, 1,020 validation and 1,021 test images across 150 classes. All 6,803 preprocessed inputs had distinct SHA-256 hashes.

## Input resolution ablation

We kept the 64 × 64 model as the baseline and trained a separate [224 × 224 CNN](Pokemon_CNN_224.ipynb). Both runs used seed 1214, the same image assignments, 20 epochs, batch size 128 and identical optimization settings. The larger input produces a 7 × 7 feature grid before adaptive pooling. Both classifiers receive 768 features and have 775,806 trainable parameters.

| Measure | 64 × 64 baseline | 224 × 224 ablation |
|---|---:|---:|
| Selected epoch | 18 | 18 |
| Validation top-1 | 73.14% | 71.67% |
| Test top-1 | 71.99% | 70.13% |
| Test top-5 | 90.79% | 89.23% |
| Macro F1 | 0.7072 | 0.6924 |

![Validation accuracy and loss for both CNN input sizes](cnn_224_seed1214/figures/resolution_comparison.png)

On the same 1,021 test images, the baseline alone got 94 right and the larger input alone got 75 right. The 1.86 percentage point decrease in top-1 accuracy was not statistically significant (exact McNemar test, two-sided *p* = 0.166). One seed limits what we can conclude about run-to-run variation.

To repeat the experiment, open the [224 × 224 notebook](Pokemon_CNN_224.ipynb) from the repository root, set `OUT` to `Path("outputs/cnn_224")` and run all cells. Its default output folder is separate from the baseline. For inference, use the same steps below with the notebook for your chosen resolution.

[Experiment report](cnn_224_seed1214/README.md) · [224 × 224 checkpoint](cnn_224_seed1214/best_cnn.pt) · [Paired predictions](cnn_224_seed1214/paired_predictions.csv) · [Comparison metrics](cnn_224_seed1214/comparison.json)

## Predict with the saved checkpoint

1. From the repository root, run `python -m pip install -r ResNet_70_15_15/requirements.txt jupyterlab` and then `python -m jupyterlab`.
2. Open the notebook and run the first two code cells followed by the first code cell in section 6.
3. Call `classify(Path("my_image.png"))` in a new cell for the top five predictions. The [checkpoint](cnn_baseline_70_15_15/best_cnn.pt) contains the weights and class order. You can predict without downloading the training dataset.

## Reproduce baseline training

The notebook reads [splits.json](ResNet_70_15_15/splits.json) and downloads [Pokémon Classification](https://www.kaggle.com/datasets/lantian773030/pokemonclassification) via KaggleHub. To use an extracted copy, set `ROOT` to the directory containing the 150 class folders. Change `OUT` to `Path("outputs/cnn")` before running all cells to preserve the committed results. Compare the generated split CSV against the recorded one. Scores can vary across hardware and library versions.

## Saved baseline outputs

- [Run settings and versions](cnn_baseline_70_15_15/run.json)
- [Training history](cnn_baseline_70_15_15/history.json) and [learning curves](cnn_baseline_70_15_15/figures/learning_curves.pdf)
- [Test metrics](cnn_baseline_70_15_15/test_metrics.json), [per-class results](cnn_baseline_70_15_15/per_class.csv) and [confusion matrix](cnn_baseline_70_15_15/confusion.csv)
- [Figures](cnn_baseline_70_15_15/figures/) and [editable architecture diagram](cnn_baseline_70_15_15/figures/cnn_architecture.drawio)
