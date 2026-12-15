# Pokémon classification with a custom CNN

The [PyTorch notebook](Pokemon_CNN_Baseline.ipynb) trains a 150-class classifier from scratch. Four convolutional blocks transform a 64 × 64 RGB image into a 2 × 2 × 192 feature map. The classifier flattens it to 768 features, applies dropout (0.3), and produces 150 logits.

![CNN architecture and repeated convolutional block](cnn_baseline_70_15_15/figures/cnn_architecture.png)

## Recorded experiment

The model trained for 20 epochs with AdamW, a one-cycle learning rate schedule, and batch size 128. Epoch 20 achieved 70.72% single-view validation accuracy. Averaging the original and horizontally flipped logits improved validation accuracy to 71.68%, so this rule was used for the primary test results.

| Test metric | Result |
| --- | ---: |
| Single-view top-1 | 70.42% |
| Two-view top-1 | 72.50% (973 of 1,342) |
| Two-view top-5 | 89.20% |
| Two-view macro F1 | 0.7032 |

**Comparison with ResNet-18.** The CNN uses a [separate split](cnn_baseline_70_15_15/split.csv) of 8,948 images with seed 1553. It contains 6,264 training, 1,342 validation and 1,342 test images. The [ResNet split](splits.json) uses 6,803 images with seed 42. Both splits use 70/15/15 proportions. Their test scores cannot isolate the effect of architecture because the images differ. Use identical partitions and inference rules for a controlled comparison.

## Predict with the saved checkpoint

1. From the repository root, run `python -m pip install -r requirements.txt jupyterlab` and then `python -m jupyterlab`.
2. Open the notebook and run the first two code cells to import packages and define the model.
3. In section 6, run the final cell through the end of the `classify` function, skipping the example that uses the training dataset. Call `classify(Path("my_image.png"))` for the top five predictions.

The [checkpoint](cnn_baseline_70_15_15/best_cnn.pt) stores the class order, weights, input size, and mirroring setting. Prediction on a new image requires no training data.

## Reproduce training

Place the extracted `pokemon2/` directory inside the repository or beside it, with one directory per class. Alternatively, set `ROOT` in the notebook. The dataset is excluded from Git. To preserve the committed outputs, set `OUT` to a new directory before running all cells.

The notebook regenerates the split after removing duplicate inputs and conflicting labels. Compare the generated file paths, input hashes and assignments against the committed CSV before comparing scores. Results may vary across devices and library versions.

## Saved outputs

- [Training history](cnn_baseline_70_15_15/history.json) and [learning curves](cnn_baseline_70_15_15/figures/learning_curves.pdf)
- [Test metrics](cnn_baseline_70_15_15/test_metrics.json), [per-class results](cnn_baseline_70_15_15/per_class.csv) and [confusion matrix](cnn_baseline_70_15_15/confusion.csv)
- [Figures](cnn_baseline_70_15_15/figures/) and [editable architecture diagram](cnn_baseline_70_15_15/figures/cnn_architecture.drawio)
