# CNN input resolution ablation

[64 × 64 baseline](../Pokemon_CNN_Baseline.ipynb) · [224 × 224 experiment](../Pokemon_CNN_224.ipynb) · [Saved weights](best_cnn.pt)

Both CNNs trained from scratch for 20 epochs with the same architecture (775,806 trainable parameters), seed 1214, optimizer, batch size of 128 and [image assignments](split.csv). The split was generated with seed 42 and includes 4,762 training, 1,020 validation and 1,021 test images. Each model uses one view per test image. The checkpoint with the highest validation accuracy was selected independently for each run.

| Metric | 64 × 64 | 224 × 224 | Change (percentage points) |
|---|---:|---:|---:|
| Selected epoch | 18 | 18 | — |
| Validation top-1 | 73.14% | 71.67% | -1.47 |
| Test top-1 | 71.99% | 70.13% | -1.86 |
| Test top-5 | 90.79% | 89.23% | -1.57 |
| Macro F1 | 70.72% | 69.24% | -1.48 |

![Validation accuracy and loss](figures/resolution_comparison.png)

**The 64 × 64 CNN remains the baseline.** It classified 735 images correctly. The 224 × 224 CNN classified 716 correctly. Both got 641 right and 211 wrong. Only the larger input got 75 right, and only the smaller input got 94 right. The two-sided exact McNemar test on these discordant pairs gives p = 0.166. This describes the two trained checkpoints on these images. A single training seed cannot quantify run-to-run variability.

The larger input contains 12.25 times as many pixels. The last convolutional feature grid changes from 2 × 2 to 7 × 7 before adaptive pooling to 2 × 2. The unchanged four-pixel shift augmentation covers a smaller fraction of the larger image. This experiment tests resolution under a fixed training recipe.

The [per-image predictions](paired_predictions.csv), [metrics](comparison.json) and [training configuration](run.json) were checked against the two saved checkpoints. For another run, open [the 224 × 224 notebook](../Pokemon_CNN_224.ipynb) from the project directory and change `OUT` before executing all cells.
