# ECE1553 · Pokémon image classification

Can a compact convolutional network trained from scratch recognize Pokémon as well as a model pretrained on ImageNet? We explore this question with two PyTorch classifiers that rank **150 Pokémon classes** for each input image.

[Try the CNN](#try-the-saved-cnn) · [Train ResNet-18](#train-resnet-18) · [Review the results](#results-and-comparability) · [Resolution ablation](#input-resolution-ablation)

![Ten labeled training examples showing a mix of Pokémon illustrations and scenes](cnn_baseline_70_15_15/figures/training_images.png)

## Models

| | CNN baseline (64 × 64) | ResNet-18 |
|---|---|---|
| Approach | Four convolutional blocks trained from scratch | Fine-tune an ImageNet-pretrained residual network |
| RGB input | 64 × 64 | 224 × 224 |
| Entry point | [Jupyter notebook](Pokemon_CNN_Baseline.ipynb) | [Training script](ResNet_70_15_15/train_resnet18.py) |
| Checkpoint | [Included in this repository](cnn_baseline_70_15_15/best_cnn.pt) | Created during training |
| Detailed guide | [CNN experiments and figures](README_cnn.md) | [ResNet-18 options and ablations](README_resnet18.md) |

## Setup

Use a Python environment with Python 3.10 or newer. Run the following commands in a terminal.

```bash
git clone https://github.com/oliviakexin/ECE1553.git
cd ECE1553
python -m pip install -r ResNet_70_15_15/requirements.txt jupyterlab
```

## Try the saved CNN

You only need an image to make a prediction. The training dataset is optional for this step.

1. Run `python -m jupyterlab` and open [Pokemon_CNN_Baseline.ipynb](Pokemon_CNN_Baseline.ipynb).
2. Run the first two **code** cells to load the imports, model definition and preprocessing functions.
3. Run the first code cell in section 6, then use a new cell to obtain the top five predictions.

```python
classify(Path("my_pokemon.png"))
```

### Retrain the CNN

The [notebook](Pokemon_CNN_Baseline.ipynb) uses KaggleHub to retrieve the data. For a local copy, set `ROOT` to the extracted `PokemonData` directory. Change `OUT` to `Path("outputs/cnn")` to preserve the recorded run and execute all cells. Seed 1214 controls initialization, shuffling and augmentation.

## Train ResNet-18

The training script downloads [Pokémon Classification on Kaggle](https://www.kaggle.com/datasets/lantian773030/pokemonclassification) through KaggleHub and loads the image assignments in [splits.json](ResNet_70_15_15/splits.json). For a local copy, append `--data_dir /path/to/PokemonData` to the training command. The files must match the paths in the split.

```bash
python ResNet_70_15_15/train_resnet18.py --split_file ResNet_70_15_15/splits.json
python ResNet_70_15_15/predict.py my_pokemon.png --checkpoint outputs/resnet18/best_model.pt
```

Training writes the best checkpoint, evaluation metrics and plots to `outputs/resnet18/`. The [prediction script](ResNet_70_15_15/predict.py) expects a ResNet checkpoint. Use the notebook for the custom CNN.

## Results and comparability

Both classifiers use the same [70/15/15 split](ResNet_70_15_15/splits.json) and a single view per test image. We verified every [CNN assignment](cnn_baseline_70_15_15/split.csv) against the ResNet-18 manifest. The split was generated with seed 42 and contains 4,762 training, 1,020 validation and 1,021 test images.

| Test metric | CNN baseline (64 × 64) | ResNet-18 |
|---|---:|---:|
| Top-1 accuracy | 71.99% | 94.71% |
| Top-5 accuracy | 90.79% | 98.63% |
| Macro F1 | 0.7072 | 0.9448 |
| Correct predictions | 735 / 1,021 | 967 / 1,021 |

ResNet-18 correctly classified 232 more test images, a gap of 22.72 percentage points. This comparison measures the complete training pipelines. Architecture, pretraining, input resolution and augmentation all differ, so the gap cannot be attributed to any one factor.

[CNN metrics](cnn_baseline_70_15_15/test_metrics.json) · [CNN learning curves](cnn_baseline_70_15_15/figures/learning_curves.png) · [CNN per-class scores](cnn_baseline_70_15_15/per_class.csv) · [ResNet-18 results](ResNet18_Results/)

## Input resolution ablation

Would matching ResNet-18’s input resolution close the gap? We retrained the same CNN from scratch at 224 × 224 with seed 1214, the same split and the same 20-epoch training schedule. **The 64 × 64 CNN remains our baseline.**

| CNN input | Top-1 accuracy | Top-5 accuracy | Macro F1 | Correct predictions |
|---|---:|---:|---:|---:|
| [64 × 64 baseline](Pokemon_CNN_Baseline.ipynb) | 71.99% | 90.79% | 0.7072 | 735 / 1,021 |
| [224 × 224 ablation](Pokemon_CNN_224.ipynb) | 70.13% | 89.23% | 0.6924 | 716 / 1,021 |

The larger input yielded 19 fewer correct predictions, a drop of 1.86 percentage points. The difference was not statistically significant at the 5% level (two-sided exact McNemar test, *p* = 0.166). This single run provides no evidence that increasing resolution alone improves this CNN.

[Study and paired predictions](cnn_224_seed1214/README.md) · [Validation curves](cnn_224_seed1214/figures/resolution_comparison.png) · [224 × 224 checkpoint](cnn_224_seed1214/best_cnn.pt)
