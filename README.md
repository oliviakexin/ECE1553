# ECE1553 · Pokémon image classification

Can a compact convolutional network trained from scratch recognize Pokémon as well as a model pretrained on ImageNet? We explore this question with two PyTorch classifiers that rank **150 Pokémon classes** for each input image.

[Try the CNN](#try-the-saved-cnn) · [Train ResNet-18](#train-resnet-18) · [Review the results](#results-and-comparability)

![Ten labeled training examples showing a mix of Pokémon illustrations and scenes](cnn_baseline_70_15_15/figures/training_images.png)

## Models

| | Custom CNN | ResNet-18 |
|---|---|---|
| Approach | Four convolutional blocks trained from scratch | Fine-tune an ImageNet-pretrained residual network |
| RGB input | 64 × 64 | 224 × 224 |
| Entry point | [Jupyter notebook](Pokemon_CNN_Baseline.ipynb) | [Training script](train_resnet18.py) |
| Checkpoint | [Included in this repository](cnn_baseline_70_15_15/best_cnn.pt) | Created during training |
| Detailed guide | [CNN experiments and figures](README_cnn.md) | [ResNet-18 options and ablations](README_resnet18.md) |

## Setup

Use a Python environment with Python 3.10 or newer. Run the following commands in a terminal.

```bash
git clone https://github.com/oliviakexin/ECE1553.git
cd ECE1553
python -m pip install -r requirements.txt jupyterlab
```

## Try the saved CNN

You only need an image to make a prediction. The training dataset is optional for this step.

1. Run `python -m jupyterlab` and open [Pokemon_CNN_Baseline.ipynb](Pokemon_CNN_Baseline.ipynb).
2. Run the first two **code** cells to load the imports, model definition and preprocessing functions.
3. In section 6, replace the example starting at `example = ROOT` and everything below it in that cell with the following line. Keep the function definitions above it.

```python
classify(Path("my_pokemon.png"))
```

Run the edited cell to see the five highest-scoring classes. The classifier always selects from its 150 known labels, even for an unfamiliar image.

### Retrain the CNN

Place the extracted `pokemon2/` directory in the repository or alongside it. Each class needs its own subdirectory, such as `pokemon2/Abra/`. Set `ROOT` if your dataset is elsewhere. Change `OUT` to `Path("outputs/cnn")` before running all cells to preserve the [recorded experiment](cnn_baseline_70_15_15/).

## Train ResNet-18

The training script downloads [Pokémon Classification on Kaggle](https://www.kaggle.com/datasets/lantian773030/pokemonclassification) through KaggleHub and loads the image assignments in [splits.json](splits.json). For a local copy, append `--data_dir /path/to/PokemonData` to the training command. The files must match the paths in the split.

```bash
python train_resnet18.py
python predict.py my_pokemon.png --checkpoint outputs/resnet18/best_model.pt
```

Training writes the best checkpoint, evaluation metrics and plots to `outputs/resnet18/`. The [prediction script](predict.py) expects a ResNet checkpoint. Use the notebook for the custom CNN.

## Results and comparability

The saved CNN correctly classified **973 of 1,342 test images**. Averaging the logits from an image and its horizontal mirror improved validation accuracy from 70.72% to 71.68%, so we used both views for the primary test evaluation.

| Test Metric | Custom CNN Score | ResNet-18 Score |
|---|---:|---:|
| Top-1 Accuracy, Single View | 70.42% | 94.71% |
| Top-1 Accuracy, Two Views | 72.50% | - |
| Top-5 Accuracy | 89.20% (Two Views) | 98.63% (Single View)|
| Macro F1 | 0.7032 (Two Views) | 0.9448 (Single View)|

[Full metrics](cnn_baseline_70_15_15/test_metrics.json) · [Learning curves](cnn_baseline_70_15_15/figures/learning_curves.png) · [Per-class scores](cnn_baseline_70_15_15/per_class.csv) · [Common errors](cnn_baseline_70_15_15/figures/classification_errors.png)

**The two experiments use different images.** Both use stratified 70/15/15 splits, but the CNN notebook creates its own split after deduplicating preprocessed inputs. The ResNet pipeline uses a separate manifest based on file-level deduplication.

| Image assignments | Seed | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|---:|
| [Custom CNN](cnn_baseline_70_15_15/split.csv) | 1553 | 6,264 | 1,342 | 1,342 | 8,948 |
| [ResNet-18](splits.json) | 42 | 4,762 | 1,020 | 1,021 | 6,803 |

ResNet-18 test metrics are pending. To measure the effect of model choice, train both models on the same image assignments and evaluate them with the same inference rule.
