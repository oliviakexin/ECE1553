"""
Top-5 Pokémon prediction with a trained ResNet-18 checkpoint.

Command line:
  python predict.py path/to/image.png
  python predict.py img1.jpg img2.jpg --checkpoint outputs/resnet18/best_model.pt

From a notebook:
  from predict import load_model, predict_top5
  model, class_names, tf = load_model("outputs/resnet18/best_model.pt")
  predict_top5("pikachu.png", model, class_names, tf)
"""

import argparse

import torch
import torch.nn as nn
from torchvision import models

from data_utils import get_transforms, load_rgb


def load_model(checkpoint_path, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    class_names = ckpt["class_names"]
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, class_names, get_transforms(ckpt.get("img_size", 224), train=False)


@torch.no_grad()
def predict_top5(image_path, model, class_names, transform, k=5):
    device = next(model.parameters()).device
    x = transform(load_rgb(image_path)).unsqueeze(0).to(device)
    probs = torch.softmax(model(x), dim=1)[0]
    conf, idx = probs.topk(min(k, len(class_names)))
    return [(class_names[i], float(c)) for c, i in zip(conf.cpu(), idx.cpu())]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--checkpoint", default="outputs/resnet18/best_model.pt")
    args = p.parse_args()

    model, class_names, tf = load_model(args.checkpoint)
    for path in args.images:
        print(f"\n{path}")
        for rank, (name, conf) in enumerate(predict_top5(path, model, class_names, tf), 1):
            print(f"  {rank}. {name:<15} {conf:6.1%}")


if __name__ == "__main__":
    main()
