"""
Shared data utilities for the Pokémon classification project.

Both the custom CNN and the ResNet-18 scripts should import from here so that
they use exactly the same cleaned image list and the same train/val/test split
(saved to splits.json). That keeps the model comparison fair.

Dataset: Kaggle "Pokemon Classification" (lantian773030/pokemonclassification)
Layout:  <root>/<PokemonName>/<image files>   (150 class folders)
"""

import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

KAGGLE_SLUG = "lantian773030/pokemonclassification"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# --------------------------------------------------------------------------- #
# Locating / downloading the dataset
# --------------------------------------------------------------------------- #
def find_class_root(path, min_classes=10):
    """Return the first folder under `path` that contains many class sub-folders."""
    for root, dirs, _ in os.walk(path):
        if len(dirs) >= min_classes:
            return root
    raise FileNotFoundError(f"Could not find a folder of class sub-folders under {path}")


def download_dataset():
    """Download the Kaggle dataset with kagglehub (works on Colab) and return the class root."""
    import kagglehub  # pip install kagglehub

    path = kagglehub.dataset_download(KAGGLE_SLUG)
    return find_class_root(path)


# --------------------------------------------------------------------------- #
# Inspection: unreadable files, duplicates, class imbalance
# --------------------------------------------------------------------------- #
def _md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def scan_dataset(root, verbose=True):
    """
    Walk the dataset, drop unreadable images and exact duplicates.

    Returns (items, class_names, report) where items is a list of
    (relative_path, class_name).
      * exact duplicates inside one class: keep one copy
      * identical file appearing in two different classes: drop all copies
        (the label is ambiguous)
    """
    root = Path(root)
    class_names = sorted(d.name for d in root.iterdir() if d.is_dir())

    by_hash = defaultdict(list)  # md5 -> [(rel_path, class)]
    unreadable, skipped_ext = [], []

    for cls in class_names:
        for p in sorted((root / cls).rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(root))
            if p.suffix.lower() not in IMG_EXTS:
                skipped_ext.append(rel)
                continue
            try:
                with Image.open(p) as im:
                    im.verify()
            except Exception:
                unreadable.append(rel)
                continue
            by_hash[_md5(p)].append((rel, cls))

    items, dup_same_class, dup_cross_class = [], 0, []
    for entries in by_hash.values():
        classes = {c for _, c in entries}
        if len(classes) > 1:
            dup_cross_class.append([r for r, _ in entries])
            continue
        items.append(entries[0])
        dup_same_class += len(entries) - 1

    items.sort()
    counts = Counter(c for _, c in items)
    # a class can lose all its images in cleaning; keep only classes that remain
    class_names = [c for c in class_names if counts[c] > 0]

    report = {
        "num_classes": len(class_names),
        "num_images_kept": len(items),
        "unreadable_files": unreadable,
        "non_image_files": skipped_ext,
        "duplicates_removed_same_class": dup_same_class,
        "duplicates_cross_class_dropped": dup_cross_class,
        "min_images_per_class": min(counts.values()),
        "max_images_per_class": max(counts.values()),
        "mean_images_per_class": round(len(items) / len(class_names), 1),
        "class_counts": dict(sorted(counts.items())),
    }
    if verbose:
        print(f"Classes: {report['num_classes']} | images kept: {report['num_images_kept']}")
        print(f"Unreadable: {len(unreadable)} | non-image files: {len(skipped_ext)}")
        print(f"Duplicates removed (same class): {dup_same_class} | "
              f"cross-class duplicate groups dropped: {len(dup_cross_class)}")
        print(f"Images per class: min {report['min_images_per_class']}, "
              f"max {report['max_images_per_class']}, mean {report['mean_images_per_class']}")
    return items, class_names, report


# --------------------------------------------------------------------------- #
# Train / val / test split (saved so every model uses the same partition)
# --------------------------------------------------------------------------- #
def make_or_load_splits(root, split_file="splits.json", val_frac=0.15, test_frac=0.15,
                        seed=42, report_file=None):
    """Create a stratified split once and save it; later runs load the same file."""
    split_file = Path(split_file)
    if split_file.exists():
        with open(split_file) as f:
            splits = json.load(f)
        print(f"Loaded existing split from {split_file}")
        return splits

    items, class_names, report = scan_dataset(root)
    if report_file:
        with open(report_file, "w") as f:
            json.dump(report, f, indent=2)

    paths = [p for p, _ in items]
    labels = [c for _, c in items]

    train_p, temp_p, train_y, temp_y = train_test_split(
        paths, labels, test_size=val_frac + test_frac, stratify=labels, random_state=seed)
    rel_test = test_frac / (val_frac + test_frac)
    val_p, test_p, val_y, test_y = train_test_split(
        temp_p, temp_y, test_size=rel_test, stratify=temp_y, random_state=seed)

    splits = {
        "class_names": class_names,
        "seed": seed,
        "train": list(zip(train_p, train_y)),
        "val": list(zip(val_p, val_y)),
        "test": list(zip(test_p, test_y)),
    }
    split_file.parent.mkdir(parents=True, exist_ok=True)
    with open(split_file, "w") as f:
        json.dump(splits, f, indent=1)
    print(f"Saved split to {split_file}: "
          f"{len(train_p)} train / {len(val_p)} val / {len(test_p)} test")
    return splits


def subsample_train(train_items, frac, seed=42):
    """Stratified subset of the training split (for the training-set-size experiment)."""
    if frac >= 1.0:
        return train_items
    paths = [p for p, _ in train_items]
    labels = [c for _, c in train_items]
    keep_p, _, keep_y, _ = train_test_split(
        paths, labels, train_size=frac, stratify=labels, random_state=seed)
    return list(zip(keep_p, keep_y))


# --------------------------------------------------------------------------- #
# Dataset + transforms
# --------------------------------------------------------------------------- #
def load_rgb(path):
    """Open any image as RGB; transparent backgrounds become white, not black."""
    im = Image.open(path)
    if im.mode in ("P", "PA", "LA", "RGBA"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return im.convert("RGB")


class PokemonDataset(Dataset):
    def __init__(self, root, items, class_names, transform=None):
        self.root = Path(root)
        self.class_to_idx = {c: i for i, c in enumerate(class_names)}
        self.samples = [(p, self.class_to_idx[c]) for p, c in items]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        rel, label = self.samples[i]
        img = load_rgb(self.root / rel)
        if self.transform:
            img = self.transform(img)
        return img, label


def get_transforms(img_size=224, train=True, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15, fill=255),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
