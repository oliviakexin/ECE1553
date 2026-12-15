"""
Fine-tune an ImageNet-pretrained ResNet-18 on the Kaggle Pokémon dataset (150 classes).

Outputs (in --out_dir):
  best_model.pt            best checkpoint by validation accuracy (+ class names)
  history.csv              per-epoch train/val loss, top-1 and top-5 accuracy
  loss_curves.png          training vs validation loss
  accuracy_curves.png      training vs validation top-1 / top-5 accuracy
  test_metrics.json        test loss, top-1, top-5, macro-F1
  classification_report.txt per-class precision / recall / F1
  confusion_matrix.png     150x150 row-normalised confusion matrix
  most_confused_pairs.csv  the most common (true -> predicted) mistakes
  config.json              the settings used for this run

Example (Colab):
  python train_resnet18.py                      # downloads data with kagglehub
  python train_resnet18.py --data_dir /content/PokemonData --epochs 20
  python train_resnet18.py --train_frac 0.25 --out_dir outputs/resnet18_25pct
"""

import argparse
import copy
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import models

from data_utils import (PokemonDataset, download_dataset, find_class_root, get_transforms,
                        make_or_load_splits, subsample_train)


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="ResNet-18 transfer learning for Pokémon")
    p.add_argument("--data_dir", default=None,
                   help="folder holding the 150 class folders; omit to download via kagglehub")
    p.add_argument("--split_file", default="splits.json",
                   help="shared split file (the custom CNN should use the same one)")
    p.add_argument("--out_dir", default="outputs/resnet18")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--head_lr", type=float, default=1e-3, help="LR for the new fc layer")
    p.add_argument("--backbone_lr", type=float, default=1e-4, help="LR for pretrained layers")
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--freeze_epochs", type=int, default=2,
                   help="train only the new head for this many epochs first")
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=6, help="early stopping on val top-1")
    p.add_argument("--train_frac", type=float, default=1.0,
                   help="fraction of the training split to use (training-size experiment)")
    p.add_argument("--no_pretrained", action="store_true",
                   help="random init instead of ImageNet weights (ablation)")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(num_classes, pretrained=True):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)  # replace 1000-way ImageNet head
    return model


def set_backbone_trainable(model, trainable):
    for name, param in model.named_parameters():
        if not name.startswith("fc."):
            param.requires_grad = trainable


def topk_correct(logits, targets, k=5):
    topk = logits.topk(min(k, logits.size(1)), dim=1).indices
    return (topk == targets.unsqueeze(1)).any(dim=1).sum().item()


# --------------------------------------------------------------------------- #
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, freeze_bn):
    model.train()
    if freeze_bn:  # while the backbone is frozen, keep its BatchNorm statistics fixed too
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
    total, loss_sum, top1, top5 = 0, 0.0, 0, 0
    use_amp = device.type == "cuda"
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        n = y.size(0)
        total += n
        # log plain cross-entropy (no label smoothing) so it is comparable to val loss
        loss_sum += nn.functional.cross_entropy(logits.detach().float(), y).item() * n
        top1 += (logits.argmax(1) == y).sum().item()
        top5 += topk_correct(logits, y, 5)
    return loss_sum / total, top1 / total, top5 / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, return_preds=False):
    model.eval()
    total, loss_sum, top1, top5 = 0, 0.0, 0, 0
    all_preds, all_targets = [], []
    use_amp = device.type == "cuda"
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        n = y.size(0)
        total += n
        loss_sum += loss.item() * n
        preds = logits.argmax(1)
        top1 += (preds == y).sum().item()
        top5 += topk_correct(logits, y, 5)
        if return_preds:
            all_preds.append(preds.cpu())
            all_targets.append(y.cpu())
    out = (loss_sum / total, top1 / total, top5 / total)
    if return_preds:
        out += (torch.cat(all_preds).numpy(), torch.cat(all_targets).numpy())
    return out


# --------------------------------------------------------------------------- #
def plot_curves(hist, out_dir):
    ep = hist["epoch"]
    plt.figure(figsize=(7, 4.5))
    plt.plot(ep, hist["train_loss"], label="train")
    plt.plot(ep, hist["val_loss"], label="validation")
    plt.xlabel("Epoch"); plt.ylabel("Cross-entropy loss")
    plt.title("ResNet-18: training vs validation loss")
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(out_dir / "loss_curves.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(ep, hist["train_top1"], label="train top-1")
    plt.plot(ep, hist["val_top1"], label="val top-1")
    plt.plot(ep, hist["val_top5"], "--", label="val top-5")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.ylim(0, 1.01)
    plt.title("ResNet-18: accuracy")
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(out_dir / "accuracy_curves.png", dpi=150); plt.close()


def save_confusion(preds, targets, class_names, out_dir, top_n=25):
    n = len(class_names)
    cm = confusion_matrix(targets, preds, labels=list(range(n)))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)

    size = max(8, n * 0.15)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    fs = 4 if n > 60 else 8
    ax.set_xticklabels(class_names, rotation=90, fontsize=fs)
    ax.set_yticklabels(class_names, fontsize=fs)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("ResNet-18 confusion matrix (test set, row-normalised)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=200); plt.close(fig)

    # list the most frequent off-diagonal mistakes
    off = cm.copy()
    np.fill_diagonal(off, 0)
    rows = []
    for idx in np.argsort(off, axis=None)[::-1][:top_n]:
        t, p = np.unravel_index(idx, off.shape)
        if off[t, p] == 0:
            break
        rows.append({"true": class_names[t], "predicted": class_names[p],
                     "count": int(off[t, p]),
                     "share_of_true_class": round(float(cm_norm[t, p]), 3)})
    pd.DataFrame(rows).to_csv(out_dir / "most_confused_pairs.csv", index=False)
    return rows


# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- data -------------------------------------------------------------
    # accepts the class folder itself or any parent of it (e.g. the unzipped Kaggle folder)
    data_dir = find_class_root(args.data_dir) if args.data_dir else download_dataset()
    print(f"Data folder: {data_dir}")
    splits = make_or_load_splits(data_dir, args.split_file, seed=args.seed,
                                 report_file=out_dir / "dataset_report.json")
    class_names = splits["class_names"]
    train_items = subsample_train(splits["train"], args.train_frac, seed=args.seed)
    print(f"Train images used: {len(train_items)} ({args.train_frac:.0%} of train split)")

    train_ds = PokemonDataset(data_dir, train_items, class_names, get_transforms(args.img_size, True))
    val_ds = PokemonDataset(data_dir, splits["val"], class_names, get_transforms(args.img_size, False))
    test_ds = PokemonDataset(data_dir, splits["test"], class_names, get_transforms(args.img_size, False))

    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, pin_memory=pin, drop_last=len(train_ds) > args.batch_size)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False,
                        num_workers=args.num_workers, pin_memory=pin)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False,
                         num_workers=args.num_workers, pin_memory=pin)

    # ---- model / optimiser --------------------------------------------------
    model = build_model(len(class_names), pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()  # plain CE for reported val/test loss
    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.backbone_lr},
        {"params": model.fc.parameters(), "lr": args.head_lr},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    with open(out_dir / "config.json", "w") as f:
        json.dump({**vars(args), "data_dir": str(data_dir), "num_classes": len(class_names),
                   "n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds)}, f, indent=2)

    # ---- training loop ------------------------------------------------------
    hist = {k: [] for k in ["epoch", "train_loss", "train_top1", "train_top5",
                            "val_loss", "val_top1", "val_top5", "lr_backbone", "seconds"]}
    best_acc, best_state, best_epoch, bad_epochs = -1.0, None, 0, 0

    for epoch in range(1, args.epochs + 1):
        frozen = (not args.no_pretrained) and epoch <= args.freeze_epochs
        set_backbone_trainable(model, not frozen)
        t0 = time.time()
        tr_loss, tr_top1, tr_top5 = train_one_epoch(model, train_dl, criterion, optimizer,
                                                    scaler, device, freeze_bn=frozen)
        va_loss, va_top1, va_top5 = evaluate(model, val_dl, eval_criterion, device)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()
        secs = time.time() - t0

        for k, v in zip(hist.keys(), [epoch, tr_loss, tr_top1, tr_top5, va_loss,
                                      va_top1, va_top5, lr_now, secs]):
            hist[k].append(v)
        print(f"Epoch {epoch:02d}/{args.epochs} {'[head only] ' if frozen else ''}"
              f"train loss {tr_loss:.3f} top1 {tr_top1:.3f} | "
              f"val loss {va_loss:.3f} top1 {va_top1:.3f} top5 {va_top5:.3f} | {secs:.0f}s")

        if va_top1 > best_acc:
            best_acc, best_epoch, bad_epochs = va_top1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"model_state": best_state, "class_names": class_names,
                        "img_size": args.img_size, "arch": "resnet18",
                        "epoch": epoch, "val_top1": va_top1}, out_dir / "best_model.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping: no val improvement for {args.patience} epochs")
                break

    pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)
    plot_curves(hist, out_dir)

    # ---- test evaluation with the best checkpoint --------------------------
    model.load_state_dict(best_state)
    te_loss, te_top1, te_top5, preds, targets = evaluate(model, test_dl, eval_criterion,
                                                         device, return_preds=True)
    macro_f1 = f1_score(targets, preds, average="macro")
    metrics = {"best_epoch": best_epoch, "best_val_top1": best_acc,
               "test_loss": te_loss, "test_top1": te_top1, "test_top5": te_top5,
               "test_macro_f1": macro_f1, "n_test": len(test_ds)}
    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    report = classification_report(targets, preds, labels=list(range(len(class_names))),
                                   target_names=class_names, digits=3, zero_division=0)
    (out_dir / "classification_report.txt").write_text(report)
    confused = save_confusion(preds, targets, class_names, out_dir)

    print("\n=== Test results (best checkpoint, epoch %d) ===" % best_epoch)
    print(f"Top-1 accuracy: {te_top1:.4f}")
    print(f"Top-5 accuracy: {te_top5:.4f}")
    print(f"Macro F1:       {macro_f1:.4f}")
    print("Most confused pairs:")
    for r in confused[:10]:
        print(f"  {r['true']:>15} -> {r['predicted']:<15} x{r['count']}")
    print(f"\nAll outputs saved to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
