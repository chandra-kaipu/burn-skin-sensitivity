"""
train.py
--------
Trains the EfficientNet-B0 burn-severity classifier.

Usage:
    python src/train.py --epochs 20 --batch-size 32

Two-phase schedule:
    Phase 1 (first `--phase1-epochs`): backbone frozen, head only, lr=1e-3
    Phase 2 (remaining epochs): last blocks unfrozen, fine-tune, lr=1e-4

Class imbalance handling:
    Loss is weighted inversely to class frequency, so the rare
    (and clinically critical) third-degree class isn't drowned out.

Checkpointing:
    Saves the model with the best VALIDATION MACRO RECALL (not accuracy)
    to models/best_model.pt — macro recall is a better selection metric
    here since we specifically care about not missing minority/severe
    classes, and accuracy alone can hide that failure mode.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import recall_score
from tqdm import tqdm

from dataset import get_dataset, CLASS_NAMES
from model import build_model, freeze_backbone, unfreeze_last_blocks


def compute_class_weights(dataset) -> torch.Tensor:
    """Inverse-frequency class weights for CrossEntropyLoss."""
    counts = [0] * len(CLASS_NAMES)
    for _, label in dataset.samples:
        counts[label] += 1
    total = sum(counts)
    weights = [total / (len(counts) * c) if c > 0 else 0.0 for c in counts]
    print(f"Class counts: {dict(zip(CLASS_NAMES, counts))}")
    print(f"Class weights (loss): {dict(zip(CLASS_NAMES, [round(w, 3) for w in weights]))}")
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, desc="train" if train else "val", leave=False):
            images, labels = images.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    macro_recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    per_class_recall = recall_score(all_labels, all_preds, average=None, zero_division=0)
    return avg_loss, macro_recall, per_class_recall


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--phase1-epochs", type=int, default=5,
                         help="Epochs training only the head before unfreezing.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-phase1", type=float, default=1e-3)
    parser.add_argument("--lr-phase2", type=float, default=1e-4)
    parser.add_argument("--data-root", type=str, default="data/processed")
    parser.add_argument("--output-dir", type=str, default="models")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataset = get_dataset("train", args.data_root)
    val_dataset = get_dataset("val", args.data_root)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    class_weights = compute_class_weights(train_dataset).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = build_model().to(device)
    freeze_backbone(model)

    best_macro_recall = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        if epoch == args.phase1_epochs + 1:
            print(">>> Unfreezing last blocks for fine-tuning (Phase 2)")
            unfreeze_last_blocks(model)

        lr = args.lr_phase1 if epoch <= args.phase1_epochs else args.lr_phase2
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()), lr=lr
        )

        train_loss, train_recall, _ = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_recall, val_per_class = run_epoch(model, val_loader, criterion, optimizer, device, train=False)

        print(f"Epoch {epoch:2d}/{args.epochs} | "
              f"train_loss={train_loss:.4f} train_macro_recall={train_recall:.3f} | "
              f"val_loss={val_loss:.4f} val_macro_recall={val_recall:.3f} | "
              f"val_recall_per_class={dict(zip(CLASS_NAMES, [round(r, 3) for r in val_per_class]))}")

        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_macro_recall": train_recall,
            "val_loss": val_loss, "val_macro_recall": val_recall,
            "val_recall_per_class": dict(zip(CLASS_NAMES, val_per_class.tolist())),
        })

        if val_recall > best_macro_recall:
            best_macro_recall = val_recall
            checkpoint_path = Path(args.output_dir) / "best_model.pt"
            torch.save({"model_state_dict": model.state_dict(), "val_macro_recall": val_recall}, checkpoint_path)
            print(f"  -> New best model saved (val_macro_recall={val_recall:.3f}) to {checkpoint_path}")

    with open(Path(args.output_dir) / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best val_macro_recall={best_macro_recall:.3f}")
    print(f"Best checkpoint: {Path(args.output_dir) / 'best_model.pt'}")


if __name__ == "__main__":
    main()
