"""
evaluate.py
-----------
Loads a trained checkpoint, runs it on the test split, and produces:
  - outputs/confusion_matrix.png
  - outputs/metrics.json  (accuracy, macro/per-class precision/recall/F1)
  - a printed "under-triage report": how often a MORE severe true class
    was predicted as a LESS severe class — the failure mode this
    project explicitly cares about avoiding.

Usage:
    python src/evaluate.py --checkpoint models/best_model.pt
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

from dataset import get_dataset, CLASS_NAMES
from model import build_model

SEVERITY_RANK = {"first_degree": 0, "second_degree": 1, "third_degree": 2}


def load_model(checkpoint_path: str, device):
    model = build_model()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def get_predictions(model, loader, device):
    all_preds, all_labels, all_confidences = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            confidences, preds = probs.max(dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.tolist())
            all_confidences.extend(confidences.cpu().tolist())

    return all_labels, all_preds, all_confidences


def plot_confusion_matrix(labels, preds, output_path: Path):
    cm = confusion_matrix(labels, preds, labels=list(range(len(CLASS_NAMES))))
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Burn Severity — Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {output_path}")
    return cm


def under_triage_report(labels, preds):
    """
    Counts and rate of cases where the TRUE class is more severe than
    the PREDICTED class — i.e. the dangerous direction of error.
    """
    total_severe_true = 0
    under_triaged = 0
    breakdown = []

    for true_idx, pred_idx in zip(labels, preds):
        true_name = CLASS_NAMES[true_idx]
        pred_name = CLASS_NAMES[pred_idx]
        if SEVERITY_RANK[true_name] > 0:  # true class is not the mildest
            total_severe_true += 1
            if SEVERITY_RANK[pred_name] < SEVERITY_RANK[true_name]:
                under_triaged += 1
                breakdown.append((true_name, pred_name))

    rate = under_triaged / total_severe_true if total_severe_true else 0.0

    print("\n=== Under-triage report ===")
    print(f"Of {total_severe_true} test images with true severity > first-degree, "
          f"{under_triaged} ({rate:.1%}) were predicted as LESS severe than they actually are.")
    if breakdown:
        from collections import Counter
        pair_counts = Counter(breakdown)
        print("Breakdown (true -> predicted):")
        for (true_name, pred_name), count in pair_counts.most_common():
            print(f"  {true_name} -> {pred_name}: {count}")
    print("============================\n")

    return {"under_triage_rate": rate, "under_triaged_count": under_triaged, "total_severe_cases": total_severe_true}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="models/best_model.pt")
    parser.add_argument("--data-root", type=str, default="data/processed")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_dataset = get_dataset("test", args.data_root)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = load_model(args.checkpoint, device)
    labels, preds, confidences = get_predictions(model, test_loader, device)

    print("\n=== Classification report ===")
    report_str = classification_report(labels, preds, target_names=CLASS_NAMES, zero_division=0)
    print(report_str)

    report_dict = classification_report(labels, preds, target_names=CLASS_NAMES,
                                         zero_division=0, output_dict=True)

    plot_confusion_matrix(labels, preds, Path(args.output_dir) / "confusion_matrix.png")
    under_triage_stats = under_triage_report(labels, preds)

    metrics = {
        "classification_report": report_dict,
        "under_triage": under_triage_stats,
        "avg_confidence": sum(confidences) / len(confidences),
    }
    with open(Path(args.output_dir) / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Full metrics saved to {Path(args.output_dir) / 'metrics.json'}")


if __name__ == "__main__":
    main()
