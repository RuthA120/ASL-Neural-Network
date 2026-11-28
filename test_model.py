"""Evaluate the saved best ASL model on the held-out test split."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader

from dataset import ASLAlphabetDataset
from model import load_best_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/best_model.pt"))
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/manifest.csv"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--report", type=Path, default=None,
                        help="Optional path to write the metrics and confusion matrix as JSON.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch-size must be positive and workers cannot be negative")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint on {device}: {args.checkpoint}", flush=True)
    model, checkpoint = load_best_model(args.checkpoint, map_location=device)
    model.to(device)
    class_names = checkpoint["class_names"]
    print(f"Loading test split from {args.manifest}", flush=True)
    dataset = ASLAlphabetDataset(args.manifest, split="test")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    print(f"Evaluating {len(dataset):,} images in {len(loader):,} batches; "
          "progress updates every 10 batches.", flush=True)

    labels: list[int] = []
    predictions: list[int] = []
    total_loss = 0.0
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    model.eval()
    started = time.monotonic()
    with torch.inference_mode():
        for batch_index, (images, targets) in enumerate(loader, start=1):
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            total_loss += criterion(logits, targets).item()
            labels.extend(targets.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            if batch_index % 10 == 0 or batch_index == len(loader):
                completed = min(batch_index * args.batch_size, len(dataset))
                print(f"Processed {completed:,}/{len(dataset):,} images "
                      f"({completed / len(dataset):.0%}) in {time.monotonic() - started:.1f}s",
                      flush=True)

    label_ids = list(range(len(class_names)))
    matrix = confusion_matrix(labels, predictions, labels=label_ids)
    report = classification_report(labels, predictions, labels=label_ids,
                                   target_names=class_names, output_dict=True,
                                   zero_division=0)
    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "test_samples": len(dataset),
        "test_loss": total_loss / len(dataset),
        "accuracy": accuracy_score(labels, predictions),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": class_names,
    }
    print(f"Device: {device}; checkpoint epoch: {result['checkpoint_epoch']}")
    print(f"Test samples: {len(dataset)}; loss: {result['test_loss']:.4f}; "
          f"accuracy: {result['accuracy']:.4%}")
    print("\nPer-class metrics:")
    print(f"{'Class':<8}{'Precision':>12}{'Recall':>12}{'F1':>12}{'Support':>12}")
    for name in class_names:
        scores = report[name]
        print(f"{name:<8}{scores['precision']:>12.4f}{scores['recall']:>12.4f}"
              f"{scores['f1-score']:>12.4f}{int(scores['support']):>12}")
    print("\nConfusion matrix (rows=true, columns=predicted; class order above):")
    print(matrix)

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")
        print(f"\nMetrics saved to {args.report}")


if __name__ == "__main__":
    main()
