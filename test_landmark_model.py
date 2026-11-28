"""Evaluate the saved Random Forest on the held-out landmark-image test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from landmark_rf import load_rf_bundle, file_to_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("outputs/landmark_rf.joblib"))
    parser.add_argument("--manifest", type=Path, default=Path("data/landmark_dataset/manifest.csv"))
    parser.add_argument("--report", type=Path, default=Path("outputs/landmark_rf_test.json"))
    args = parser.parse_args()
    if not args.manifest.is_file():
        parser.error(f"manifest not found: {args.manifest}")

    bundle = load_rf_bundle(args.model)
    class_names = bundle["class_names"]
    frame = pd.read_csv(args.manifest)
    selected = frame.loc[frame["split"] == "test", ["image_path", "label"]].reset_index(drop=True)
    if selected.empty:
        parser.error(f"No test rows found in {args.manifest}; run prepare_landmark_dataset.py first")
    label_to_id = {name: i for i, name in enumerate(class_names)}
    features: list[np.ndarray] = []
    labels: list[int] = []
    print(f"Extracting features for {len(selected):,} test images...")
    for index, row in enumerate(selected.itertuples(index=False), start=1):
        try:
            features.append(file_to_features(row.image_path, bundle["feature_size"]))
        except (OSError, ValueError) as exc:
            parser.error(f"Could not process {row.image_path}: {exc}")
        labels.append(label_to_id[row.label])
        if index % 250 == 0 or index == len(selected):
            print(f"Processed {index:,}/{len(selected):,}")
    x_test = np.asarray(features, dtype=np.uint8)
    y_test = np.asarray(labels, dtype=np.int32)
    predictions = bundle["model"].predict(x_test)
    probabilities = bundle["model"].predict_proba(x_test)
    class_ids = bundle["model"].classes_
    top_order = np.argsort(probabilities, axis=1)[:, ::-1]
    top_five_ids = class_ids[top_order[:, :min(5, len(class_ids))]]
    top5_accuracy = float(np.any(top_five_ids == y_test[:, None], axis=1).mean())
    label_ids = list(range(len(class_names)))
    matrix = confusion_matrix(y_test, predictions, labels=label_ids)
    report = classification_report(y_test, predictions, labels=label_ids,
                                   target_names=class_names, output_dict=True,
                                   zero_division=0)
    result = {
        "model": str(args.model),
        "test_samples": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "top5_accuracy": top5_accuracy,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": class_names,
    }
    print(f"Test accuracy: {result['accuracy']:.2%}; top-5 accuracy: {top5_accuracy:.2%} "
          f"({len(y_test):,} images)")
    print("\nPer-class precision / recall / F1:")
    print(f"{'Letter':<8}{'Precision':>12}{'Recall':>12}{'F1':>12}{'Support':>12}")
    for name in class_names:
        scores = report[name]
        print(f"{name:<8}{scores['precision']:>12.4f}{scores['recall']:>12.4f}"
              f"{scores['f1-score']:>12.4f}{int(scores['support']):>12}")
    print("\nConfusion matrix (rows=true, columns=predicted):")
    print(matrix)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(f"\nSaved test report: {args.report}")


if __name__ == "__main__":
    main()
