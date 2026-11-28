"""Train and validate a Random Forest on MediaPipe-rendered ASL hand skeletons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from landmark_rf import FEATURE_SIZE, file_to_features


def load_split(manifest: Path, split: str, class_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(manifest)
    selected = frame.loc[frame["split"] == split, ["image_path", "label"]].reset_index(drop=True)
    if selected.empty:
        raise ValueError(f"No {split!r} rows found in {manifest}; run prepare_landmark_dataset.py first.")
    label_to_id = {name: i for i, name in enumerate(class_names)}
    features: list[np.ndarray] = []
    labels: list[int] = []
    for row in selected.itertuples(index=False):
        try:
            features.append(file_to_features(row.image_path))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Feature extraction failed for {row.image_path}: {exc}") from exc
        labels.append(label_to_id[row.label])
    return np.asarray(features, dtype=np.uint8), np.asarray(labels, dtype=np.int32)


def summarize(model: RandomForestClassifier, features: np.ndarray, labels: np.ndarray,
              class_names: list[str]) -> dict:
    predictions = model.predict(features)
    label_ids = list(range(len(class_names)))
    matrix = confusion_matrix(labels, predictions, labels=label_ids)
    return {
        "samples": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "classification_report": classification_report(
            labels, predictions, labels=label_ids, target_names=class_names,
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": class_names,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/landmark_dataset/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/landmark_rf.joblib"))
    parser.add_argument("--metrics", type=Path, default=Path("outputs/landmark_rf_validation.json"))
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=32)
    parser.add_argument("--min-samples-leaf", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.trees < 1 or args.max_depth < 1 or args.min_samples_leaf < 1:
        parser.error("trees, max-depth, and min-samples-leaf must be positive")
    if not args.manifest.is_file():
        parser.error(f"manifest not found: {args.manifest}; run prepare_landmark_dataset.py first")

    frame = pd.read_csv(args.manifest)
    class_names = sorted(frame["label"].dropna().unique().tolist())
    if len(class_names) < 2:
        parser.error("manifest must contain at least two letter classes")
    print(f"Loading training features from {args.manifest}...")
    x_train, y_train = load_split(args.manifest, "train", class_names)
    print(f"Training Random Forest: {len(x_train):,} images, {len(class_names)} classes, "
          f"{FEATURE_SIZE * FEATURE_SIZE:,} binary features each.")
    model = RandomForestClassifier(
        n_estimators=args.trees,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=args.seed,
    )
    model.fit(x_train, y_train)

    print("Evaluating validation split...")
    x_validation, y_validation = load_split(args.manifest, "validation", class_names)
    validation_metrics = summarize(model, x_validation, y_validation, class_names)
    bundle = {
        "model": model,
        "class_names": class_names,
        "feature_size": FEATURE_SIZE,
        "feature_description": "64x64 binary mask of the non-white skeleton, cropped and padded to square",
        "training_config": {
            "trees": args.trees,
            "max_depth": args.max_depth,
            "min_samples_leaf": args.min_samples_leaf,
            "seed": args.seed,
        },
        "validation": validation_metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output, compress=3)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    with args.metrics.open("w", encoding="utf-8") as handle:
        json.dump({"model": str(args.output), "validation": validation_metrics}, handle, indent=2)
        handle.write("\n")

    print(f"Validation accuracy: {validation_metrics['accuracy']:.2%} "
          f"({validation_metrics['samples']:,} images)")
    print(f"Saved model: {args.output}")
    print(f"Saved validation metrics: {args.metrics}")


if __name__ == "__main__":
    main()
