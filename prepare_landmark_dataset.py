"""Download and split the A-Z MediaPipe-rendered skeleton image dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def find_label(path: Path) -> str | None:
    """Use the closest A-Z folder name as an image's label."""
    for part in reversed(path.parts[:-1]):
        name = part.strip().upper()
        if name in LETTERS:
            return name
    filename_label = re.match(r"^([A-Za-z])(?:[_\-\s.]|$)", path.stem)
    if filename_label:
        return filename_label.group(1).upper()
    return None


def discover_images(root: Path) -> list[dict[str, str]]:
    """Find labeled images and remove exact decoded-image duplicates."""
    records: list[dict[str, str]] = []
    seen_hashes: set[tuple[str, str]] = set()
    ignored = 0
    duplicates = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = find_label(path)
        if label is None:
            ignored += 1
            continue
        try:
            with Image.open(path) as source:
                source.load()
                pixels = source.convert("RGB")
                digest = hashlib.sha256(
                    pixels.width.to_bytes(4, "big") + pixels.height.to_bytes(4, "big") + pixels.tobytes()
                ).hexdigest()
        except (UnidentifiedImageError, OSError, ValueError):
            ignored += 1
            continue
        identity = (label, digest)
        if identity in seen_hashes:
            duplicates += 1
            continue
        seen_hashes.add(identity)
        records.append({"image_path": str(path.resolve()), "label": label, "sha256_pixels": digest})
    if not records:
        raise RuntimeError(f"No labeled images found under {root}. Expected A-Z class folders.")
    print(f"Found {len(records):,} unique labeled images; ignored {ignored:,} unlabeled/unreadable "
          f"files and removed {duplicates:,} exact duplicates.")
    return records


def make_splits(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Create reproducible stratified 70/15/15 image-level splits."""
    counts = frame["label"].value_counts()
    too_small = counts[counts < 3]
    if not too_small.empty:
        raise ValueError(f"Need at least 3 unique images per class to split; insufficient: {too_small.to_dict()}")
    train, remaining = train_test_split(frame, test_size=0.30, random_state=seed,
                                        stratify=frame["label"])
    validation, test = train_test_split(remaining, test_size=0.50, random_state=seed,
                                       stratify=remaining["label"])
    train = train.copy()
    validation = validation.copy()
    test = test.copy()
    train["split"] = "train"
    validation["split"] = "validation"
    test["split"] = "test"
    return pd.concat((train, validation, test), ignore_index=True).sort_values(
        ["split", "label", "image_path"]
    ).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=None,
                        help="Use an existing extracted dataset directory instead of downloading via KaggleHub.")
    parser.add_argument("--dataset-id", default="granthgaurav/asl-mediapipe-converted-dataset")
    parser.add_argument("--output-dir", type=Path, default=Path("data/landmark_dataset"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.source is None:
        try:
            import kagglehub
        except ImportError as exc:
            parser.error("kagglehub is required for download; install project requirements or pass --source")
        print(f"Downloading {args.dataset_id} with KaggleHub...")
        root = Path(kagglehub.dataset_download(args.dataset_id)).expanduser().resolve()
    else:
        root = args.source.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"dataset directory does not exist: {root}")

    records = discover_images(root)
    frame = make_splits(pd.DataFrame(records), args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.csv"
    frame.to_csv(manifest_path, index=False)
    counts = frame.groupby(["split", "label"]).size().unstack(fill_value=0)
    report = {
        "dataset_id": args.dataset_id,
        "source_root": str(root),
        "class_names": sorted(frame["label"].unique().tolist()),
        "image_count": int(len(frame)),
        "split_ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "split_counts": {str(key): int(value) for key, value in frame["split"].value_counts().items()},
        "split_class_counts": {
            str(split): {str(label): int(value) for label, value in row.items() if value}
            for split, row in counts.iterrows()
        },
        "split_limitation": "Stratified image-level split; the dataset provides no signer/session groups here, so this is not a signer-independent evaluation.",
        "manifest": str(manifest_path.resolve()),
    }
    with (args.output_dir / "dataset_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(f"Wrote manifest: {manifest_path}")
    print(json.dumps(report["split_counts"], indent=2))
    missing = sorted(set(LETTERS) - set(report["class_names"]))
    if missing:
        print(f"Dataset does not contain every alphabet folder; missing: {', '.join(missing)}")


if __name__ == "__main__":
    main()
