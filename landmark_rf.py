"""Shared image features and hand-skeleton rendering for the landmark RF pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import joblib
import numpy as np

FEATURE_SIZE = 64
CANVAS_SIZE = 400

# MediaPipe's 21-point hand topology.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def image_to_features(image: np.ndarray, feature_size: int = FEATURE_SIZE) -> np.ndarray:
    """Convert a rendered green-on-white skeleton image to a normalized mask vector.

    Cropping the non-white drawing and padding it to a square removes differences
    in canvas margins while preserving the hand's proportions and finger geometry.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot extract features from an empty image")
    if image.ndim == 2:
        gray = image
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    foreground = (gray < 245).astype(np.uint8) * 255
    ys, xs = np.where(foreground > 0)
    if len(xs) == 0:
        raise ValueError("No skeleton drawing found (expected non-white pixels)")

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = foreground[y0:y1, x0:x1]
    height, width = crop.shape
    side = max(height, width)
    pad = max(2, int(round(side * 0.08)))
    side += pad * 2
    square = np.zeros((side, side), dtype=np.uint8)
    top = (side - height) // 2
    left = (side - width) // 2
    square[top:top + height, left:left + width] = crop
    resized = cv2.resize(square, (feature_size, feature_size), interpolation=cv2.INTER_AREA)
    return (resized >= 32).astype(np.uint8).reshape(-1)


def file_to_features(path: str | Path, feature_size: int = FEATURE_SIZE) -> np.ndarray:
    """Read a dataset skeleton image and return the Random Forest feature vector."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image_to_features(image, feature_size=feature_size)


def render_hand_landmarks(landmarks: list, canvas_size: int = CANVAS_SIZE) -> np.ndarray:
    """Render 21 normalized MediaPipe hand landmarks in the dataset's skeleton style."""
    if len(landmarks) != 21:
        raise ValueError(f"Expected 21 hand landmarks, received {len(landmarks)}")
    xy = np.asarray([[point.x, point.y] for point in landmarks], dtype=np.float32)
    low = xy.min(axis=0)
    high = xy.max(axis=0)
    span = high - low
    largest_span = float(max(span[0], span[1]))
    if largest_span <= 1e-6:
        raise ValueError("Hand landmarks occupy no measurable area")

    margin = int(round(canvas_size * 0.10))
    usable = canvas_size - 2 * margin
    scale = usable / largest_span
    points_xy = (xy - low) * scale
    draw_width = max(1, int(round(canvas_size * 0.010)))
    radius = max(2, int(round(canvas_size * 0.010)))
    points: list[tuple[int, int]] = []
    for x, y in points_xy:
        px = int(round(margin + x + (usable - span[0] * scale) / 2))
        py = int(round(margin + y + (usable - span[1] * scale) / 2))
        points.append((px, py))

    canvas = np.full((canvas_size, canvas_size, 3), 255, dtype=np.uint8)
    green = (0, 255, 0)
    for start, end in HAND_CONNECTIONS:
        cv2.line(canvas, points[start], points[end], green, draw_width, cv2.LINE_AA)
    for point in points:
        cv2.circle(canvas, point, radius, green, -1, cv2.LINE_AA)
        cv2.circle(canvas, point, max(1, radius // 3), (0, 0, 0), -1, cv2.LINE_AA)
    return canvas


def load_rf_bundle(path: str | Path) -> dict:
    """Load the saved sklearn bundle and validate its expected metadata."""
    bundle = joblib.load(Path(path).expanduser())
    required = {"model", "class_names", "feature_size"}
    missing = required.difference(bundle)
    if missing:
        raise ValueError(f"Random Forest artifact is missing fields: {sorted(missing)}")
    return bundle
