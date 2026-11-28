"""Practice ASL alphabet signs from a webcam using MediaPipe and the saved Random Forest."""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from landmark_rf import HAND_CONNECTIONS, image_to_features, load_rf_bundle, render_hand_landmarks

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def ensure_hand_model(path: Path) -> Path:
    """Download the official MediaPipe Hand Landmarker asset if it is absent."""
    path = path.expanduser()
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".download")
    print(f"Downloading MediaPipe hand model to {path}...")
    try:
        urllib.request.urlretrieve(HAND_MODEL_URL, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def draw_hand(frame: np.ndarray, landmarks: list) -> None:
    """Draw the detected hand skeleton on the camera preview."""
    height, width = frame.shape[:2]
    points = [(int(round(p.x * width)), int(round(p.y * height))) for p in landmarks]
    green = (0, 255, 0)
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], green, 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(frame, point, 4, green, -1, cv2.LINE_AA)
        cv2.circle(frame, point, 1, (0, 0, 0), -1, cv2.LINE_AA)


def choose_hand(result, requested: str) -> tuple[list | None, str | None]:
    """Return the first detected hand matching a requested handedness, if any."""
    if not result.hand_landmarks:
        return None, None
    for index, landmarks in enumerate(result.hand_landmarks):
        categories = result.handedness[index] if index < len(result.handedness) else []
        handedness = categories[0].category_name.lower() if categories else "unknown"
        if requested == "any" or handedness == requested:
            return landmarks, handedness
    return None, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("outputs/landmark_rf.joblib"))
    parser.add_argument("--hand-model", type=Path, default=Path("outputs/hand_landmarker.task"),
                        help="MediaPipe task asset; downloaded automatically if absent.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--handedness", choices=("any", "left", "right"), default="any")
    parser.add_argument("--mirror", action="store_true",
                        help="Mirror only the displayed preview; classifier input stays unchanged.")
    parser.add_argument("--mirror-input", action="store_true",
                        help="Flip frames before MediaPipe and classification; may change recognition results.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--success-confidence", type=float, default=10.0,
                        help="Advance when the active target letter reaches this probability (0-100).")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu",
                        help="MediaPipe inference delegate (CPU is the more compatible default).")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("top-k must be at least 1")
    if not 0 <= args.success_confidence <= 100:
        parser.error("success-confidence must be between 0 and 100")
    if args.mirror and args.mirror_input:
        parser.error("choose either --mirror (preview only) or --mirror-input, not both")

    bundle = load_rf_bundle(args.model)
    classifier = bundle["model"]
    class_names = bundle["class_names"]
    name_to_id = {name: index for index, name in enumerate(class_names)}
    top_k = min(args.top_k, len(class_names))
    hand_model_path = ensure_hand_model(args.hand_model)

    delegate = (python.BaseOptions.Delegate.GPU if args.device == "gpu"
                else python.BaseOptions.Delegate.CPU)
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(hand_model_path), delegate=delegate),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        landmarker.close()
        raise SystemExit(f"Could not open webcam {args.camera}.")

    targets = list(class_names)
    target_index = 0
    completed = False
    event_message = ""
    event_until = 0.0
    last_timestamp = -1
    last_console_log = 0.0
    print(f"Loaded Random Forest with {len(class_names)} classes. "
          "Sign each target in order; press j to skip, q or Esc to quit.")
    if {"J", "Z"}.issubset(class_names):
        print("J and Z are included as single-frame poses; motion recognition is not modeled by this RF.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a frame from the webcam.")
                break
            if args.mirror_input:
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp = max(time.monotonic_ns() // 1_000_000, last_timestamp + 1)
            last_timestamp = timestamp
            result = landmarker.detect_for_video(mp_image, timestamp)
            landmarks, detected_handedness = choose_hand(result, args.handedness)

            candidates: list[tuple[str, float]] = []
            ui_lines: list[tuple[str, int, float, tuple[int, int, int]]] = []
            target_label = targets[target_index] if not completed else None
            if landmarks is not None:
                draw_hand(frame, landmarks)
                if not completed:
                    skeleton = render_hand_landmarks(landmarks)
                    features = image_to_features(skeleton, bundle["feature_size"]).reshape(1, -1)
                    probabilities = classifier.predict_proba(features)[0]
                    class_ids = classifier.classes_
                    order = np.argsort(probabilities)[::-1][:top_k]
                    candidates = [(class_names[int(class_ids[position])],
                                   float(probabilities[position]) * 100) for position in order]
                    target_id = name_to_id[target_label]
                    prob_position = int(np.where(class_ids == target_id)[0][0])
                    target_confidence = float(probabilities[prob_position]) * 100
                    now = time.monotonic()
                    if target_confidence >= args.success_confidence:
                        event_message = f"Correct: {target_label} ({target_confidence:.1f}%)"
                        event_until = now + 1.0
                        print(f"\n{event_message}")
                        target_index += 1
                        completed = target_index >= len(targets)
                        if completed:
                            print("Practice sequence complete!")
                        else:
                            print(f"Next target: {targets[target_index]}")

            height = frame.shape[0]
            panel_x = 20
            if completed:
                ui_lines.append(("Sequence complete!", 35, 0.8, (0, 255, 0)))
            else:
                target_label = targets[target_index]
                ui_lines.append((f"Target {target_index + 1}/{len(targets)}: {target_label}",
                                 35, 0.8, (0, 255, 0)))
                if landmarks is None:
                    message = (f"No {args.handedness} hand detected" if args.handedness != "any"
                               else "No hand detected")
                    ui_lines.append((message, 68, 0.65, (0, 165, 255)))
                elif candidates:
                    hand_text = f"Detected: {detected_handedness} hand" if detected_handedness else ""
                    ui_lines.append((hand_text, 66, 0.55, (0, 255, 0)))
                    for rank, (letter, confidence) in enumerate(candidates, start=1):
                        ui_lines.append((f"{rank}. {letter}: {confidence:.1f}%",
                                         96 + rank * 25, 0.6, (0, 255, 0)))
                    now = time.monotonic()
                    if now - last_console_log >= 0.5:
                        summary = " | ".join(f"{letter}: {confidence:.1f}%"
                                              for letter, confidence in candidates)
                        print(f"\rTarget {target_label}: {summary}   ", end="", flush=True)
                        last_console_log = now
            if time.monotonic() < event_until:
                ui_lines.append((event_message, height - 24, 0.7, (0, 255, 0)))

            preview = cv2.flip(frame, 1) if args.mirror else frame
            for text, y, scale, color in ui_lines:
                cv2.putText(preview, text, (panel_x, y), cv2.FONT_HERSHEY_SIMPLEX,
                            scale, color, 2, cv2.LINE_AA)
            cv2.imshow("ASL landmark RF webcam - j skips, q quits", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("j") and not completed:
                print(f"\nSkipped: {targets[target_index]}.")
                event_message = f"Skipped: {targets[target_index]}"
                event_until = time.monotonic() + 1.0
                target_index += 1
                completed = target_index >= len(targets)
                if completed:
                    print("Practice sequence complete!")
                else:
                    print(f"Next target: {targets[target_index]}")
    finally:
        print()
        camera.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
