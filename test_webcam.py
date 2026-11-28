"""Run the saved ASL model on live webcam frames (press q or Esc to quit)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from model import load_best_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/best_model.pt"))
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0).")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--handedness", choices=("left", "right"), default=None,
                        help="Place the sign box on the selected side of the screen.")
    parser.add_argument("--mirror", action="store_true",
                        help="Mirror the camera view horizontally (off by default).")
    parser.add_argument("--roi-scale", type=float, default=0.75,
                        help="Detection square side as a fraction of the shorter frame dimension (0.1-1.0).")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of candidate letters and confidence percentages to display.")
    parser.add_argument("--success-confidence", type=float, default=80.0,
                        help="Minimum target confidence required to count a sign as correct (0-100).")
    parser.add_argument("--success-seconds", type=float, default=1.0,
                        help="How long the target must remain the top prediction before advancing.")
    args = parser.parse_args()
    if not 0.1 <= args.roi_scale <= 1.0:
        parser.error("roi-scale must be between 0.1 and 1.0")
    if args.top_k < 1:
        parser.error("top-k must be at least 1")
    if not 0 <= args.success_confidence <= 100:
        parser.error("success-confidence must be between 0 and 100")
    if args.success_seconds <= 0:
        parser.error("success-seconds must be positive")
    handedness = args.handedness
    while handedness is None:
        choice = input("Which hand will you sign with? [L]eft or [R]ight: ").strip().lower()
        if choice in {"l", "left"}:
            handedness = "left"
        elif choice in {"r", "right"}:
            handedness = "right"
        else:
            print("Please enter L or R.")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested, but PyTorch cannot find a CUDA device")
    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    model, checkpoint = load_best_model(args.checkpoint, map_location=device)
    model.to(device).eval()
    class_names = checkpoint["class_names"]
    top_k = min(args.top_k, len(class_names))
    targets = list(class_names)

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        raise SystemExit(f"Could not open webcam {args.camera}. Try --camera with another device index.")

    hand_label = "left" if handedness == "left" else "right"
    print(f"Using {device}; checkpoint epoch: {checkpoint.get('epoch')}. "
          f"Place your {hand_label} hand inside the box. Sign each target in order; "
          "press j to skip a sign, q or Esc to quit. This checkpoint cannot score J or Z.")
    last_console_log = 0.0
    target_index = 0
    correct_since: float | None = None
    completed = False
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a frame from the webcam.")
                break

            # Keep the camera view unmirrored by default. Enable --mirror only
            # if this camera itself supplies mirrored frames and that is desired.
            if args.mirror:
                frame = cv2.flip(frame, 1)

            # Use the indicated square as the sign region, then match dataset
            # preprocessing: grayscale, resize to 400x400, and scale to [0, 1].
            height, width = frame.shape[:2]
            side = max(1, int(min(height, width) * args.roi_scale))
            margin = int(width * 0.05)
            x1 = margin if handedness == "left" else width - side - margin
            x1 = max(0, min(width - side, x1))
            y1 = (height - side) // 2
            x2, y2 = x1 + side, y1 + side
            panel_x = width - 300 if handedness == "left" else 20
            panel_x = max(10, min(width - 240, panel_x))
            hand_region = frame[y1:y2, x1:x2]
            gray = cv2.cvtColor(hand_region, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (400, 400), interpolation=cv2.INTER_AREA)
            pixels = np.asarray(resized, dtype=np.float32) / 255.0
            image = torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0).to(device)
            if not completed:
                with torch.inference_mode():
                    probabilities = torch.softmax(model(image), dim=1)[0]
                    top_probs, top_indices = probabilities.topk(top_k)
                candidates = [(class_names[int(index)], float(probability) * 100)
                              for probability, index in zip(top_probs, top_indices)]
                label, percent = candidates[0]
                target = targets[target_index]
                target_probability = float(probabilities[class_names.index(target)]) * 100
                now = time.monotonic()
                if label == target and target_probability >= args.success_confidence:
                    if correct_since is None:
                        correct_since = now
                    elif now - correct_since >= args.success_seconds:
                        print(f"\nCorrect: {target} ({target_probability:.1f}%).")
                        target_index += 1
                        correct_since = None
                        completed = target_index >= len(targets)
                        if completed:
                            print("Practice sequence complete!")
                        else:
                            print(f"Next target: {targets[target_index]}")
                else:
                    correct_since = None
            # Draw the inference crop so the user can match the training framing.
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Place {hand_label} hand in box", (x1, max(28, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
            if completed:
                cv2.putText(frame, "Sequence complete!", (panel_x, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(frame, "J and Z are not in this model", (panel_x, 72),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
            else:
                target = targets[target_index]
                cv2.putText(frame, f"Target {target_index + 1}/{len(targets)}: {target}", (panel_x, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(frame, "J and Z are not in this model", (panel_x, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(frame, "Model candidates:", (panel_x, 95),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
                for rank, (candidate, confidence_percent) in enumerate(candidates, start=1):
                    cv2.putText(frame, f"{rank}. {candidate}: {confidence_percent:.1f}%",
                                (panel_x, 95 + rank * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (0, 255, 0), 2, cv2.LINE_AA)
                if label == target and target_probability >= args.success_confidence:
                    hold = 0.0 if correct_since is None else time.monotonic() - correct_since
                    cv2.putText(frame, f"Correct candidate: hold {max(0, args.success_seconds - hold):.1f}s",
                                (panel_x, 95 + (top_k + 1) * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (0, 255, 0), 2, cv2.LINE_AA)

                now = time.monotonic()
                if now - last_console_log >= 0.5:
                    summary = " | ".join(f"{name}: {score:.1f}%" for name, score in candidates)
                    print(f"\rTarget {target}: {summary}   ", end="", flush=True)
                    last_console_log = now
            cv2.imshow("ASL webcam test - q/Esc to quit", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("j") and not completed:
                print(f"\nSkipped: {targets[target_index]}.")
                target_index += 1
                correct_since = None
                completed = target_index >= len(targets)
                if completed:
                    print("Practice sequence complete!")
                else:
                    print(f"Next target: {targets[target_index]}")
    finally:
        print()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
