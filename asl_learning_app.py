"""Serve the ASL Alphabet Learning Platform and its local MediaPipe/RF API."""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import threading
import os 
from functools import partial
from http.cookies import CookieError, SimpleCookie
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from credentials import (
    JWT_TTL_SECONDS,
    create_jwt_token,
    load_credentials,
    load_progress,
    save_credential,
    save_progress,
    verify_credential,
    verify_jwt_token,
)
from landmark_rf import image_to_features, render_hand_landmarks

ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT / "webapp"
DEFAULT_MODEL = ROOT / "outputs" / "landmark_rf.joblib"
DEFAULT_MANIFEST = ROOT / "data" / "landmark_dataset" / "manifest.csv"
DEFAULT_HAND_MODEL = ROOT / "outputs" / "hand_landmarker.task"
CREDENTIALS_FILE = Path(os.environ.get("CREDENTIALS_FILE", "credentials.json"))
ACCEPTANCE_THRESHOLD = 10.0
MAX_REQUEST_BYTES = 2_000_000
MAX_AUTH_REQUEST_BYTES = 16_384
MAX_USERNAME_LENGTH = 64
MAX_PASSWORD_LENGTH = 1024
SESSION_COOKIE_NAME = "asl_session"
LESSON_ROLES = {"user", "admin"}

MODEL_BUNDLE: dict = {}
HAND_LANDMARKER = None
REFERENCE_IMAGES: dict[str, Path] = {}
INFERENCE_LOCK = threading.Lock()


def send_json(handler: SimpleHTTPRequestHandler, payload: dict, status: int = 200,
              headers: dict[str, str] | None = None) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    if headers:
        for name, value in headers.items():
            handler.send_header(name, value)
    handler.end_headers()
    handler.wfile.write(body)


class AppHandler(SimpleHTTPRequestHandler):
    """Serve frontend assets and a small, local-only prediction API."""

    def authenticated_user(self) -> dict[str, str] | None:
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie", ""))
        except CookieError:
            return None
        morsel = cookie.get(SESSION_COOKIE_NAME)
        if morsel is None:
            return None
        claims = verify_jwt_token(morsel.value)
        if claims is None:
            return None
        username = claims.get("username")
        role = claims.get("role")
        if not isinstance(username, str) or not isinstance(role, str):
            return None
        return {"username": username, "role": role}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/auth/session":
            user = self.authenticated_user()
            send_json(self, {
                "authenticated": user is not None,
                "username": user["username"] if user else None,
                "role": user["role"] if user else None,
                "can_access_lessons": bool(user and user["role"] in LESSON_ROLES),
            })
            return
        if parsed.path == "/api/progress":
            user = self.authenticated_user()
            if user is None:
                send_json(self, {"error": "Sign in to view saved progress."}, 401)
                return
            if user["role"] not in LESSON_ROLES:
                send_json(self, {"error": "Your account cannot access lessons."}, 403)
                return
            try:
                completed = load_progress(CREDENTIALS_FILE, user["username"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"Progress storage error: {type(exc).__name__}: {exc}", flush=True)
                send_json(self, {"error": "Could not load saved progress."}, 500)
                return
            send_json(self, {"completed": completed})
            return
        if parsed.path == "/api/health":
            user = self.authenticated_user()
            if user is None:
                send_json(self, {"error": "Sign in to access lessons."}, 401)
                return
            if user["role"] not in LESSON_ROLES:
                send_json(self, {"error": "Your account cannot access lessons."}, 403)
                return
            send_json(self, {
                "ready": bool(MODEL_BUNDLE and HAND_LANDMARKER),
                "letters": MODEL_BUNDLE.get("class_names", []),
                "reference_letters": sorted(REFERENCE_IMAGES),
                "threshold": ACCEPTANCE_THRESHOLD,
            })
            return
        if parsed.path.startswith("/api/reference/"):
            user = self.authenticated_user()
            if user is None:
                send_json(self, {"error": "Sign in to access lesson references."}, 401)
                return
            if user["role"] not in LESSON_ROLES:
                send_json(self, {"error": "Your account cannot access lessons."}, 403)
                return
            letter = unquote(parsed.path.rsplit("/", 1)[-1]).upper()
            image_path = REFERENCE_IMAGES.get(letter)
            if image_path is None or not image_path.is_file():
                send_json(self, {"error": f"No lesson reference image found for {letter}."}, 404)
                return
            content_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
            try:
                content = image_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "private, no-store")
                self.end_headers()
                self.wfile.write(content)
            except OSError:
                send_json(self, {"error": "Could not read the reference image."}, 500)
            return
        if parsed.path.startswith("/api/"):
            send_json(self, {"error": "Unknown API endpoint."}, 404)
            return
        self.path = parsed.path or "/"
        super().do_GET()

    def handle_auth_request(self, path: str) -> None:
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            send_json(self, {"error": "Invalid content length."}, 400)
            return
        if content_length <= 0 or content_length > MAX_AUTH_REQUEST_BYTES:
            send_json(self, {"error": "Request is empty or too large."}, 413)
            return
        try:
            payload = json.loads(self.rfile.read(content_length))
        except (UnicodeDecodeError, json.JSONDecodeError):
            send_json(self, {"error": "Request body must be valid JSON."}, 400)
            return
        if not isinstance(payload, dict):
            send_json(self, {"error": "Request body must be a JSON object."}, 400)
            return

        username = payload.get("username")
        password = payload.get("password")
        if not isinstance(username, str) or not isinstance(password, str):
            send_json(self, {"error": "Username and password are required."}, 400)
            return
        username = username.strip()
        if not username or len(username) > MAX_USERNAME_LENGTH:
            send_json(self, {"error": f"Username must be 1-{MAX_USERNAME_LENGTH} characters."}, 400)
            return
        if not password or len(password) > MAX_PASSWORD_LENGTH:
            send_json(self, {"error": "Password is required and must be at most 1024 characters."}, 400)
            return

        try:
            if path == "/api/auth/signup":
                if len(password) < 8:
                    send_json(self, {"error": "Password must be at least 8 characters."}, 400)
                    return
                if not save_credential(CREDENTIALS_FILE, username, password):
                    send_json(self, {"error": "That username is already registered."}, 409)
                    return
                send_json(self, {"message": "Account created. You can now sign in."}, 201)
                return

            if verify_credential(CREDENTIALS_FILE, username, password):
                credentials = load_credentials(CREDENTIALS_FILE)
                entry = credentials.get(username)
                role = entry.get("role", "user") if entry else None
                if not isinstance(role, str):
                    send_json(self, {"error": "Account role is invalid."}, 500)
                    return
                token = create_jwt_token({"username": username, "role": role})
                cookie = (f"{SESSION_COOKIE_NAME}={token}; Path=/; HttpOnly; "
                          f"SameSite=Lax; Max-Age={JWT_TTL_SECONDS}")
                send_json(self, {"message": "Sign in successful."},
                          headers={"Set-Cookie": cookie})
            else:
                send_json(self, {"error": "Invalid username or password."}, 401)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Authentication storage error: {type(exc).__name__}: {exc}", flush=True)
            send_json(self, {"error": "Could not access credential storage."}, 500)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/progress":
            user = self.authenticated_user()
            if user is None:
                send_json(self, {"error": "Sign in to save progress."}, 401)
                return
            if user["role"] not in LESSON_ROLES:
                send_json(self, {"error": "Your account cannot access lessons."}, 403)
                return
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                send_json(self, {"error": "Invalid content length."}, 400)
                return
            if content_length <= 0 or content_length > MAX_AUTH_REQUEST_BYTES:
                send_json(self, {"error": "Request is empty or too large."}, 413)
                return
            try:
                payload = json.loads(self.rfile.read(content_length))
            except (UnicodeDecodeError, json.JSONDecodeError):
                send_json(self, {"error": "Request body must be valid JSON."}, 400)
                return
            if not isinstance(payload, dict) or not isinstance(payload.get("completed"), list):
                send_json(self, {"error": "Request must include a completed letters list."}, 400)
                return
            if any(
                not isinstance(letter, str) or len(letter) != 1
                or letter not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                for letter in payload["completed"]
            ):
                send_json(self, {"error": "Completed letters must be uppercase A-Z."}, 400)
                return
            try:
                completed = save_progress(CREDENTIALS_FILE, user["username"], payload["completed"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"Progress storage error: {type(exc).__name__}: {exc}", flush=True)
                send_json(self, {"error": "Could not save progress."}, 500)
                return
            send_json(self, {"completed": completed})
            return
        if path in {"/api/auth/signup", "/api/auth/login"}:
            self.handle_auth_request(path)
            return
        if path == "/api/auth/logout":
            expired_cookie = (f"{SESSION_COOKIE_NAME}=; Path=/; HttpOnly; "
                              "SameSite=Lax; Max-Age=0")
            send_json(self, {"message": "Signed out."},
                      headers={"Set-Cookie": expired_cookie})
            return
        if path != "/api/predict":
            send_json(self, {"error": "Unknown API endpoint."}, 404)
            return
        user = self.authenticated_user()
        if user is None:
            send_json(self, {"error": "Sign in to use lesson recognition."}, 401)
            return
        if user["role"] not in LESSON_ROLES:
            send_json(self, {"error": "Your account cannot access lessons."}, 403)
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            send_json(self, {"error": "Invalid content length."}, 400)
            return
        if content_length <= 0 or content_length > MAX_REQUEST_BYTES:
            send_json(self, {"error": "Frame is empty or too large."}, 413)
            return
        try:
            payload = json.loads(self.rfile.read(content_length))
            encoded = payload.get("image", "")
            if "," in encoded:
                encoded = encoded.split(",", 1)[1]
            image_bytes = base64.b64decode(encoded, validate=True)
            frame = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("Could not decode the webcam frame.")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            with INFERENCE_LOCK:
                result = HAND_LANDMARKER.detect(mp_image)
                if not result.hand_landmarks:
                    send_json(self, {"detected": False, "probabilities": {}, "candidates": []})
                    return
                landmarks = result.hand_landmarks[0]
                handedness_entries = result.handedness[0] if result.handedness else []
                handedness = (handedness_entries[0].category_name.lower()
                              if handedness_entries else "unknown")
                skeleton = render_hand_landmarks(landmarks)
                features = image_to_features(skeleton, MODEL_BUNDLE["feature_size"]).reshape(1, -1)
                model = MODEL_BUNDLE["model"]
                probabilities = model.predict_proba(features)[0]
                class_names = MODEL_BUNDLE["class_names"]
                scores = {class_names[int(class_id)]: float(probability) * 100
                          for class_id, probability in zip(model.classes_, probabilities)}
                candidates = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:5]
            send_json(self, {
                "detected": True,
                "handedness": handedness,
                "probabilities": scores,
                "candidates": [{"letter": letter, "confidence": confidence}
                               for letter, confidence in candidates],
            })
        except (ValueError, binascii.Error, json.JSONDecodeError) as exc:
            send_json(self, {"error": str(exc)}, 400)
        except Exception as exc:  # Keep API failures visible to the frontend without killing the server.
            print(f"Prediction error: {type(exc).__name__}: {exc}", flush=True)
            send_json(self, {"error": "Could not process this camera frame."}, 500)

    def log_message(self, format: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {format % args}", flush=True)


def load_assets(model_path: Path, manifest_path: Path, hand_model_path: Path) -> None:
    global MODEL_BUNDLE, HAND_LANDMARKER, REFERENCE_IMAGES
    if not model_path.is_file():
        raise FileNotFoundError(f"Random Forest model not found: {model_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
    if not hand_model_path.is_file():
        raise FileNotFoundError(f"MediaPipe hand model not found: {hand_model_path}")
    if not FRONTEND_DIR.is_dir():
        raise FileNotFoundError(f"Frontend directory not found: {FRONTEND_DIR}")

    MODEL_BUNDLE = joblib.load(model_path)
    required = {"model", "class_names", "feature_size"}
    if not required.issubset(MODEL_BUNDLE):
        raise ValueError(f"Model bundle must contain: {', '.join(sorted(required))}")
    frame = pd.read_csv(manifest_path)
    train_rows = frame.loc[frame["split"] == "train", ["label", "image_path"]]
    references: dict[str, Path] = {}
    for row in train_rows.itertuples(index=False):
        references.setdefault(str(row.label).upper(), Path(row.image_path))
    REFERENCE_IMAGES = references

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(hand_model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )
    HAND_LANDMARKER = vision.HandLandmarker.create_from_options(options)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--hand-model", type=Path, default=DEFAULT_HAND_MODEL)
    parser.add_argument("--host", default="127.0.0.1",
                        help="Bind locally by default so webcam frames remain on this computer.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    try:
        load_assets(args.model.expanduser(), args.manifest.expanduser(), args.hand_model.expanduser())
    except Exception as exc:
        parser.error(f"Could not start the app: {exc}")

    server = ThreadingHTTPServer((args.host, args.port), partial(AppHandler, directory=str(FRONTEND_DIR)))
    print(f"ASL Alphabet Learning Platform running at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop. Camera frames are processed locally.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping app...")
    finally:
        server.server_close()
        if HAND_LANDMARKER is not None:
            HAND_LANDMARKER.close()


if __name__ == "__main__":
    main()
