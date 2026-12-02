# ASL Alphabet Learning Platform

The local web app uses the saved landmark Random Forest and MediaPipe hand landmarker. It is separate from the CNN testing scripts.

## Start

From the project directory, run:

```sh
.venv/bin/python asl_learning_app.py
```

Then open [http://127.0.0.1:8765](http://127.0.0.1:8765) in a browser and allow camera access. The app expects these existing files:

- `outputs/landmark_rf.joblib`
- `outputs/hand_landmarker.task`
- `data/landmark_dataset/manifest.csv`

Override any path with `--model`, `--hand-model`, or `--manifest`. The server binds to localhost by default. Camera frames are sent only to the local Python server and are not saved.

## Local accounts

The login page submits to `POST /api/auth/signup` and `POST /api/auth/login`.
Credential hashes are stored in the project-root `credentials.json`, which is
excluded from Git. Passwords are stored as salted PBKDF2 hashes, not plaintext,
and completed letters are stored separately on each account record.

Successful sign-in sets an HTTP-only session cookie that expires after eight
hours; sessions are held in memory and end when the server restarts. The app
header checks the session and lets the user sign out. This demo does not restrict
lesson endpoints to signed-in users. The server is local-only; do not expose this
HTTP server to a public network as a production authentication service.

## Lesson flow

Each supported letter has two stages:

1. Show the sign four times while the skeleton reference is visible.
2. Show it four times from memory after the reference is hidden.

The current letter is accepted when its Random Forest probability reaches 10%. To count separate repetitions, lower the hand until the app is ready for another attempt. Completed letters are saved to the signed-in account; signed-out visitors see zero account progress.

The webcam preview is mirrored with CSS. The pixels sent to MediaPipe and the classifier remain unmirrored so preview orientation does not change model input.
