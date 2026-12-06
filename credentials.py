"""Local credential storage for the ASL learning app."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import tempfile
import threading
import secrets
import time
from pathlib import Path
import jwt

PBKDF2_ITERATIONS = 600_000
LEGACY_PBKDF2_ITERATIONS = 100_000
_CREDENTIALS_LOCK = threading.RLock()

JWT_SECRET_KEY = os.environ.get("JWT_SECRET_KEY") or secrets.token_urlsafe(32)
ALGORITHM = "HS256"
JWT_TTL_SECONDS = 8 * 60 * 60

def create_jwt_token(credentials: dict[str, object]) -> str:
    username = credentials.get("username")
    role = credentials.get("role")
    if not isinstance(username, str) or not isinstance(role, str):
        raise ValueError("JWT credentials must include a username and role.")
    payload = {
        "username": username,
        "role": role,
        "exp": int(time.time()) + JWT_TTL_SECONDS,
    }
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=ALGORITHM)

def verify_jwt_token(token: str) -> dict[str, object] | None:
    try:
        decoded_payload = jwt.decode(
            token,
            JWT_SECRET_KEY,
            algorithms=[ALGORITHM],
            options={"require": ["exp", "username", "role"]},
        )
    except jwt.InvalidTokenError:
        return None
    if not isinstance(decoded_payload.get("username"), str) or not isinstance(decoded_payload.get("role"), str):
        return None
    return decoded_payload

def hash_password(password: str, salt: bytes | None = None,
                  iterations: int = PBKDF2_ITERATIONS) -> dict[str, str]:
    if salt is None:
        salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return {"salt": salt.hex(), "hash": digest.hex(), "iterations": str(iterations)}


def load_credentials(filepath: str | Path) -> dict[str, dict[str, object]]:
    path = Path(filepath)
    with _CREDENTIALS_LOCK:
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as handle:
            credentials = json.load(handle)
    if not isinstance(credentials, dict) or any(
        not isinstance(username, str)
        or not isinstance(entry, dict)
        or not isinstance(entry.get("salt"), str)
        or not isinstance(entry.get("hash"), str)
        or ("iterations" in entry and not isinstance(entry["iterations"], str))
        or (
            "progress" in entry
            and (
                not isinstance(entry["progress"], list)
                or any(not isinstance(letter, str) for letter in entry["progress"])
            )
        )
        for username, entry in credentials.items()
    ):
        raise ValueError("Credential file has an invalid format.")
    return credentials


def _write_credentials(path: Path, credentials: dict[str, dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(credentials, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def save_credential(filepath: str | Path, username: str, password: str) -> bool:
    path = Path(filepath)
    with _CREDENTIALS_LOCK:
        credentials = load_credentials(path)
        if username in credentials:
            return False
        credential_entry: dict[str, object] = {}
        credential_entry.update(hash_password(password))
        credentials[username] = credential_entry
        credentials[username]["role"] = "user"  # Assign a default role
        _write_credentials(path, credentials)
    return True


def load_progress(filepath: str | Path, username: str) -> list[str]:
    with _CREDENTIALS_LOCK:
        credentials = load_credentials(filepath)
        entry = credentials.get(username)
        if entry is None:
            raise ValueError("Account does not exist.")
        progress = entry.get("progress", [])
        if not isinstance(progress, list) or any(
            not isinstance(letter, str)
            or len(letter) != 1
            or letter not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            for letter in progress
        ):
            raise ValueError("Account progress has an invalid format.")
        return sorted({letter for letter in progress if isinstance(letter, str)})


def save_progress(filepath: str | Path, username: str, completed: list[str]) -> list[str]:
    if any(
        not isinstance(letter, str) or len(letter) != 1 or letter not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        for letter in completed
    ):
        raise ValueError("Completed letters must be uppercase A-Z.")
    normalized = sorted(set(completed))
    path = Path(filepath)
    with _CREDENTIALS_LOCK:
        credentials = load_credentials(path)
        entry = credentials.get(username)
        if entry is None:
            raise ValueError("Account does not exist.")
        entry["progress"] = normalized
        _write_credentials(path, credentials)
    return normalized


def verify_credential(filepath: str | Path, username: str, password: str) -> bool:
    credentials = load_credentials(filepath)
    entry = credentials.get(username)
    if entry is None:
        return False
    salt_value = entry["salt"]
    hash_value = entry["hash"]
    iterations_value = entry.get("iterations", str(LEGACY_PBKDF2_ITERATIONS))
    if not isinstance(salt_value, str) or not isinstance(hash_value, str) or not isinstance(iterations_value, str):
        raise ValueError("Credential entry has an invalid format.")
    salt = bytes.fromhex(salt_value)
    expected = bytes.fromhex(hash_value)
    iterations = int(iterations_value)
    if iterations not in {LEGACY_PBKDF2_ITERATIONS, PBKDF2_ITERATIONS}:
        raise ValueError("Credential entry has an unsupported hash iteration count.")
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)
