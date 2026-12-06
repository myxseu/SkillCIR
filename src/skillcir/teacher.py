from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import requests
from PIL import Image

TEACHER_MODEL = "qwen3.7-plus"
TEACHER_KEY_ENV = "TEACHER_API_KEY"


def text_part(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def image_part(path: str | Path, maxside: int | None = None, quality: int = 90) -> dict[str, Any]:
    return {"type": "image", "path": os.path.abspath(str(path)), "maxside": maxside, "quality": quality}


def encode_image(path: str, maxside: int | None, quality: int) -> str:
    if maxside is None:
        kind = "jpeg" if path.lower().endswith((".jpg", ".jpeg")) else "png"
        with open(path, "rb") as handle:
            return f"data:image/{kind};base64," + base64.b64encode(handle.read()).decode()
    image = Image.open(path).convert("RGB")
    width, height = image.size
    if max(width, height) > maxside:
        scale = maxside / max(width, height)
        image = image.resize((int(width * scale), int(height * scale)), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def chat_url(url: str) -> str:
    url = url.rstrip("/")
    return url if url.endswith("/chat/completions") else url + "/chat/completions"


class TeacherClient:
    def __init__(self, url: str, model: str, key_env: str, cache_path: str | Path, *, inflight: int = 8,
                 timeout: int = 300, attempts: int = 5, session: Any = None) -> None:
        if inflight < 1:
            raise ValueError("inflight must be positive")
        self.url = chat_url(url) if url else ""
        self.model = model
        self.key_env = key_env
        self.timeout = timeout
        self.attempts = attempts
        self.session = session or requests
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._slots = threading.BoundedSemaphore(inflight)
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str], str] = {}
        self.stats = {"requests": 0, "cache_hits": 0, "retries": 0}
        if self.cache_path.exists():
            self._load_cache()

    def _load_cache(self) -> None:
        data = self.cache_path.read_bytes()
        good = 0
        for line in data.splitlines(keepends=True):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if data[good + len(line):].strip():
                        raise ValueError(f"corrupt teacher cache {self.cache_path} at byte {good}")
                    with self.cache_path.open("r+b") as handle:
                        handle.truncate(good)
                    return
                self._cache[(row["key"], row["request"])] = row["text"]
            good += len(line)
        if data and not data.endswith(b"\n"):
            with self.cache_path.open("ab") as handle:
                handle.write(b"\n")

    @staticmethod
    def signature(model: str, content: str | Sequence[dict[str, Any]], max_tokens: int,
                  options: dict[str, Any] | None) -> str:
        value = {"model": model, "content": content, "max_tokens": max_tokens, "temperature": 0.0,
                 "options": options or {}}
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def cached(self, key: str, content: str | Sequence[dict[str, Any]], max_tokens: int,
               options: dict[str, Any] | None = None) -> str | None:
        return self._cache.get((key, self.signature(self.model, content, max_tokens, options)))

    def _remember(self, key: str, request: str, text: str) -> None:
        with self._lock:
            self._cache[(key, request)] = text
            with self.cache_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "request": request, "text": text}, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

    def _messages(self, content: str | Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        if isinstance(content, str):
            return [{"role": "user", "content": content}]
        parts = []
        for part in content:
            if part["type"] == "image":
                url = encode_image(part["path"], part["maxside"], part["quality"])
                parts.append({"type": "image_url", "image_url": {"url": url}})
            else:
                parts.append({"type": "text", "text": part["text"]})
        return [{"role": "user", "content": parts}]

    def complete(self, content: str | Sequence[dict[str, Any]], *, key: str, max_tokens: int,
                 options: dict[str, Any] | None = None, reasoning_fallback: bool = False) -> str:
        request = self.signature(self.model, content, max_tokens, options)
        with self._lock:
            hit = self._cache.get((key, request))
            if hit is not None:
                self.stats["cache_hits"] += 1
                return hit
        if not self.url:
            raise SystemExit(f"teacher call {key!r} is not cached and no --teacher-url was given")
        api_key = os.environ.get(self.key_env, "")
        if not api_key:
            raise SystemExit(f"teacher call {key!r} is not cached and ${self.key_env} is empty")
        payload = {"model": self.model, "messages": self._messages(content), "temperature": 0.0,
                   "max_tokens": max_tokens, **(options or {})}
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        last = ""
        with self._slots:
            for attempt in range(self.attempts):
                try:
                    response = self.session.post(self.url, json=payload, headers=headers, timeout=self.timeout)
                    status = response.status_code
                    if status == 200:
                        message = response.json()["choices"][0]["message"]
                        text = (message.get("content") or "").strip()
                        if not text and reasoning_fallback:
                            text = (message.get("reasoning_content") or "").strip()
                        if text:
                            with self._lock:
                                self.stats["requests"] += 1
                            self._remember(key, request, text)
                            return text
                        last = "empty response"
                    elif status in (401, 403, 404) or (400 <= status < 500 and status not in (408, 409, 429)):
                        raise RuntimeError(f"teacher request {key!r} rejected: HTTP {status}: {response.text[:300]}")
                    else:
                        last = f"HTTP {status}: {response.text[:200]}"
                except (requests.RequestException, ValueError, KeyError, IndexError) as error:
                    last = f"{type(error).__name__}: {str(error)[:200]}"
                with self._lock:
                    self.stats["retries"] += 1
                time.sleep(2 * (attempt + 1) * (3 if "429" in last else 1))
        raise RuntimeError(f"teacher request {key!r} failed after {self.attempts} attempts: {last}")
