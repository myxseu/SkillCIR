from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from .constants import (
    COMPOSER_INSTRUCTION_PREFIX,
    COMPOSER_MAX_TOKENS,
    IMAGE_MAX_PIXELS,
    IMAGE_MIN_PIXELS,
    IMAGE_TOKEN_FACTOR,
    VERIFIER_CHAT_TEMPLATE_KWARGS,
    VERIFIER_ONLY_NO,
    VERIFIER_ONLY_YES,
    VERIFIER_TOP_LOGPROBS,
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def image_tokens(width: int, height: int) -> int:
    factor = IMAGE_TOKEN_FACTOR
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > IMAGE_MAX_PIXELS:
        beta = math.sqrt(height * width / IMAGE_MAX_PIXELS)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < IMAGE_MIN_PIXELS:
        beta = math.sqrt(IMAGE_MIN_PIXELS / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return (h_bar // factor) * (w_bar // factor)


def endpoints_from_argument(value: str) -> list[str]:
    endpoints = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if item.isdigit():
            item = f"127.0.0.1:{item}"
        if not item.startswith(("http://", "https://")):
            item = "http://" + item
        item = item.rstrip("/")
        if not item.endswith("/v1"):
            item += "/v1"
        endpoints.append(item)
    if not endpoints:
        raise ValueError("at least one endpoint is required")
    return endpoints


class MLLMClient:
    def __init__(self, endpoints: list[str], model: str, *, cache_dir: str | Path | None,
                 per_endpoint_inflight: int = 8, timeout: int = 240, attempts: int = 6,
                 long_endpoints: list[str] | None = None, long_threshold: int = 0,
                 long_inflight: int = 2, long_timeout: int = 900) -> None:
        if per_endpoint_inflight < 1 or long_inflight < 1:
            raise ValueError("per_endpoint_inflight and long_inflight must be positive")
        self.endpoints = list(endpoints)
        self.long_endpoints = list(long_endpoints or [])
        if self.long_endpoints and long_threshold < 1:
            raise ValueError("long_endpoints need a positive long_threshold (image tokens)")
        if set(self.long_endpoints) & set(self.endpoints):
            raise ValueError("a server cannot be both an ordinary and a long-context endpoint")
        self.long_threshold = long_threshold
        self.per_endpoint_inflight = per_endpoint_inflight
        self.long_inflight = long_inflight
        self.long_timeout = long_timeout
        self.model = model
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.attempts = attempts
        self._slots = {e: threading.BoundedSemaphore(per_endpoint_inflight) for e in self.endpoints}
        self._slots.update({e: threading.BoundedSemaphore(long_inflight) for e in self.long_endpoints})
        self._lock = threading.Lock()
        self._sizes: dict[str, tuple[int, int]] = {}
        self.stats = {"requests": 0, "cache_hits": 0, "retries": 0, "only_yes": 0, "only_no": 0,
                      "long_requests": 0}

    def endpoint_for(self, key: str) -> str:
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        return self.endpoints[int.from_bytes(digest[:8], "big") % len(self.endpoints)]

    def _image_size(self, path: str | Path) -> tuple[int, int]:
        path = os.path.abspath(str(path))
        size = self._sizes.get(path)
        if size is None:
            with Image.open(path) as image:
                size = image.size
            with self._lock:
                self._sizes[path] = size
        return size

    def request_image_tokens(self, images: list[str | Path], image_mode: str = "file", maxside: int = 0) -> int:
        total = 0
        for path in images:
            width, height = self._image_size(path)
            if image_mode == "b64" and maxside and max(width, height) > maxside:
                scale = maxside / max(width, height)
                width, height = int(width * scale), int(height * scale)
            total += image_tokens(width, height)
        return total

    def needs_long_context(self, images: list[str | Path], image_mode: str = "file", maxside: int = 0) -> bool:
        if not self.long_endpoints:
            return False
        return self.request_image_tokens(images, image_mode, maxside) > self.long_threshold

    def _route(self, key: str, images: list[str | Path], image_mode: str = "file", maxside: int = 0) -> str:
        if self.needs_long_context(images, image_mode, maxside):
            with self._lock:
                self.stats["long_requests"] += 1
            digest = hashlib.sha256(key.encode("utf-8")).digest()
            return self.long_endpoints[int.from_bytes(digest[:8], "big") % len(self.long_endpoints)]
        return self.endpoint_for(key)

    def _cache_file(self, signature: str) -> Path:
        name = _sha(signature)
        return self.cache_dir / name[:2] / f"{name}.json"

    def _cache_get(self, signature: str) -> dict[str, Any] | None:
        if self.cache_dir is None:
            return None
        path = self._cache_file(signature)
        if not path.exists():
            return None
        try:
            with path.open(encoding="utf-8") as handle:
                value = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return None
        with self._lock:
            self.stats["cache_hits"] += 1
        return value

    def _cache_put(self, signature: str, value: dict[str, Any]) -> None:
        if self.cache_dir is None:
            return
        path = self._cache_file(signature)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = endpoint + "/chat/completions"
        timeout = self.long_timeout if endpoint in self.long_endpoints else self.timeout
        last = ""
        with self._slots[endpoint]:
            for attempt in range(self.attempts):
                try:
                    response = requests.post(url, json=payload, timeout=timeout)
                    if response.status_code == 200:
                        value = response.json()
                        if value.get("choices"):
                            with self._lock:
                                self.stats["requests"] += 1
                            return value
                        last = f"no choices: {str(value)[:200]}"
                    else:
                        last = f"HTTP {response.status_code}: {response.text[:200]}"
                except (requests.RequestException, ValueError) as exc:
                    last = f"{type(exc).__name__}: {str(exc)[:200]}"
                with self._lock:
                    self.stats["retries"] += 1
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"MLLM request failed after {self.attempts} attempts at {url}: {last}")

    @staticmethod
    def raw_image_uri(path: str | Path) -> str:
        path = str(path)
        kind = "jpeg" if path.endswith((".jpg", ".jpeg")) else "png"
        with open(path, "rb") as handle:
            return f"data:image/{kind};base64," + base64.b64encode(handle.read()).decode()

    @staticmethod
    def resized_image_uri(path: str | Path, maxside: int) -> str:
        image = Image.open(path).convert("RGB")
        width, height = image.size
        if maxside and max(width, height) > maxside:
            scale = maxside / max(width, height)
            image = image.resize((int(width * scale), int(height * scale)), Image.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=88)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()

    def verifier_image(self, path: str | Path, image_mode: str, maxside: int) -> dict[str, Any]:
        if image_mode == "file":
            url = "file://" + os.path.abspath(str(path))
        elif image_mode == "b64":
            url = self.resized_image_uri(path, maxside)
        else:
            raise ValueError(f"unknown image_mode {image_mode!r}")
        return {"type": "image_url", "image_url": {"url": url}}

    def caption(self, system_prompt: str, reference_image: str | Path, instruction: str, *,
                key: str) -> str:
        signature = json.dumps({"kind": "composer", "model": self.model, "system": system_prompt,
                                "image": os.path.abspath(str(reference_image)),
                                "instruction": instruction, "max_tokens": COMPOSER_MAX_TOKENS},
                               sort_keys=True, ensure_ascii=False)
        cached = self._cache_get(signature)
        if cached is not None:
            return cached["text"]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": self.raw_image_uri(reference_image)}},
                {"type": "text", "text": COMPOSER_INSTRUCTION_PREFIX + instruction},
            ]},
        ]
        payload = {"model": self.model, "messages": messages, "temperature": 0.0,
                   "max_tokens": COMPOSER_MAX_TOKENS}
        value = self._post(self._route(key, [reference_image]), payload)
        text = value["choices"][0]["message"]["content"]
        self._cache_put(signature, {"text": text})
        return text

    def sample_captions(self, system_prompt: str, reference_image: str | Path, instruction: str, *,
                        key: str, n: int, temperature: float, seed: int) -> list[str]:
        signature = json.dumps({"kind": "composer_samples", "model": self.model, "system": system_prompt,
                                "image": os.path.abspath(str(reference_image)), "instruction": instruction,
                                "max_tokens": COMPOSER_MAX_TOKENS, "n": n, "temperature": temperature,
                                "seed": seed}, sort_keys=True, ensure_ascii=False)
        cached = self._cache_get(signature)
        if cached is not None:
            return cached["texts"]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": self.raw_image_uri(reference_image)}},
                {"type": "text", "text": COMPOSER_INSTRUCTION_PREFIX + instruction},
            ]},
        ]
        payload = {"model": self.model, "messages": messages, "temperature": temperature,
                   "max_tokens": COMPOSER_MAX_TOKENS, "n": n, "seed": seed}
        value = self._post(self._route(key, [reference_image]), payload)
        texts = [choice["message"]["content"] for choice in value["choices"]]
        self._cache_put(signature, {"texts": texts})
        return texts

    def rationale(self, prompt: str, images: list[str | Path], answer: str, follow_up: str, *, key: str,
                  image_mode: str = "file", maxside: int = 0, max_tokens: int = 200) -> str:
        signature = json.dumps({"kind": "rationale", "model": self.model, "prompt": prompt,
                                "images": [os.path.abspath(str(p)) for p in images], "answer": answer,
                                "follow_up": follow_up, "image_mode": image_mode, "maxside": maxside,
                                "max_tokens": max_tokens}, sort_keys=True, ensure_ascii=False)
        cached = self._cache_get(signature)
        if cached is not None:
            return cached["text"]
        content = [self.verifier_image(p, image_mode, maxside) for p in images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content},
                    {"role": "assistant", "content": answer},
                    {"role": "user", "content": [{"type": "text", "text": follow_up}]}]
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0,
                   "chat_template_kwargs": dict(VERIFIER_CHAT_TEMPLATE_KWARGS)}
        value = self._post(self._route(key, images, image_mode, maxside), payload)
        text = (value["choices"][0]["message"].get("content") or "").strip()
        self._cache_put(signature, {"text": text})
        return text

    def yes_probability(self, prompt: str, images: list[str | Path], *, key: str,
                        image_mode: str = "file", maxside: int = 0) -> float:
        signature = json.dumps({"kind": "verifier", "model": self.model, "prompt": prompt,
                                "images": [os.path.abspath(str(p)) for p in images],
                                "image_mode": image_mode, "maxside": maxside},
                               sort_keys=True, ensure_ascii=False)
        cached = self._cache_get(signature)
        if cached is not None:
            return float(cached["p"])
        content = [self.verifier_image(p, image_mode, maxside) for p in images]
        content.append({"type": "text", "text": prompt})
        payload = {"model": self.model, "messages": [{"role": "user", "content": content}],
                   "max_tokens": 1, "temperature": 0.0, "logprobs": True,
                   "top_logprobs": VERIFIER_TOP_LOGPROBS,
                   "chat_template_kwargs": dict(VERIFIER_CHAT_TEMPLATE_KWARGS)}
        value = self._post(self._route(key, images, image_mode, maxside), payload)
        try:
            top = value["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"response has no first-token log probabilities: {str(value)[:300]}") from exc
        probability = yes_probability_from_top(top)
        if probability == VERIFIER_ONLY_YES:
            with self._lock:
                self.stats["only_yes"] += 1
        elif probability == VERIFIER_ONLY_NO:
            with self._lock:
                self.stats["only_no"] += 1
        self._cache_put(signature, {"p": probability})
        return probability


def yes_probability_from_top(top: list[dict[str, Any]]) -> float:
    lp_yes = lp_no = None
    for item in top:
        token = str(item.get("token", "")).strip().lower()
        if token == "yes" and lp_yes is None:
            lp_yes = item["logprob"]
        elif token == "no" and lp_no is None:
            lp_no = item["logprob"]
    if lp_yes is None and lp_no is None:
        raise RuntimeError("neither yes nor no appeared among the top log probabilities")
    if lp_yes is None:
        return VERIFIER_ONLY_NO
    if lp_no is None:
        return VERIFIER_ONLY_YES
    e_yes, e_no = math.exp(lp_yes), math.exp(lp_no)
    return e_yes / (e_yes + e_no)
