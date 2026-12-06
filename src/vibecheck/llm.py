"""The one way to call an LLM: OpenRouter, with every reply cached on disk.

The cache key is sha256(model + "\n" + prompt). Errors and empty replies (refusals come back as `null` content)
are never cached, so a rerun retries them and callers like rewrite() and judge() can fall back.
"""

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path

import httpx
from dotenv import load_dotenv

from vibecheck.config import LLM_CACHE_DIR, LLM_TIMEOUT_S, OPENROUTER_URL, ROOT


class LLMError(Exception):
    """An LLM call failed (network, HTTP status, missing key or malformed reply)."""


def _post(model: str, prompt: str) -> str:
    """Send one user message to OpenRouter and return the reply text."""
    load_dotenv(ROOT / ".env")
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise LLMError("OPENROUTER_API_KEY is not set: copy .env.example to .env and fill it in")
    resp = httpx.post(
        OPENROUTER_URL,
        headers={"Authorization": f"Bearer {key}"},
        json={"model": model, "messages": [{"role": "user", "content": prompt}]},
        timeout=LLM_TIMEOUT_S,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _usable(reply: object) -> bool:
    """A reply worth returning and caching: non-blank text."""
    return isinstance(reply, str) and bool(reply.strip())


def complete(
    model: str,
    prompt: str,
    *,
    transport: Callable[[str, str], str] | None = None,
    cache_dir: Path = LLM_CACHE_DIR,
) -> str:
    """Reply to `prompt` from the cache, or from `transport` (default `_post`) and then cache it."""
    key = hashlib.sha256((model + "\n" + prompt).encode()).hexdigest()
    path = cache_dir / f"{key}.json"
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))["reply"]
        if _usable(cached):  # an empty reply cached before this check existed: ask again
            return cached
    try:
        reply = (transport or _post)(model, prompt)
    except LLMError:
        raise
    except Exception as err:  # httpx errors, bad JSON, missing fields: all mean "no reply"
        raise LLMError(f"{model}: {err!r}") from err
    if not _usable(reply):
        raise LLMError(f"{model}: empty reply ({reply!r})")
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": model, "prompt": prompt, "reply": reply}), encoding="utf-8")
    return reply
