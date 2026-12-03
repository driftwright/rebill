"""Write an opt-in request log from your own SDK calls, for ``rebill`` to read.

Agents built on the Anthropic, OpenAI or Google GenAI SDKs leave no transcript
behind. This module appends one JSON line per model response, keeping the
provider's own ``usage`` object as returned, so rebill can bill it with the same
rules as the agent readers::

    from rebill.record import record, recording

    response = client.messages.create(...)
    record(response, session="nightly-triage")

    client = recording(anthropic.Anthropic(), session="nightly-triage")
    client.messages.create(...)  # recorded after it returns

``recording`` wraps a client and records whatever ``create``/``parse``/
``generate_content`` return when it has usage; for streams, call ``record`` on
the final message (``stream.get_final_message()``, the ``response.completed``
event's response). Nothing but token counts, ids, model and tier is written:
no prompts, no outputs. The log goes to ``path``, else ``$REBILL_LOG``, else
``~/.rebill/requests/<YYYY-MM-DD>.jsonl``. The SDKs are not dependencies.

Each line looks like::

    {"rebill_log": 1, "ts": "...", "provider": "anthropic", "model": "...",
     "id": "msg_...", "session": "...", "thread": "main", "service_tier": null,
     "usage": {...as the provider returned it...}}
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FORMAT = 1
_RECORDED = ("create", "parse", "generate_content")


def default_dir() -> Path:
    return Path.home() / ".rebill" / "requests"


def _plain(value: Any) -> Any:
    """An SDK object (pydantic model, dataclass-ish) as plain JSON data."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    for method in ("model_dump", "to_dict", "dict"):
        fn = getattr(value, method, None)
        if callable(fn):
            try:
                return _plain(fn())
            except TypeError:
                continue
    if hasattr(value, "__dict__"):
        return {k: _plain(v) for k, v in vars(value).items() if not k.startswith("_")}
    return str(value)


def _get(obj: Any, *names: str) -> Any:
    for name in names:
        value = obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)
        if value is not None:
            return value
    return None


def provider_of(usage: Mapping[str, Any]) -> str | None:
    """Which provider's usage shape this is."""
    keys = set(usage)
    if keys & {"cache_creation_input_tokens", "cache_read_input_tokens", "cache_creation"}:
        return "anthropic"
    if keys & {"prompt_token_count", "promptTokenCount", "candidates_token_count"}:
        return "google"
    if keys & {"prompt_tokens", "input_tokens_details", "completion_tokens"}:
        return "openai"
    if {"input_tokens", "output_tokens"} <= keys:
        return "anthropic"
    return None


def entry(
    response: Any,
    session: str | None = None,
    thread: str = "main",
    provider: str | None = None,
    when: datetime | None = None,
) -> dict[str, Any] | None:
    """The log line for one response, or ``None`` when it carries no usage."""
    raw = _get(response, "usage", "usage_metadata", "usageMetadata")
    usage = _plain(raw)
    if not isinstance(usage, dict) or not usage:
        return None
    return {
        "rebill_log": FORMAT,
        "ts": (when or datetime.now(timezone.utc)).isoformat().replace("+00:00", "Z"),
        "provider": provider or provider_of(usage),
        "model": _get(response, "model", "model_version", "modelVersion"),
        "id": _get(response, "id", "response_id", "responseId"),
        "session": session,
        "thread": thread,
        "service_tier": _get(response, "service_tier"),
        "usage": usage,
    }


def _target(path: str | Path | None) -> Path:
    if path is not None:
        return Path(path).expanduser()
    if os.environ.get("REBILL_LOG"):
        return Path(os.environ["REBILL_LOG"]).expanduser()
    return default_dir() / f"{datetime.now().date().isoformat()}.jsonl"


def record(
    response: Any,
    path: str | Path | None = None,
    session: str | None = None,
    thread: str = "main",
    provider: str | None = None,
) -> Any:
    """Append ``response``'s usage to the request log; returns ``response`` unchanged."""
    line = entry(response, session, thread, provider)
    if line is not None:
        target = _target(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, separators=(",", ":")) + "\n")
    return response


class _Recording:
    def __init__(self, inner: Any, options: dict[str, Any]) -> None:
        self._inner = inner
        self._options = options

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._inner, name)
        if name in _RECORDED and callable(value):

            def call(*args: Any, **kwargs: Any) -> Any:
                return record(value(*args, **kwargs), **self._options)

            return call
        if callable(value) or isinstance(value, (str, int, float, bool, bytes)) or value is None:
            return value
        return _Recording(value, self._options)


def recording(
    client: Any,
    path: str | Path | None = None,
    session: str | None = None,
    thread: str = "main",
    provider: str | None = None,
) -> Any:
    """``client`` with every ``create``/``parse``/``generate_content`` result recorded."""
    return _Recording(
        client, {"path": path, "session": session, "thread": thread, "provider": provider}
    )
