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

``recording`` wraps a client, sync or async, and records whatever ``create``/
``parse``/``generate_content`` return when it has usage. Streams
(``stream=True``, ``generate_content_stream``) are passed through untouched and
recorded once, when they end or are closed: Anthropic's usage from
``message_start`` plus the last ``message_delta``, OpenAI's from
``response.completed`` (or the final Chat Completions chunk, which only carries
usage with ``stream_options={"include_usage": True}``), Google's from the last
chunk, or the ``interaction.completed`` event on the Interactions API. The
SDKs' ``.stream()`` helpers aren't wrapped; record their
``get_final_message()``. Nothing but token counts, ids, model and tier is written:
no prompts, no outputs. The log goes to ``path``, else ``$REBILL_LOG``, else
``~/.rebill/requests/<YYYY-MM-DD>.jsonl``. The SDKs are not dependencies.

Each line looks like::

    {"rebill_log": 1, "ts": "...", "provider": "anthropic", "model": "...",
     "id": "msg_...", "session": "...", "thread": "main", "service_tier": null,
     "usage": {...as the provider returned it...}}

``service_tier`` is the tier the provider says served the call: OpenAI's
``service_tier`` field, or for Google the ``x-gemini-service-tier`` response
header, which the GenAI SDK keeps in ``sdk_http_response.headers``. When the
call asked for a tier (``service_tier=`` or ``config.service_tier``), it is kept
as ``requested_service_tier``, for responses that don't say what served them.
Anthropic reports its tier inside ``usage``.
"""

from __future__ import annotations

import inspect
import json
import os
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FORMAT = 1
_RECORDED = ("create", "parse", "generate_content", "generate_content_stream")
_STREAMING = ("generate_content_stream",)
_FINAL_EVENTS = ("response.completed", "response.incomplete", "response.failed")
_TIER_HEADER = "x-gemini-service-tier"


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


def _tier(value: Any) -> str | None:
    value = getattr(value, "value", value)  # an SDK enum such as ServiceTier.FLEX
    return value.lower() if isinstance(value, str) and value else None


def served_tier(response: Any) -> str | None:
    """The tier the response says served it: Google's header, else a ``service_tier`` field."""
    http = _get(response, "sdk_http_response")
    headers = _get(http, "headers") if http is not None else None
    if isinstance(headers, Mapping):
        for name, value in headers.items():
            if str(name).lower() == _TIER_HEADER:
                return _tier(value)
    return _tier(_get(response, "service_tier"))


def requested_tier(kwargs: Mapping[str, Any]) -> str | None:
    """The tier a call asked for: ``service_tier=`` or Google's ``config.service_tier``."""
    tier = kwargs.get("service_tier")
    config = kwargs.get("config")
    if tier is None and config is not None:
        tier = _get(config, "service_tier", "serviceTier")
    return _tier(tier)


def provider_of(usage: Mapping[str, Any]) -> str | None:
    """Which provider's usage shape this is."""
    keys = set(usage)
    if keys & {"cache_creation_input_tokens", "cache_read_input_tokens", "cache_creation"}:
        return "anthropic"
    if keys & {"prompt_token_count", "promptTokenCount", "candidates_token_count"}:
        return "google"
    if keys & {"total_input_tokens", "total_output_tokens"}:  # Gemini Interactions API
        return "google"
    if keys & {
        "prompt_tokens",
        "input_tokens_details",
        "completion_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
    }:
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
    requested: str | None = None,
) -> dict[str, Any] | None:
    """The log line for one response, or ``None`` when it carries no usage."""
    raw = _get(response, "usage", "usage_metadata", "usageMetadata")
    usage = _plain(raw)
    if not isinstance(usage, dict) or not usage:
        return None
    line = {
        "rebill_log": FORMAT,
        "ts": (when or datetime.now(timezone.utc)).isoformat().replace("+00:00", "Z"),
        "provider": provider or provider_of(usage),
        "model": _get(response, "model", "model_version", "modelVersion"),
        "id": _get(response, "id", "response_id", "responseId"),
        "session": session,
        "thread": thread,
        "service_tier": served_tier(response),
        "usage": usage,
    }
    if requested is not None:
        line["requested_service_tier"] = _tier(requested)
    return line


def _target(path: str | Path | None) -> Path:
    if path is not None:
        return Path(path).expanduser()
    if os.environ.get("REBILL_LOG"):
        return Path(os.environ["REBILL_LOG"]).expanduser()
    return default_dir() / f"{datetime.now().date().isoformat()}.jsonl"


def _write(line: dict[str, Any] | None, path: str | Path | None) -> None:
    if line is None:
        return
    target = _target(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, separators=(",", ":")) + "\n")


def record(
    response: Any,
    path: str | Path | None = None,
    session: str | None = None,
    thread: str = "main",
    provider: str | None = None,
    requested_tier: str | None = None,
) -> Any:
    """Append ``response``'s usage to the request log; returns ``response`` unchanged.

    ``requested_tier`` is the service tier the call asked for, if any.
    """
    _write(entry(response, session, thread, provider, requested=requested_tier), path)
    return response


class StreamUsage:
    """Collects one request's usage from the events or chunks of a streamed response."""

    def __init__(
        self,
        session: str | None = None,
        thread: str = "main",
        provider: str | None = None,
        requested: str | None = None,
    ) -> None:
        self._options = {
            "session": session,
            "thread": thread,
            "provider": provider,
            "requested": requested,
        }
        self.line: dict[str, Any] | None = None

    def feed(self, item: Any) -> None:
        kind = _get(item, "type")
        if kind == "message_start":  # Anthropic: input and cache counts up front
            self.line = entry(_get(item, "message"), **self._options)
        elif kind == "message_delta":  # Anthropic: running output (and late cache) counts
            delta = _plain(_get(item, "usage"))
            if self.line is not None and isinstance(delta, dict):
                self.line["usage"].update(delta)
        elif kind in _FINAL_EVENTS:  # OpenAI Responses: the whole response at the end
            self.line = entry(_get(item, "response"), **self._options) or self.line
        elif _get(item, "event_type") == "interaction.completed":  # Gemini Interactions
            self.line = entry(_get(item, "interaction"), **self._options) or self.line
        elif kind is None:  # Chat Completions or Google chunks: the last with usage wins
            self.line = entry(item, **self._options) or self.line


class _Stream:
    """A sync or async stream passed through as is, recorded once when it ends or closes."""

    def __init__(self, inner: Any, options: dict[str, Any]) -> None:
        self._inner = inner
        self._path = options["path"]
        self._usage = StreamUsage(
            options["session"], options["thread"], options["provider"], options.get("requested")
        )
        self._done = False

    def _finish(self) -> None:
        if not self._done:
            self._done = True
            _write(self._usage.line, self._path)

    def __iter__(self):
        try:
            for item in self._inner:
                self._usage.feed(item)
                yield item
        finally:
            self._finish()

    async def _aiter(self):
        try:
            async for item in self._inner:
                self._usage.feed(item)
                yield item
        finally:
            self._finish()

    def __aiter__(self):
        return self._aiter()

    def __enter__(self):
        if hasattr(self._inner, "__enter__"):
            self._inner.__enter__()
        return self

    def __exit__(self, *exc: Any) -> Any:
        try:
            return self._inner.__exit__(*exc) if hasattr(self._inner, "__exit__") else None
        finally:
            self._finish()

    async def __aenter__(self):
        if hasattr(self._inner, "__aenter__"):
            await self._inner.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> Any:
        try:
            if hasattr(self._inner, "__aexit__"):
                return await self._inner.__aexit__(*exc)
            return None
        finally:
            self._finish()

    def close(self) -> Any:
        try:
            closer = getattr(self._inner, "close", None)
            return closer() if callable(closer) else None
        finally:
            self._finish()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _handle(result: Any, streaming: bool, options: dict[str, Any]) -> Any:
    if streaming:
        return _Stream(result, options)
    line = entry(
        result,
        options["session"],
        options["thread"],
        options["provider"],
        requested=options.get("requested"),
    )
    _write(line, options["path"])
    return result


async def _awaited(pending: Any, streaming: bool, options: dict[str, Any]) -> Any:
    return _handle(await pending, streaming, options)


class _Recording:
    def __init__(self, inner: Any, options: dict[str, Any]) -> None:
        self._inner = inner
        self._options = options

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._inner, name)
        if name in _RECORDED and callable(value):
            streaming = name in _STREAMING

            def call(*args: Any, **kwargs: Any) -> Any:
                is_stream = streaming or kwargs.get("stream") is True
                options = {**self._options, "requested": requested_tier(kwargs)}
                result = value(*args, **kwargs)
                if inspect.isawaitable(result):  # an async client: record once it resolves
                    return _awaited(result, is_stream, options)
                return _handle(result, is_stream, options)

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
