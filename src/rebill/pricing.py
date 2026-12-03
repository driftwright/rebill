"""Dated, tiered list prices and the arithmetic that turns usage into dollars.

A price table maps model ids to *periods* (a price that applies from a date on)
and each period to *tiers* (a price that applies when a request's prompt is
larger than a threshold, e.g. Anthropic's 200k long-context rate or OpenAI's
272k one). A tier is chosen per request, from that request's whole prompt,
including cache reads and writes, which is how both providers bill it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import Any

from rebill.model import Usage

PER = 1_000_000


@dataclass(frozen=True)
class Rates:
    """USD per million tokens for each billed bucket."""

    input: float
    output: float
    cache_read: float
    cache_write: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "cache_write", MappingProxyType(dict(self.cache_write)))


@dataclass(frozen=True)
class Tier:
    above: int
    rates: Rates


@dataclass(frozen=True)
class Period:
    start: date | None
    tiers: tuple[Tier, ...]

    def tier_for(self, prompt_tokens: int) -> Tier:
        chosen = self.tiers[0]
        for tier in self.tiers:
            if prompt_tokens > tier.above >= chosen.above:
                chosen = tier
        return chosen


@dataclass(frozen=True)
class ModelPrice:
    key: str
    provider: str | None
    periods: tuple[Period, ...]
    source: str | None = None

    def period_at(self, when: datetime | date | None) -> Period:
        """The period in force at ``when``; the latest one when ``when`` is unknown."""
        ordered = sorted(self.periods, key=lambda p: p.start or date.min)
        if when is None:
            return ordered[-1]
        day = when.date() if isinstance(when, datetime) else when
        current = ordered[0]
        for period in ordered:
            if period.start is None or period.start <= day:
                current = period
        return current


@dataclass(frozen=True)
class Cost:
    """Dollar cost of one usage record, split by bucket."""

    input: float = 0.0
    output: float = 0.0
    cache_read: float = 0.0
    cache_write: float = 0.0
    notes: tuple[str, ...] = ()

    @property
    def total(self) -> float:
        return self.input + self.output + self.cache_read + self.cache_write

    def __add__(self, other: Cost) -> Cost:
        if not isinstance(other, Cost):
            return NotImplemented
        return Cost(
            input=self.input + other.input,
            output=self.output + other.output,
            cache_read=self.cache_read + other.cache_read,
            cache_write=self.cache_write + other.cache_write,
            notes=tuple(dict.fromkeys(self.notes + other.notes)),
        )


_PREFIX = re.compile(r"^(?:(?:us|eu|apac|global)\.)?(?:anthropic|openai)[./]")
_DATE_SUFFIX = re.compile(r"(?:-\d{8}|-\d{4}-\d{2}-\d{2}|@\d{8})$")
_VERSION_SUFFIX = re.compile(r"-v\d+(?::\d+)?$")
_BRACKET_SUFFIX = re.compile(r"\[[^\]]*\]$")


def normalize_model(model: str) -> str:
    """Reduce a provider, cloud or dated model id to the key a price table uses.

    ``us.anthropic.claude-sonnet-4-5-20250929-v1:0``, ``anthropic/claude-sonnet-4.5``
    and ``claude-sonnet-4-5@20250929`` all become ``claude-sonnet-4-5``. Dots are
    turned into dashes so ``gpt-5.1`` and ``gpt-5-1`` compare equal.
    """
    key = model.strip().lower()
    key = _BRACKET_SUFFIX.sub("", key)
    key = _PREFIX.sub("", key)
    key = _VERSION_SUFFIX.sub("", key)
    key = _DATE_SUFFIX.sub("", key)
    return key.replace(".", "-")


def _rates(raw: Mapping[str, Any]) -> Rates:
    return Rates(
        input=float(raw["input"]),
        output=float(raw["output"]),
        cache_read=float(raw.get("cache_read", raw["input"])),
        cache_write={k: float(v) for k, v in raw.get("cache_write", {}).items()},
    )


def _model(key: str, raw: Mapping[str, Any]) -> ModelPrice:
    periods = []
    for p in raw["periods"]:
        start = date.fromisoformat(p["from"]) if p.get("from") else None
        tiers = tuple(
            sorted(
                (Tier(int(t.get("above", 0)), _rates(t)) for t in p["tiers"]),
                key=lambda t: t.above,
            )
        )
        if not tiers:
            raise ValueError(f"{key}: a price period needs at least one tier")
        periods.append(Period(start, tiers))
    if not periods:
        raise ValueError(f"{key}: no price periods")
    return ModelPrice(key, raw.get("provider"), tuple(periods), raw.get("source"))


class PriceBook:
    """A set of model prices plus aliases (``gpt-5-codex`` is priced as ``gpt-5``)."""

    def __init__(
        self,
        models: Mapping[str, ModelPrice],
        aliases: Mapping[str, str] | None = None,
        as_of: str | None = None,
    ) -> None:
        self._models = {normalize_model(k): v for k, v in models.items()}
        self._aliases = {normalize_model(k): normalize_model(v) for k, v in (aliases or {}).items()}
        self.as_of = as_of

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> PriceBook:
        if doc.get("schema", 1) != 1:
            raise ValueError(f"unsupported price table schema {doc.get('schema')!r}")
        models = {k: _model(k, v) for k, v in doc.get("models", {}).items()}
        return cls(models, doc.get("aliases"), doc.get("as_of"))

    @classmethod
    def load(cls, path: str | Path) -> PriceBook:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def default(cls) -> PriceBook:
        text = resources.files("rebill").joinpath("data/prices.json").read_text("utf-8")
        return cls.from_dict(json.loads(text))

    def merged(self, override: PriceBook) -> PriceBook:
        """A new book where ``override``'s models and aliases win."""
        book = PriceBook({}, as_of=override.as_of or self.as_of)
        book._models = {**self._models, **override._models}
        book._aliases = {**self._aliases, **override._aliases}
        return book

    def __contains__(self, model: str) -> bool:
        return self.lookup(model) is not None

    def __len__(self) -> int:
        return len(self._models)

    def lookup(self, model: str) -> ModelPrice | None:
        key = normalize_model(model)
        seen = set()
        while key in self._aliases and key not in seen:
            seen.add(key)
            key = self._aliases[key]
        return self._models.get(key)

    def cost(self, usage: Usage, model: str, when: datetime | date | None = None) -> Cost | None:
        """Price one request; ``None`` when the model isn't in the book."""
        price = self.lookup(model)
        if price is None:
            return None
        return price_usage(usage, price.period_at(when).tier_for(usage.prompt).rates)


def price_usage(usage: Usage, rates: Rates) -> Cost:
    notes: list[str] = []
    write_cost = 0.0
    for ttl, tokens in usage.cache_writes.items():
        rate = rates.cache_write.get(ttl)
        if rate is None:
            fallback = "5m" if "5m" in rates.cache_write else None
            rate = rates.cache_write[fallback] if fallback else rates.input
            notes.append(f"no {ttl} cache-write rate; priced at {fallback or 'input'} rate")
        write_cost += tokens * rate
    return Cost(
        input=usage.input * rates.input / PER,
        output=usage.output * rates.output / PER,
        cache_read=usage.cache_read * rates.cache_read / PER,
        cache_write=write_cost / PER,
        notes=tuple(notes),
    )
