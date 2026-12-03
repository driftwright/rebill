"""Dated, tiered list prices and the arithmetic that turns usage into dollars.

A price table maps model ids to *periods* (a price that applies from a date on)
and each period to *tiers* (a price that applies when a request's prompt is
larger than a threshold, e.g. Anthropic's 200k long-context rate or OpenAI's
272k one). A tier is chosen per request, from that request's whole prompt,
including cache reads and writes, which is how both providers bill it.

A request can also be served in a *mode* other than standard: ``batch``,
``flex``, ``fast`` or ``ultrafast``. A period may list its own tiers for a mode
(fast mode is priced per model); otherwise the book's per-provider mode scale
applies (Anthropic and OpenAI batch and flex are half price on every bucket;
Gemini lists batch and flex per model). Where inference ran
(``geo``) can add a per-provider multiplier on top, such as Anthropic's 1.1x for
US-only inference.

A model can also have a ``schedule``: peak hours on weekdays, in UTC, with
listed public holidays. The standard tiers hold the peak prices and an
``off-peak`` mode holds the lower ones; each request is priced by its timestamp
(DeepSeek bills this way).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, time, timezone
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import Any

from rebill.model import STANDARD, Turn, Usage

PER = 1_000_000
# Values that mean "default routing" wherever a provider reports one.
GLOBAL_GEOS = frozenset({"", "global", "not_available"})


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


def _tier_for(tiers: tuple[Tier, ...], prompt_tokens: int) -> Tier:
    chosen = tiers[0]
    for tier in tiers:
        if prompt_tokens > tier.above >= chosen.above:
            chosen = tier
    return chosen


@dataclass(frozen=True)
class Period:
    start: date | None
    tiers: tuple[Tier, ...]
    modes: Mapping[str, tuple[Tier, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "modes", MappingProxyType(dict(self.modes)))

    def tier_for(self, prompt_tokens: int, mode: str = STANDARD) -> Tier:
        """The tier for a prompt of this size; ``mode`` must be one this period lists."""
        tiers = self.tiers if mode == STANDARD else self.modes[mode]
        return _tier_for(tiers, prompt_tokens)


@dataclass(frozen=True)
class PeakSchedule:
    """When a provider charges its peak rate, in UTC.

    DeepSeek bills half price outside peak hours. Peak hours are windows on
    Monday to Friday; other hours, weekends and listed public holidays are
    off-peak.
    """

    weekdays: frozenset[int]
    windows: tuple[tuple[time, time], ...]
    holidays: frozenset[date]
    holidays_until: date | None
    off_peak_mode: str

    def is_peak(self, when: datetime) -> bool:
        utc = (
            when.replace(tzinfo=timezone.utc)
            if when.tzinfo is None
            else when.astimezone(timezone.utc)
        )
        if utc.weekday() not in self.weekdays or utc.date() in self.holidays:
            return False
        clock = utc.time()
        return any(start <= clock < end for start, end in self.windows)

    def holidays_unknown(self, when: datetime) -> bool:
        """True when ``when`` is after the listed holidays, so a holiday could be missed."""
        return self.holidays_until is not None and when.date() > self.holidays_until


@dataclass(frozen=True)
class ModelPrice:
    key: str
    provider: str | None
    periods: tuple[Period, ...]
    source: str | None = None
    schedule: PeakSchedule | None = None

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

    def scaled(self, factor: float, *notes: str) -> Cost:
        return Cost(
            input=self.input * factor,
            output=self.output * factor,
            cache_read=self.cache_read * factor,
            cache_write=self.cache_write * factor,
            notes=tuple(dict.fromkeys(self.notes + notes)),
        )


_PREFIX = re.compile(
    r"^(?:(?:us|eu|apac|global)\.)?(?:anthropic|openai|google|deepseek|zai|models)[./]"
)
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


def _tiers(key: str, raw: Any) -> tuple[Tier, ...]:
    tiers = tuple(
        sorted((Tier(int(t.get("above", 0)), _rates(t)) for t in raw), key=lambda t: t.above)
    )
    if not tiers:
        raise ValueError(f"{key}: a price period needs at least one tier")
    return tiers


def _model(key: str, raw: Mapping[str, Any]) -> ModelPrice:
    periods = []
    for p in raw["periods"]:
        start = date.fromisoformat(p["from"]) if p.get("from") else None
        modes = {m: _tiers(f"{key} {m}", t) for m, t in p.get("modes", {}).items()}
        if STANDARD in modes:
            raise ValueError(f"{key}: standard prices go in tiers, not modes")
        periods.append(Period(start, _tiers(key, p["tiers"]), modes))
    if not periods:
        raise ValueError(f"{key}: no price periods")
    schedule = _schedule(key, raw["schedule"]) if raw.get("schedule") else None
    return ModelPrice(key, raw.get("provider"), tuple(periods), raw.get("source"), schedule)


_DAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}


def _schedule(key: str, raw: Mapping[str, Any]) -> PeakSchedule:
    if str(raw.get("timezone", "UTC")).upper() != "UTC":
        raise ValueError(f"{key}: schedules are in UTC")
    days = raw.get("peak_weekdays", ["mon", "tue", "wed", "thu", "fri"])
    return PeakSchedule(
        weekdays=frozenset(_DAYS[str(d)[:3].lower()] for d in days),
        windows=tuple(
            (time.fromisoformat(a), time.fromisoformat(b)) for a, b in raw.get("peak_hours", [])
        ),
        holidays=frozenset(date.fromisoformat(d) for d in raw.get("holidays", [])),
        holidays_until=date.fromisoformat(raw["holidays_until"])
        if raw.get("holidays_until")
        else None,
        off_peak_mode=str(raw.get("off_peak_mode", "off-peak")),
    )


Scales = Mapping[str, Mapping[str, float]]


def _scales(raw: Scales | None) -> dict[str, dict[str, float]]:
    return {p: {k: float(v) for k, v in m.items()} for p, m in (raw or {}).items()}


class PriceBook:
    """A set of model prices plus aliases (``gpt-5-codex`` is priced as ``gpt-5``).

    ``mode_scales`` and ``geo_scales`` map a provider to multipliers on its
    standard prices: ``{"anthropic": {"batch": 0.5}}``, ``{"anthropic": {"us": 1.1}}``.
    """

    def __init__(
        self,
        models: Mapping[str, ModelPrice],
        aliases: Mapping[str, str] | None = None,
        as_of: str | None = None,
        mode_scales: Scales | None = None,
        geo_scales: Scales | None = None,
    ) -> None:
        self._models = {normalize_model(k): v for k, v in models.items()}
        self._aliases = {normalize_model(k): normalize_model(v) for k, v in (aliases or {}).items()}
        self.as_of = as_of
        self._mode_scales = _scales(mode_scales)
        self._geo_scales = _scales(geo_scales)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> PriceBook:
        if doc.get("schema", 1) != 1:
            raise ValueError(f"unsupported price table schema {doc.get('schema')!r}")
        models = {k: _model(k, v) for k, v in doc.get("models", {}).items()}
        return cls(
            models,
            doc.get("aliases"),
            doc.get("as_of"),
            doc.get("mode_scales"),
            doc.get("geo_scales"),
        )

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
        for mine, theirs, name in (
            (self._mode_scales, override._mode_scales, "_mode_scales"),
            (self._geo_scales, override._geo_scales, "_geo_scales"),
        ):
            merged = {p: dict(m) for p, m in mine.items()}
            for provider, scales in theirs.items():
                merged.setdefault(provider, {}).update(scales)
            setattr(book, name, merged)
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

    def cost(
        self,
        usage: Usage,
        model: str,
        when: datetime | date | None = None,
        mode: str = STANDARD,
        geo: str | None = None,
        requests: int = 1,
    ) -> Cost | None:
        """Price one request (or ``requests`` summed ones); ``None`` for an unknown model.

        A mode or geo the book has no price for is priced at standard, global
        rates, with a note saying so, rather than guessed.
        """
        price = self.lookup(model)
        if price is None:
            return None
        period = price.period_at(when)
        provider = price.provider or ""
        factor = 1.0
        notes: list[str] = []
        listed = mode if mode == STANDARD or mode in period.modes else None
        schedule = price.schedule
        if mode == STANDARD and schedule is not None and schedule.off_peak_mode in period.modes:
            if not isinstance(when, datetime):
                notes.append(f"no request time; {price.key} priced at peak")
            elif not schedule.is_peak(when):
                listed = schedule.off_peak_mode
            elif schedule.holidays_unknown(when):
                notes.append(
                    f"{price.key}: public-holiday list ends {schedule.holidays_until};"
                    " priced at peak"
                )
        if listed is None:
            scale = self._mode_scales.get(provider, {}).get(mode)
            if scale is None:
                notes.append(f"no {mode} price for {price.key}; priced at standard")
            else:
                factor *= scale
        if geo is not None and geo.lower() not in GLOBAL_GEOS:
            scale = self._geo_scales.get(provider, {}).get(geo.lower())
            if scale is None:
                notes.append(f"no {geo} inference price for {price.key}; priced at global")
            else:
                factor *= scale
        prompt = usage.prompt // max(requests, 1)
        cost = price_usage(usage, period.tier_for(prompt, listed or STANDARD).rates)
        return cost.scaled(factor, *notes) if factor != 1.0 or notes else cost

    def price(self, turn: Turn) -> Cost | None:
        """Price a request as it was served: its model, date, mode and geo."""
        return self.cost(turn.usage, turn.model, turn.timestamp, turn.mode, turn.geo, turn.requests)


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
