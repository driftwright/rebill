"""Named what-if settings, turned into a policy chain in one fixed order.

The order matters and is the same everywhere: cap tool output (it changes how
fast a thread grows), then compact (it changes what each request carries), then
re-time the cache, then swap the model, then the serving mode and geo (both
pricing only).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any

from rebill.model import MODES
from rebill.policies import (
    SCOPES,
    CacheTTL,
    Chain,
    CompactAt,
    ServeAs,
    SwapModel,
    ToolOutputCap,
)
from rebill.timeline import TTL_SECONDS


def parse_tokens(value: Any) -> int:
    """``150000``, ``"150k"`` or ``"1.5m"`` as a token count."""
    if isinstance(value, bool):
        raise ValueError(f"not a token count: {value!r}")
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        raw = str(value).strip().lower().replace("_", "").replace(",", "")
        scale = {"k": 1_000, "m": 1_000_000}.get(raw[-1:], 1)
        try:
            number = float(raw[:-1] if scale != 1 else raw) * scale
        except ValueError:
            raise ValueError(f"not a token count: {value!r}") from None
    if number < 0:
        raise ValueError("token counts can't be negative")
    return int(number)


@dataclass(frozen=True)
class Settings:
    """Everything a what-if can change. ``None`` means "as recorded"."""

    model: str | None = None
    only_model: str | None = None
    scope: str = "all"
    token_scale: float = 1.0
    cache_ttl: str | None = None
    cap_tool_output: int | None = None
    compact_at: int | None = None
    summary_tokens: int = 4_000
    mode: str | None = None
    geo: str | None = None

    def __post_init__(self) -> None:
        if self.mode is not None and self.mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        if self.geo is not None:
            object.__setattr__(self, "geo", self.geo.strip().lower())
        if self.scope not in SCOPES:
            raise ValueError(f"scope must be one of {', '.join(SCOPES)}")
        if self.cache_ttl is not None and self.cache_ttl not in TTL_SECONDS:
            raise ValueError(f"cache_ttl must be one of {', '.join(TTL_SECONDS)}")
        if self.compact_at is not None and self.compact_at <= self.summary_tokens:
            raise ValueError("compact_at must be larger than summary_tokens")
        if self.token_scale <= 0:
            raise ValueError("token_scale must be positive")

    @property
    def empty(self) -> bool:
        return not any(
            (
                self.model,
                self.cache_ttl,
                self.cap_tool_output is not None,
                self.compact_at,
                self.mode,
                self.geo,
            )
        )

    @classmethod
    def names(cls) -> list[str]:
        return [f.name for f in fields(cls)]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], base: Settings | None = None) -> Settings:
        """Settings from a TOML table or ``key=value`` pairs; dashes and underscores both work."""
        values: dict[str, Any] = {}
        for key, value in raw.items():
            name = key.replace("-", "_")
            if name not in cls.names():
                raise ValueError(f"unknown setting {key!r}; known: {', '.join(cls.names())}")
            if name in ("cap_tool_output", "compact_at", "summary_tokens"):
                value = parse_tokens(value)
            elif name == "token_scale":
                value = float(value)
            elif value is not None:
                value = str(value)
            values[name] = value
        return replace(base or cls(), **values)

    def describe(self, include_model: bool = True) -> list[str]:
        parts = []
        if self.cap_tool_output is not None:
            parts.append(f"tool results capped at {self.cap_tool_output:,} tokens")
        if self.compact_at:
            parts.append(f"compaction at {self.compact_at:,} prompt tokens")
        if self.cache_ttl:
            parts.append(f"a {self.cache_ttl} prompt cache")
        if self.model and include_model:
            scale = f" with tokens x{self.token_scale:g}" if self.token_scale != 1 else ""
            where = "" if self.scope == "all" else f" ({self.scope})"
            only = f" for {self.only_model}" if self.only_model else ""
            parts.append(f"{self.model}{only}{where}{scale}")
        if self.mode:
            parts.append(f"{self.mode} mode")
        if self.geo:
            parts.append("global routing" if self.geo == "global" else f"{self.geo} inference")
        return parts


@dataclass
class Built:
    """The policy for one set of settings, with handles on the parts that report back."""

    policy: Chain
    swap: SwapModel | None = None
    compact: CompactAt | None = None


# Where a what-if rests on an estimate, the range runs it at both ends of it.
SIZE_QUANTILES = {"mid": 0.5, "low": 0.25, "high": 0.75}
SUMMARY_SCALES = {"mid": 1.0, "low": 0.5, "high": 2.0}


def summary_bounds(settings: Settings) -> tuple[int, int]:
    """The summary sizes a compaction range covers: half to double, below the threshold."""
    assert settings.compact_at
    low = max(round(settings.summary_tokens * SUMMARY_SCALES["low"]), 1)
    high = round(settings.summary_tokens * SUMMARY_SCALES["high"])
    return low, min(high, settings.compact_at - 1)


def estimates(settings: Settings) -> list[str]:
    """The estimates a what-if rests on, in words; empty when it is exact arithmetic."""
    found = []
    if settings.cap_tool_output is not None:
        found.append("tool-output sizes from the 25th to the 75th percentile of each calibration")
    if settings.compact_at:
        low, high = summary_bounds(settings)
        found.append(f"summaries of {low:,} to {high:,} tokens")
    return found


def build(settings: Settings, end: str = "mid") -> Built:
    """The policy for ``settings``; ``end`` ("low"/"high") runs its estimates at one end."""
    if end not in SIZE_QUANTILES:
        raise ValueError(f"end must be one of {', '.join(SIZE_QUANTILES)}")
    steps: list = []
    built = Built(Chain(()))
    if settings.cap_tool_output is not None:
        steps.append(ToolOutputCap(settings.cap_tool_output, size_quantile=SIZE_QUANTILES[end]))
    if settings.compact_at:
        summary = settings.summary_tokens
        if end != "mid":
            summary = summary_bounds(settings)[0 if end == "low" else 1]
        built.compact = CompactAt(settings.compact_at, summary_tokens=summary)
        steps.append(built.compact)
    if settings.cache_ttl:
        steps.append(CacheTTL(settings.cache_ttl))
    if settings.model:
        built.swap = SwapModel(
            to=settings.model,
            match=settings.only_model,
            scope=settings.scope,
            token_scale=settings.token_scale,
        )
        steps.append(built.swap)
    if settings.mode or settings.geo:
        steps.append(ServeAs(settings.mode, settings.geo))
    built.policy = Chain(tuple(steps))
    return built


def cost_range(sessions, book, settings: Settings) -> tuple[float, float] | None:
    """Lowest and highest total cost across the ends of the what-if's estimates.

    ``None`` when nothing in it is estimated. The point estimate (``end="mid"``)
    is included, so the range always contains it.
    """
    from rebill.bill import bill

    if not estimates(settings):
        return None
    sessions = list(sessions)
    totals = [
        bill(sessions, book, group="total", reprice=build(settings, end).policy)[1].cost.total
        for end in SIZE_QUANTILES
    ]
    return min(totals), max(totals)


@dataclass(frozen=True)
class Scenario:
    name: str
    settings: Settings


def _load_toml(path: str) -> dict[str, Any]:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib  # type: ignore[no-redef]
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def load_file(path: str) -> tuple[Settings, list[Scenario]]:
    """Read a policy file: an optional ``[base]`` table and ``[scenario.NAME]`` tables.

    ::

        [base]
        cache_ttl = "1h"

        [scenario.sonnet-main]
        model = "claude-sonnet-4-6"
        scope = "main"

        [scenario.tight]
        compact_at = "60k"
        cap_tool_output = "4k"

    Every scenario starts from ``[base]``.
    """
    doc = _load_toml(path)
    unknown = set(doc) - {"base", "scenario"}
    if unknown:
        raise ValueError(f"{path}: unknown table(s) {', '.join(sorted(unknown))}")
    base = Settings.from_mapping(doc.get("base", {}))
    scenarios = []
    for name, table in doc.get("scenario", {}).items():
        if not isinstance(table, dict):
            raise ValueError(f"{path}: scenario {name!r} must be a table")
        try:
            scenarios.append(Scenario(name, Settings.from_mapping(table, base)))
        except ValueError as exc:
            raise ValueError(f"{path}: scenario {name!r}: {exc}") from None
    return base, scenarios


def parse_sweep(spec: str) -> tuple[str, list[str]]:
    """``"compact-at=60k,100k"`` -> ``("compact-at", ["60k", "100k"])``."""
    key, sep, values = spec.partition("=")
    items = [v.strip() for v in values.split(",") if v.strip()]
    if not sep or not key.strip() or not items:
        raise ValueError(f"sweep must look like KEY=V1,V2,...; got {spec!r}")
    return key.strip(), items


def expand(
    base: Settings, scenarios: list[Scenario], sweeps: list[tuple[str, list[str]]]
) -> list[Scenario]:
    """Each scenario (or ``base`` alone) crossed with every combination of sweep values."""
    if not sweeps:
        return list(scenarios)
    out = list(scenarios) or [Scenario("base", base)]
    for key, values in sweeps:
        out = [
            Scenario(
                f"{s.name} {key}={v}" if s.name != "base" else f"{key}={v}",
                Settings.from_mapping({key: v}, s.settings),
            )
            for s in out
            for v in values
        ]
    return out
