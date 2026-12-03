"""Named what-if settings, turned into a policy chain in one fixed order.

The order matters and is the same everywhere: cap tool output (it changes how
fast a thread grows), then compact (it changes what each request carries), then
re-time the cache, then swap the model (pricing only).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any

from rebill.policies import SCOPES, CacheTTL, Chain, CompactAt, SwapModel, ToolOutputCap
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

    def __post_init__(self) -> None:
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
            (self.model, self.cache_ttl, self.cap_tool_output is not None, self.compact_at)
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
        return parts


@dataclass
class Built:
    """The policy for one set of settings, with handles on the parts that report back."""

    policy: Chain
    swap: SwapModel | None = None
    compact: CompactAt | None = None


def build(settings: Settings) -> Built:
    steps: list = []
    built = Built(Chain(()))
    if settings.cap_tool_output is not None:
        steps.append(ToolOutputCap(settings.cap_tool_output))
    if settings.compact_at:
        built.compact = CompactAt(settings.compact_at, summary_tokens=settings.summary_tokens)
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
    built.policy = Chain(tuple(steps))
    return built
