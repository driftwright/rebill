"""Counterfactual policies: rewrite recorded requests, then price them again.

A policy is a callable ``(session, turn) -> turn``. The simplest ones only change
how a request is billed (which model served it). Later policies change the
request itself (cache lifetime, compaction, tool-output caps) and need a model of
the prompt; those build on the same interface.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field, replace

from rebill.model import Session, Turn, Usage
from rebill.pricing import normalize_model

SCOPES = ("all", "main", "subagents")


def scale_usage(usage: Usage, factor: float) -> Usage:
    """The same request measured by a tokenizer that emits ``factor`` times as many tokens."""
    if factor == 1:
        return usage
    if factor <= 0:
        raise ValueError("token scale must be positive")
    return Usage(
        input=round(usage.input * factor),
        output=round(usage.output * factor),
        cache_read=round(usage.cache_read * factor),
        cache_writes={k: round(v * factor) for k, v in usage.cache_writes.items()},
        reasoning=round(usage.reasoning * factor),
    )


@dataclass(frozen=True)
class SwapModel:
    """Bill matching requests as if ``to`` had served them with the same tokens.

    ``match`` is a glob over the normalized original model id (``claude-opus-*``).
    ``scope`` limits the swap to the main thread or to subagents. ``token_scale``
    covers a tokenizer change: Anthropic documents that Claude 4.7 and later
    produce about 30% more tokens for the same text than earlier models.

    Held fixed: the number of requests, what each one contained and how much of
    it was cached. A different model would have behaved differently; this
    prices the work that was actually done.
    """

    to: str
    match: str | None = None
    scope: str = "all"
    token_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.scope not in SCOPES:
            raise ValueError(f"scope must be one of {', '.join(SCOPES)}")
        if self.token_scale <= 0:
            raise ValueError("token scale must be positive")

    def applies(self, turn: Turn) -> bool:
        if self.scope == "main" and turn.sidechain:
            return False
        if self.scope == "subagents" and not turn.sidechain:
            return False
        if self.match is None:
            return True
        return fnmatch.fnmatchcase(normalize_model(turn.model), normalize_model(self.match))

    def __call__(self, session: Session, turn: Turn) -> Turn:
        if not self.applies(turn):
            return turn
        return replace(
            turn,
            model=self.to,
            usage=scale_usage(turn.usage, self.token_scale),
            recorded_cost=None,
        )


@dataclass
class CacheTTL:
    """Replay each thread with a different prompt-cache lifetime (``"5m"``, ``"1h"``...).

    Longer lifetime: a request that missed only because the gap since the previous
    request outlived the old cache, and would fit inside the new one, reads back
    what the previous request had cached instead of writing it again. Shorter
    lifetime: a hit after a gap the new cache would not survive becomes a write.
    Either way every cache write is billed at the new lifetime's rate.

    Held fixed: request timing, contents and order. Requests that missed for other
    reasons (compaction, a changed prefix, a model switch) are left as they were.
    """

    ttl: str
    _plans: dict[str, dict[str, Turn]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        from rebill.timeline import TTL_SECONDS

        if self.ttl not in TTL_SECONDS:
            raise ValueError(f"cache ttl must be one of {', '.join(TTL_SECONDS)}")

    def _plan(self, session: Session) -> dict[str, Turn]:
        from rebill.timeline import TTL_SECONDS, threads

        limit = TTL_SECONDS[self.ttl]
        plan: dict[str, Turn] = {}
        for steps in threads(session).values():
            for step in steps:
                if step.ttl is None:
                    continue  # this thread never used a prompt cache we can re-time
                u = step.turn.usage
                read, write = u.cache_read, u.cache_write
                fits = step.gap is not None and step.gap <= limit
                if step.kind == "idle-rebuild" and fits:
                    recovered = min(write, max(step.prior_prefix - read, 0))
                    read, write = read + recovered, write - recovered
                elif step.kind == "hit" and step.gap is not None and not fits:
                    read, write = 0, write + read
                usage = Usage(
                    input=u.input,
                    output=u.output,
                    cache_read=read,
                    cache_writes={self.ttl: write},
                    reasoning=u.reasoning,
                )
                if usage != u:
                    plan[step.turn.id] = replace(step.turn, usage=usage, recorded_cost=None)
        return plan

    def __call__(self, session: Session, turn: Turn) -> Turn:
        key = f"{session.agent}:{session.id}"
        if key not in self._plans:
            self._plans[key] = self._plan(session)
        return self._plans[key].get(turn.id, turn)


@dataclass(frozen=True)
class Chain:
    """Apply several policies in order (for example a cache lifetime, then a model)."""

    policies: tuple

    def __call__(self, session: Session, turn: Turn) -> Turn:
        for policy in self.policies:
            turn = policy(session, turn)
        return turn
