"""Counterfactual policies: rewrite recorded requests, then price them again.

A policy is a callable ``(session, turn) -> turn``. The simplest ones only change
how a request is billed (which model served it). Later policies change the
request itself (cache lifetime, compaction, tool-output caps) and need a model of
the prompt; those build on the same interface.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, replace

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
