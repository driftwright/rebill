"""Counterfactual policies: rewrite recorded requests, then price them again.

A policy is a callable ``(session, turn) -> turn``, or ``-> [turns]`` when it
adds requests (a compaction adds the summary request before the turn). The
simplest ones only change how a request is billed (which model served it). Later policies change the
request itself (cache lifetime, compaction, tool-output caps) and need a model of
the prompt; those build on the same interface.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import timedelta

from rebill.model import MODES, Session, Turn, Usage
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


@dataclass(frozen=True)
class ServeAs:
    """Bill requests as if served in another ``mode`` and/or ``geo``, same tokens.

    ``mode="standard"`` asks what fast mode cost; ``geo="global"`` what US-only
    inference cost. ``None`` leaves that part as recorded.

    Held fixed: the cache hits as recorded. Anthropic's cache is keyed by speed,
    so switching only some requests of a thread would also have broken its cache.
    """

    mode: str | None = None
    geo: str | None = None

    def __post_init__(self) -> None:
        if self.mode is not None and self.mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")

    def __call__(self, session: Session, turn: Turn) -> Turn:
        mode = turn.mode if self.mode is None else self.mode
        geo = turn.geo if self.geo is None else (None if self.geo == "global" else self.geo)
        if (mode, geo) == (turn.mode, turn.geo):
            return turn
        return replace(turn, mode=mode, geo=geo, recorded_cost=None)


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
    _plans: dict = field(default_factory=dict, repr=False)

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
        if turn.requests > 1:
            return turn  # a per-model total has no request order to replay
        return _planned(self._plans, session, self._plan).get(turn.id, turn)


@dataclass
class Chain:
    """Apply several policies in order (for example a cache lifetime, then a model).

    Each policy sees the session as the previous ones left it, so a policy that
    looks at a whole thread (cache timing, carried tool output) plans from the
    already-rewritten requests.
    """

    policies: tuple
    _sessions: dict = field(default_factory=dict, repr=False)

    def _rewrite(self, session: Session) -> dict[str, list[Turn]]:
        # origin[id] is the recorded request a (possibly added) request came from.
        origin = {t.id: t.id for t in session.turns}
        current = session
        for policy in self.policies:
            turns: list[Turn] = []
            for t in current.turns:
                for new in as_turns(policy(current, t)):
                    origin.setdefault(new.id, origin[t.id])
                    turns.append(new)
            current = Session(
                id=current.id,
                agent=current.agent,
                turns=turns,
                cwd=current.cwd,
                sources=current.sources,
            )
        out: dict[str, list[Turn]] = {}
        for t in current.turns:
            out.setdefault(origin[t.id], []).append(t)
        return out

    def __call__(self, session: Session, turn: Turn) -> Turn | list[Turn]:
        result = _planned(self._sessions, session, self._rewrite).get(turn.id, [turn])
        return result[0] if len(result) == 1 else result


def as_turns(result: Turn | Sequence[Turn]) -> Sequence[Turn]:
    """A policy's result as a sequence: one request, or several when it adds some."""
    return result if isinstance(result, (list, tuple)) else (result,)


def _planned(cache: dict, session: Session, build) -> dict[str, Turn]:
    """Per-session memo keyed by object identity; the session is kept alive with its plan."""
    entry = cache.get(id(session))
    if entry is None or entry[0] is not session:
        entry = cache[id(session)] = (session, build(session))
    return entry[1]


def _take(amount: int, buckets: list[int], order: tuple[int, ...]) -> int:
    """Remove up to ``amount`` tokens from ``buckets`` in ``order``; return what's left."""
    for i in order:
        cut = min(amount, buckets[i])
        buckets[i] -= cut
        amount -= cut
    return amount


@dataclass
class ToolOutputCap:
    """Replay each thread as if every tool result had been cut to ``cap`` tokens.

    A tool result enters the prompt as new (uncached) tokens in the request right
    after it, then rides along in every later request of the thread, usually as a
    cache read. Capping it removes the excess from that first request's new
    tokens and from every later request's cached prefix, until the thread is
    compacted (a rebuild whose prompt is much smaller than the one before).

    Held fixed: the requests themselves. A truncated result might have made the
    agent call another tool or read the file again; that cost is not modelled.
    Sizes are estimated from the transcript text and, when the session has
    enough tool-loop steps, corrected by :func:`rebill.sizing.calibrate` against
    its real prompt growth (``calibrate=False`` uses the raw estimate).
    ``size_quantile`` picks which quantile of the session's size ratios to use
    (the median by default; 0.25 and 0.75 bound a range).
    """

    cap: int
    compaction_drop: float = 0.6
    calibrate: bool = True
    size_quantile: float = 0.5
    _plans: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.cap < 0:
            raise ValueError("cap must not be negative")

    def _plan(self, session: Session) -> dict[str, Turn]:
        from rebill.sizing import calibrated
        from rebill.timeline import threads

        sized = calibrated(session, self.size_quantile)[0] if self.calibrate else session
        sizes = {t.id: t.tool_results for t in sized.turns}
        plan: dict[str, Turn] = {}
        for steps in threads(session).values():
            carried = 0
            for step in steps:
                turn, u = step.turn, step.turn.usage
                prev = step.previous
                if prev is not None and u.prompt < prev.usage.prompt * self.compaction_drop:
                    carried = 0  # compacted: earlier tool results are no longer in the prompt
                fresh = sum(max(size - self.cap, 0) for size in sizes[turn.id])
                if not carried and not fresh:
                    continue
                writes = u.cache_write
                buckets = [u.cache_read, writes, u.input]
                # Old content sits in the cached prefix; new content in this request's tail.
                left = _take(carried, buckets, (0, 1, 2))
                left += _take(fresh, buckets, (1, 2, 0))
                read, new_writes, inp = buckets
                ttl = max(u.cache_writes, key=lambda k: u.cache_writes[k]) if writes else "5m"
                usage = Usage(
                    input=inp,
                    output=u.output,
                    cache_read=read,
                    cache_writes=_rescale(u.cache_writes, new_writes, ttl),
                    reasoning=u.reasoning,
                )
                carried += fresh - left
                if usage != u:
                    plan[turn.id] = replace(turn, usage=usage, recorded_cost=None)
        return plan

    def __call__(self, session: Session, turn: Turn) -> Turn:
        if turn.requests > 1:
            return turn  # a per-model total has no request order to replay
        return _planned(self._plans, session, self._plan).get(turn.id, turn)


def _rescale(writes, total: int, default_ttl: str) -> dict[str, int]:
    """Shrink per-lifetime writes proportionally so they sum to ``total``."""
    current = sum(writes.values())
    if not current:
        return {default_ttl: total} if total else {}
    out = {k: v * total // current for k, v in writes.items()}
    biggest = max(out, key=lambda k: writes[k])
    out[biggest] += total - sum(out.values())
    return out


@dataclass
class CompactAt:
    """Replay each thread with a compaction whenever its prompt would pass ``threshold``.

    When a request's prompt (after any earlier simulated compaction) would exceed
    the threshold, a summary request is added just before it: it re-sends the
    conversation so far (read from the cache when the cache is still warm, as
    uncached input when it isn't) plus an instruction, and writes a summary of
    ``summary_tokens``. The request itself then starts over from the thread's
    opening prompt (system prompt, tools, first message) plus the summary plus
    whatever was new in it, so its whole prompt except that opening part is a
    cache write. Every later request carries the smaller history forward.

    Held fixed: the requests that happened. After a real compaction an agent
    often re-reads files the summary dropped; that cost is not modelled. Only
    compacting *earlier* than the agent did can be replayed: a compaction that
    really happened (the prompt shrank sharply) is kept.
    """

    threshold: int
    summary_tokens: int = 4_000
    instruction_tokens: int = 500
    compaction_drop: float = 0.6
    compactions: int = 0
    _plans: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.threshold <= self.summary_tokens:
            raise ValueError("compaction threshold must be larger than the summary")

    def _plan(self, session: Session) -> dict[str, list[Turn]]:
        from rebill.timeline import threads

        plan: dict[str, list[Turn]] = {}
        for steps in threads(session).values():
            opening = min(steps[0].turn.usage.prompt, self.threshold // 2)
            removed = 0  # tokens of history the replayed thread no longer carries
            prev_sim = 0  # the replayed prompt of the previous request
            for step in steps:
                turn, u, prev = step.turn, step.turn.usage, step.previous
                if prev is not None and u.prompt < prev.usage.prompt * self.compaction_drop:
                    removed = 0  # the agent compacted here itself
                ttl = step.ttl  # this request's cache lifetime, or the thread's so far
                if prev is None or u.prompt - removed <= self.threshold:
                    usage = _shrink(u, removed, ttl)
                    if usage != u:
                        plan[turn.id] = [replace(turn, usage=usage, recorded_cost=None)]
                    prev_sim = usage.prompt
                    continue
                warm = step.kind not in ("idle-rebuild", "model-switch")
                visible = max(prev.usage.output - prev.usage.reasoning, 0)
                summary = replace(
                    turn,
                    id=f"{turn.id}#compact",
                    usage=Usage(
                        input=visible + self.instruction_tokens + (0 if warm else prev_sim),
                        cache_read=prev_sim if warm else 0,
                        output=self.summary_tokens,
                    ),
                    timestamp=turn.timestamp - timedelta(milliseconds=1)
                    if turn.timestamp
                    else None,
                    recorded_cost=None,
                    tool_results=(),
                )
                tail = max(u.prompt - prev.usage.prompt, 0)
                new_prompt = min(opening + self.summary_tokens + tail, u.prompt - removed)
                read = min(opening, new_prompt) if warm else 0
                inp = min(u.input, new_prompt - read)
                rest = new_prompt - read - inp
                usage = Usage(
                    input=inp if ttl else inp + rest,
                    output=u.output,
                    cache_read=read,
                    cache_writes={ttl: rest} if ttl else {},
                    reasoning=u.reasoning,
                )
                plan[turn.id] = [summary, replace(turn, usage=usage, recorded_cost=None)]
                removed = u.prompt - new_prompt
                prev_sim = new_prompt
                self.compactions += 1
        return plan

    def __call__(self, session: Session, turn: Turn) -> Turn | list[Turn]:
        if turn.requests > 1:
            return turn  # a per-model total has no request order to replay
        result = _planned(self._plans, session, self._plan).get(turn.id)
        if result is None:
            return turn
        return result[0] if len(result) == 1 else result


def _shrink(u: Usage, amount: int, ttl: str | None) -> Usage:
    """``u`` with ``amount`` tokens of old history removed: cached prefix first."""
    if amount <= 0:
        return u
    buckets = [u.cache_read, u.cache_write, u.input]
    _take(amount, buckets, (0, 1, 2))
    read, writes, inp = buckets
    return Usage(
        input=inp,
        output=u.output,
        cache_read=read,
        cache_writes=_rescale(u.cache_writes, writes, ttl or "5m"),
        reasoning=u.reasoning,
    )
