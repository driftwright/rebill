"""Calibrate estimated tool-output sizes against the prompt sizes a session really had.

Tool-output sizes come from transcript text at four characters per token, which
is off by a model- and content-dependent factor (code, JSON and non-English text
tokenize differently). The transcript also records each request's real prompt
size, and in a tool loop the prompt grows by roughly the previous response plus
the tool output that came back. So for each such step

    real tool tokens ~= prompt[i] - prompt[i-1] - visible output[i-1]

and the median of ``real / estimated`` over a session's steps gives a per-session
correction factor. Other quantiles of the same ratios (the 25th and 75th
percentile) bound it, for what-ifs that report a range.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from rebill.model import Session
from rebill.timeline import threads

MIN_ESTIMATE = 50  # steps whose tool output is tinier than this are mostly noise
MIN_SAMPLES = 3
BOUNDS = (0.25, 4.0)


@dataclass(frozen=True)
class SizeCalibration:
    """Real tokens per estimated token of tool output, for one session."""

    factor: float = 1.0
    samples: int = 0

    @property
    def calibrated(self) -> bool:
        return self.samples >= MIN_SAMPLES


def ratios(session: Session) -> list[float]:
    """``real / estimated`` for each step where a tool result is the main prompt growth."""
    out: list[float] = []
    for steps in threads(session).values():
        for step in steps:
            prev = step.previous
            estimate = sum(step.turn.tool_results)
            if prev is None or step.kind == "model-switch" or estimate < MIN_ESTIMATE:
                continue
            growth = (
                step.turn.usage.prompt
                - prev.usage.prompt
                - max(prev.usage.output - prev.usage.reasoning, 0)
            )
            if growth <= 0:
                continue  # compaction or an edited prefix; this step says nothing about sizes
            out.append(growth / estimate)
    return out


def quantile(values: list[float], q: float) -> float:
    """Linear-interpolated quantile; ``q=0.5`` is the median."""
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def calibrate(session: Session, q: float = 0.5) -> SizeCalibration:
    """The session's correction factor: the ``q`` quantile of its ratios (median by default)."""
    if not 0 <= q <= 1:
        raise ValueError("quantile must be between 0 and 1")
    found = ratios(session)
    if len(found) < MIN_SAMPLES:
        return SizeCalibration(1.0, len(found))
    low, high = BOUNDS
    return SizeCalibration(min(max(quantile(found, q), low), high), len(found))


def calibrated(session: Session, q: float = 0.5) -> tuple[Session, SizeCalibration]:
    """``session`` with every tool-result size scaled by its calibration factor."""
    cal = calibrate(session, q)
    if not cal.calibrated or cal.factor == 1.0:
        return session, cal
    turns = [
        replace(t, tool_results=tuple(round(n * cal.factor) for n in t.tool_results))
        if t.tool_results
        else t
        for t in session.turns
    ]
    return replace(session, turns=turns), cal
