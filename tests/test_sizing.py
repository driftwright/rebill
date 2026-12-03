from datetime import datetime, timedelta, timezone

import pytest

from rebill import Session, Turn, Usage
from rebill.policies import ToolOutputCap
from rebill.sizing import calibrate, calibrated, ratios

T0 = datetime(2026, 11, 30, 9, tzinfo=timezone.utc)


def loop(factor, steps=5, est=1_000, out=100, model="claude-sonnet-4-6"):
    """A tool loop whose prompt grows by the previous output plus factor * estimate."""
    turns, prompt = [], 10_000
    for i in range(steps):
        results = (est,) if i else ()
        if i:
            prompt += out + round(factor * est)
        turns.append(
            Turn(
                f"t{i}",
                model,
                Usage(input=10, cache_read=prompt - 10, output=out),
                T0 + timedelta(seconds=10 * i),
                provider="anthropic",
                tool_results=results,
            )
        )
    return Session("s", "claude-code", turns=turns)


def test_factor_is_recovered_from_prompt_growth():
    cal = calibrate(loop(1.25))
    assert cal.calibrated and cal.samples == 4
    assert cal.factor == pytest.approx(1.25)
    scaled, _ = calibrated(loop(1.25))
    assert scaled.turns[1].tool_results == (1_250,)


def test_too_few_steps_or_tiny_results_leave_the_estimate_alone():
    assert calibrate(loop(2.0, steps=3)).factor == 1.0
    assert not calibrate(loop(2.0, est=10)).calibrated
    s = loop(1.0)
    assert calibrated(s)[0] is s


def test_shrinking_prompts_and_model_switches_are_ignored():
    s = loop(1.5)
    compacted = Turn(
        "c",
        "claude-sonnet-4-6",
        Usage(input=500),
        T0 + timedelta(minutes=5),
        provider="anthropic",
        tool_results=(2_000,),
    )
    switched = Turn(
        "m",
        "claude-opus-4-5",
        Usage(input=90_000),
        T0 + timedelta(minutes=6),
        provider="anthropic",
        tool_results=(2_000,),
    )
    s.turns += [compacted, switched]
    assert ratios(s) == pytest.approx([1.5] * 4)


def test_factor_is_clamped():
    assert calibrate(loop(9.0)).factor == 4.0


def test_cap_uses_calibrated_sizes():
    s = loop(2.0, steps=4)
    raw = ToolOutputCap(cap=500, calibrate=False)(s, s.turns[1]).usage
    cal = ToolOutputCap(cap=500)(s, s.turns[1]).usage
    assert s.turns[1].usage.prompt - raw.prompt == 500
    assert s.turns[1].usage.prompt - cal.prompt == 1_500
