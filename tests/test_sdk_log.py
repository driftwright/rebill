import json
from enum import Enum
from types import SimpleNamespace

import pytest

from rebill import Usage
from rebill.bill import bill
from rebill.importers import detect, load_any, sdk_log
from rebill.pricing import PriceBook
from rebill.record import entry, provider_of, record, recording


class Model:
    """Stands in for a pydantic SDK object."""

    def __init__(self, **data):
        self._data = data
        for k, v in data.items():
            setattr(self, k, v)

    def model_dump(self):
        return {k: v.model_dump() if isinstance(v, Model) else v for k, v in self._data.items()}


ANTHROPIC = Model(
    id="msg_1",
    model="claude-opus-5-5",
    usage=Model(
        input_tokens=20,
        output_tokens=1_000,
        cache_read_input_tokens=50_000,
        cache_creation_input_tokens=4_000,
        cache_creation=Model(ephemeral_5m_input_tokens=0, ephemeral_1h_input_tokens=4_000),
        service_tier="standard",
        inference_geo="us",
        speed="fast",
    ),
)
OPENAI = SimpleNamespace(
    id="resp_1",
    model="gpt-6.2-sol",
    service_tier="priority",
    usage={
        "input_tokens": 12_000,
        "input_tokens_details": {
            "cached_tokens": 4_000,
            "cache_write_tokens": 7_000,
            "cache_write_tokens_details": {"ttl_30m_tokens": 3_000, "ttl_12h_tokens": 4_000},
        },
        "output_tokens": 500,
        "output_tokens_details": {"reasoning_tokens": 200},
        "total_tokens": 12_500,
    },
)
CHAT = SimpleNamespace(
    id="chatcmpl-1",
    model="gpt-5",
    usage={
        "prompt_tokens": 3_000,
        "prompt_tokens_details": {"cached_tokens": 1_024},
        "completion_tokens": 100,
    },
)
GOOGLE = SimpleNamespace(
    response_id="g-1",
    model_version="gemini-3-flash-preview",
    usage_metadata={
        "prompt_token_count": 9_000,
        "cached_content_token_count": 6_000,
        "candidates_token_count": 300,
        "thoughts_token_count": 120,
        "total_token_count": 9_420,
    },
)


def test_provider_is_recognised_from_the_usage_shape():
    assert provider_of(ANTHROPIC.usage.model_dump()) == "anthropic"
    assert provider_of(OPENAI.usage) == "openai"
    assert provider_of(CHAT.usage) == "openai"
    assert provider_of(GOOGLE.usage_metadata) == "google"


def test_entry_keeps_counts_and_ids_but_no_content():
    line = entry(ANTHROPIC, session="triage")
    assert line["provider"] == "anthropic" and line["id"] == "msg_1"
    assert line["usage"]["cache_creation"]["ephemeral_1h_input_tokens"] == 4_000
    assert set(line) == {
        "rebill_log",
        "ts",
        "provider",
        "model",
        "id",
        "session",
        "thread",
        "service_tier",
        "usage",
    }
    assert entry(SimpleNamespace(model="x", usage=None)) is None


def _load(tmp_path):
    log = tmp_path / "requests.jsonl"
    for response in (ANTHROPIC, OPENAI, CHAT, GOOGLE, ANTHROPIC):
        record(response, path=log, session="triage")
    return log, sdk_log.load([log])


def test_each_provider_is_split_into_disjoint_buckets(tmp_path):
    _, loaded = _load(tmp_path)
    (session,) = loaded.sessions
    by_id = {t.id: t for t in session.turns}
    assert loaded.duplicate_records == 1
    a = by_id["msg_1"]
    assert a.usage == Usage(input=20, output=1_000, cache_read=50_000, cache_writes={"1h": 4_000})
    assert (a.mode, a.geo, a.provider) == ("fast", "us", "anthropic")
    o = by_id["resp_1"]
    assert o.usage == Usage(
        input=1_000,
        cache_read=4_000,
        cache_writes={"30m": 3_000, "12h": 4_000},
        output=500,
        reasoning=200,
    )
    assert o.mode == "fast"  # OpenAI reports the tier it served; "priority" is Fast
    assert by_id["chatcmpl-1"].usage == Usage(input=1_976, cache_read=1_024, output=100)
    g = by_id["g-1"]
    assert g.usage == Usage(input=3_000, cache_read=6_000, output=420, reasoning=120)


def test_recording_wraps_create_calls(tmp_path):
    log = tmp_path / "wrapped.jsonl"
    client = SimpleNamespace(
        messages=SimpleNamespace(create=lambda **kw: ANTHROPIC),
        api_key="secret",
    )
    wrapped = recording(client, path=log, session="s", thread="agent-1")
    assert wrapped.messages.create(model="claude-opus-5-5") is ANTHROPIC
    assert wrapped.api_key == "secret"
    (line,) = [json.loads(x) for x in log.read_text().splitlines()]
    assert (line["session"], line["thread"]) == ("s", "agent-1")
    (session,) = sdk_log.load([log]).sessions
    assert session.turns[0].sidechain


def test_log_is_detected_and_priced(tmp_path):
    log, _ = _load(tmp_path)
    assert detect(log) == "sdk"
    loaded = load_any([log])
    _, total = bill(loaded.sessions, PriceBook.default(), group="total")
    assert total.unpriced_turns == 0
    # Opus 5.5 fast output at $40/MTok, x1.1 for US-only inference.
    assert total.cost.output > 1_000 * 40 * 1.1 / 1e6


def test_rebill_log_env_and_default_dir(tmp_path, monkeypatch):
    target = tmp_path / "env.jsonl"
    monkeypatch.setenv("REBILL_LOG", str(target))
    record(CHAT)
    assert target.is_file()
    monkeypatch.delenv("REBILL_LOG")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    record(CHAT)
    assert list((tmp_path / ".rebill" / "requests").glob("*.jsonl"))
    assert sdk_log.default_paths() == [tmp_path / ".rebill" / "requests"]


def test_unknown_usage_is_skipped_with_a_warning(tmp_path):
    log = tmp_path / "odd.jsonl"
    log.write_text(json.dumps({"rebill_log": 1, "usage": {"tokens": 5}}) + "\n")
    loaded = sdk_log.load([log])
    assert loaded.sessions == [] and "skipped" in loaded.warnings[0]


@pytest.mark.parametrize("value", [None, 3])
def test_plain_values_pass_through(value, tmp_path):
    assert record(value, path=tmp_path / "x.jsonl") == value


class ServiceTier(Enum):  # stands in for google.genai.types.ServiceTier
    FLEX = "flex"
    PRIORITY = "priority"


def _gemini(response_id, headers=None):
    http = SimpleNamespace(headers=headers, body=None) if headers is not None else None
    return SimpleNamespace(
        response_id=response_id,
        model_version="gemini-3.1-pro-preview",
        usage_metadata={"prompt_token_count": 100_000, "candidates_token_count": 10_000},
        sdk_http_response=http,
    )


def _gemini_client(responses):
    calls = iter(responses)
    return SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: next(calls)))


def test_gemini_tier_comes_from_the_header_else_the_request(tmp_path):
    log = tmp_path / "gemini.jsonl"
    client = recording(
        _gemini_client(
            [
                _gemini("served-flex", {"x-gemini-service-tier": "flex"}),
                _gemini("downgraded", {"X-Gemini-Service-Tier": "standard"}),
                _gemini("asked-flex", {}),
                _gemini("asked-priority"),
                _gemini("plain", {}),
            ]
        ),
        path=log,
    )
    client.models.generate_content(model="m", contents="x")
    priority = SimpleNamespace(service_tier=ServiceTier.PRIORITY)
    client.models.generate_content(model="m", contents="x", config=priority)
    client.models.generate_content(model="m", contents="x", config={"service_tier": "FLEX"})
    client.models.generate_content(model="m", contents="x", config=priority)
    client.models.generate_content(model="m", contents="x")
    lines = {x["id"]: x for x in map(json.loads, log.read_text().splitlines())}
    assert lines["served-flex"]["service_tier"] == "flex"
    assert "requested_service_tier" not in lines["served-flex"]
    assert lines["downgraded"]["requested_service_tier"] == "priority"
    assert lines["asked-flex"]["service_tier"] is None
    assert lines["asked-flex"]["requested_service_tier"] == "flex"

    loaded = sdk_log.load([log])
    modes = {t.id: t.mode for t in loaded.sessions[0].turns}
    assert modes == {
        "served-flex": "flex",
        "downgraded": "standard",  # Priority overflow is served, and billed, at Standard
        "asked-flex": "flex",  # Flex is never moved to another tier
        "asked-priority": "priority",
        "plain": "standard",
    }
    assert loaded.warnings == [
        "1 Gemini request(s) asked for Priority and don't say which tier served them; "
        "billed as Priority, though Google may have served them at Standard"
    ]
    book = PriceBook.default()
    cost = {t.id: book.price(t).total for t in loaded.sessions[0].turns}
    assert cost["served-flex"] == pytest.approx(cost["plain"] / 2)
    assert cost["asked-priority"] == pytest.approx(0.1 * 3.6 + 0.01 * 21.6)


def test_gemini_stream_keeps_the_requested_and_served_tier(tmp_path):
    log = tmp_path / "stream.jsonl"
    chunks = [_gemini("s-1", {"x-gemini-service-tier": "priority"}) for _ in range(2)]
    client = SimpleNamespace(
        models=SimpleNamespace(generate_content_stream=lambda **kw: iter(chunks))
    )
    wrapped = recording(client, path=log)
    stream = wrapped.models.generate_content_stream(
        model="m", contents="x", config={"service_tier": ServiceTier.PRIORITY}
    )
    assert list(stream) == chunks
    (line,) = map(json.loads, log.read_text().splitlines())
    assert (line["service_tier"], line["requested_service_tier"]) == ("priority", "priority")
    assert not sdk_log.load([log]).warnings


def test_record_takes_the_requested_tier(tmp_path):
    log = tmp_path / "manual.jsonl"
    record(_gemini("manual"), path=log, requested_tier="flex")
    assert sdk_log.load([log]).sessions[0].turns[0].mode == "flex"


INTERACTION_USAGE = {
    "total_input_tokens": 100_000,
    "total_cached_tokens": 20_000,
    "total_output_tokens": 900,
    "total_thought_tokens": 300,
    "total_tokens": 101_200,
}


def _interaction(tier="flex"):
    return SimpleNamespace(
        id="int-1",
        model="gemini-3.1-pro-preview",
        status="completed",
        service_tier=tier,
        usage=dict(INTERACTION_USAGE),
    )


def test_gemini_interactions_are_read_and_billed_in_their_tier(tmp_path):
    log = tmp_path / "interactions.jsonl"
    client = SimpleNamespace(interactions=SimpleNamespace(create=lambda **kw: _interaction()))
    recording(client, path=log).interactions.create(model="m", input="x", service_tier="flex")
    (line,) = map(json.loads, log.read_text().splitlines())
    assert (line["provider"], line["service_tier"]) == ("google", "flex")
    loaded = sdk_log.load([log])
    assert not loaded.warnings
    (turn,) = loaded.sessions[0].turns
    assert turn.usage == Usage(input=80_000, cache_read=20_000, output=1_200, reasoning=300)
    assert (turn.mode, turn.model) == ("flex", "gemini-3.1-pro-preview")


def test_gemini_interaction_stream_is_recorded_from_its_completed_event(tmp_path):
    log = tmp_path / "interaction-stream.jsonl"
    events = [
        SimpleNamespace(event_type="interaction.created", interaction=_interaction(None)),
        SimpleNamespace(event_type="step.stop", usage={**INTERACTION_USAGE, "total_tokens": 1}),
        SimpleNamespace(event_type="interaction.completed", interaction=_interaction("priority")),
    ]
    events[0].interaction.usage = None
    client = SimpleNamespace(interactions=SimpleNamespace(create=lambda **kw: iter(events)))
    stream = recording(client, path=log).interactions.create(model="m", input="x", stream=True)
    assert list(stream) == events
    (line,) = map(json.loads, log.read_text().splitlines())
    assert (line["id"], line["service_tier"]) == ("int-1", "priority")
    assert line["usage"]["total_tokens"] == 101_200  # the completed interaction, not a step


def test_deepseek_cache_hit_field_counts_as_cache_read(tmp_path):
    lines = [
        # DeepSeek repeats the cache hit count in prompt_tokens_details.cached_tokens...
        {
            "rebill_log": 1,
            "ts": "2026-12-03T12:00:00Z",
            "provider": "openai",
            "model": "deepseek-flash",
            "id": "r1",
            "session": "h1",
            "usage": {
                "prompt_tokens": 10000,
                "completion_tokens": 1000,
                "prompt_tokens_details": {"cached_tokens": 8000},
                "prompt_cache_hit_tokens": 8000,
                "prompt_cache_miss_tokens": 2000,
            },
        },
        # ...but a log that kept only DeepSeek's own fields still has the split.
        {
            "rebill_log": 1,
            "ts": "2026-12-03T12:01:00Z",
            "model": "deepseek-flash",
            "id": "r2",
            "session": "h1",
            "usage": {
                "prompt_tokens": 10000,
                "completion_tokens": 1000,
                "prompt_cache_hit_tokens": 8000,
                "prompt_cache_miss_tokens": 2000,
            },
        },
    ]
    path = tmp_path / "ds.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    (session,) = sdk_log.load([path]).sessions
    assert [t.usage for t in session.turns] == [Usage(input=2000, cache_read=8000, output=1000)] * 2
    assert detect(path) == "sdk"


def test_deepseek_usage_shape_is_recognised_as_openai_style():
    assert provider_of({"prompt_cache_hit_tokens": 8, "prompt_cache_miss_tokens": 2}) == "openai"
