from rebill import Usage
from rebill.importers import codex


def _session(fixtures, sid):
    loaded = codex.load([fixtures / "codex"])
    return loaded, next(s for s in loaded.sessions if s.id == sid)


def test_cached_input_is_split_out_and_duplicate_frames_dropped(fixtures):
    loaded, s = _session(fixtures, "019abc00-1111-7000-8000-000000000001")
    assert s.cwd == "/home/dev/api"
    assert len(s.turns) == 3
    assert loaded.duplicate_records == 1
    assert s.turns[0].usage == Usage(input=9000, output=600, reasoning=400)
    assert s.turns[1].usage == Usage(input=3040, cache_read=8960, output=300, reasoning=100)


def test_model_follows_turn_context_and_missing_last_uses_delta(fixtures):
    _, s = _session(fixtures, "019abc00-1111-7000-8000-000000000001")
    assert [t.model for t in s.turns] == ["gpt-5.1-codex", "gpt-5.1-codex", "gpt-5.1-codex-mini"]
    assert s.turns[2].usage == Usage(input=960, cache_read=11040, output=100)
    assert s.turns[2].id.endswith(":3")


def test_reasoning_reported_beside_output_is_added_to_output(fixtures):
    _, s = _session(fixtures, "sep-reasoning")
    assert s.turns[0].usage == Usage(input=1000, output=150, reasoning=50)


def test_running_totals_agree_with_summed_turns(fixtures):
    _, s = _session(fixtures, "019abc00-1111-7000-8000-000000000001")
    assert s.usage.prompt == 33000
    assert s.usage.cache_read == 20000


def test_default_paths_follow_codex_home(tmp_path, monkeypatch):
    (tmp_path / "sessions").mkdir()
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    assert codex.default_paths() == [tmp_path / "sessions"]


def test_tool_outputs_are_attached_to_the_next_request(fixtures):
    _, s = _session(fixtures, "019abc00-1111-7000-8000-000000000001")
    # The JSON-wrapped shell output is sized by its inner text (2000 chars), not the wrapper.
    assert [t.tool_results for t in s.turns] == [(), (500, 11), ()]


def test_tool_output_text_shapes():
    assert codex._tool_output_text({"output": "plain"}) == "plain"
    assert codex._tool_output_text({"output": '{"output": "in", "metadata": {}}'}) == "in"
    assert codex._tool_output_text({"output": "[1, 2]"}) == "[1, 2]"
    assert codex._tool_output_text({"output": [{"type": "input_text", "text": "a"}]}) == "a"
    assert codex._tool_output_text({"output": {"content": "c"}}) == "c"


def test_service_tier_from_thread_settings_applies_until_changed(tmp_path):
    import json

    def tokens(n):
        usage = {"input_tokens": 100 * n, "output_tokens": 10 * n, "total_tokens": 110 * n}
        return {"type": "token_count", "info": {"total_token_usage": usage}}

    def settings(tier=None):
        snap = {"model": "gpt-5.4", "model_provider_id": "openai"}
        if tier:
            snap["service_tier"] = tier
        return {"type": "thread_settings_applied", "thread_settings": snap}

    events = [
        {"type": "session_meta", "payload": {"id": "tiers", "cwd": "/w"}},
        {"type": "event_msg", "payload": tokens(1)},
        {"type": "event_msg", "payload": settings("priority")},
        {"type": "event_msg", "payload": tokens(2)},
        {"type": "event_msg", "payload": settings("flex")},
        {"type": "event_msg", "payload": tokens(3)},
        {"type": "event_msg", "payload": settings()},
        {"type": "event_msg", "payload": tokens(4)},
    ]
    path = tmp_path / "rollout-tiers.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    (session,) = codex.load([path]).sessions
    assert [t.mode for t in session.turns] == ["standard", "fast", "flex", "standard"]
    assert session.turns[1].model == "gpt-5.4"


def test_cache_writes_are_split_out_of_input_as_30_minute_writes(tmp_path):
    import json

    usage = {
        "input_tokens": 100,
        "cached_input_tokens": 40,
        "cache_write_input_tokens": 50,
        "output_tokens": 10,
        "reasoning_output_tokens": 5,
        "total_tokens": 110,
    }
    events = [
        {"type": "session_meta", "payload": {"id": "writes"}},
        {"type": "turn_context", "payload": {"model": "gpt-6.2-sol"}},
        {
            "type": "event_msg",
            "payload": {"type": "token_count", "info": {"last_token_usage": usage}},
        },
    ]
    path = tmp_path / "rollout-writes.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    (session,) = codex.load([path]).sessions
    assert session.turns[0].usage == Usage(
        input=10, cache_read=40, cache_writes={"30m": 50}, output=10, reasoning=5
    )
