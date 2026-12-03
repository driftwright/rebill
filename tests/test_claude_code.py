from rebill import Usage
from rebill.importers import claude_code


def test_streamed_blocks_of_one_response_are_billed_once(fixtures):
    loaded = claude_code.load([fixtures / "claude_code"])
    shop = next(s for s in loaded.sessions if s.id == "7f3c2a10")
    main = [t for t in shop.turns if not t.sidechain]
    assert [t.id for t in main] == ["msg_01", "msg_02"]
    # Three lines for msg_01: the merged record keeps the final output count.
    assert main[0].usage == Usage(input=12, output=310, cache_writes={"1h": 18000})
    assert loaded.duplicate_records == 2


def test_subagent_file_joins_parent_session_as_sidechain(fixtures):
    loaded = claude_code.load([fixtures / "claude_code"])
    shop = next(s for s in loaded.sessions if s.id == "7f3c2a10")
    side = [t for t in shop.turns if t.sidechain]
    assert [t.model for t in side] == ["claude-haiku-4-5-20251001"]
    assert len(shop.sources) == 2
    assert shop.cwd == "/home/dev/shop"
    # Turns are in request order across both files.
    assert [t.id for t in shop.turns] == ["msg_01", "msg_s1", "msg_02"]


def test_synthetic_messages_and_malformed_lines_are_skipped(fixtures):
    loaded = claude_code.load([fixtures / "claude_code"])
    ids = {t.id for s in loaded.sessions for t in s.turns}
    assert "msg_syn" not in ids
    assert loaded.malformed_lines == 1
    assert loaded.files == 3


def test_old_logs_without_cache_breakdown_count_as_5m_writes(fixtures):
    loaded = claude_code.load([fixtures / "claude_code" / "-home-dev-blog.jsonl"])
    (session,) = loaded.sessions
    (turn,) = session.turns
    assert turn.usage.cache_writes == {"5m": 2000}
    assert turn.recorded_cost == 0.0123
    assert session.usage.prompt == 8000


def test_sessions_are_ordered_by_start(fixtures):
    loaded = claude_code.load([fixtures / "claude_code"])
    assert [s.id for s in loaded.sessions] == ["0a1b", "7f3c2a10"]


def test_default_paths_follow_claude_config_dir(tmp_path, monkeypatch):
    (tmp_path / "a" / "projects").mkdir(parents=True)
    (tmp_path / "b").mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", f"{tmp_path / 'a'},{tmp_path / 'b'}")
    assert claude_code.default_paths() == [tmp_path / "a" / "projects"]


def test_threads_separate_main_and_each_subagent(fixtures):
    loaded = claude_code.load([fixtures / "claude_code"])
    shop = next(s for s in loaded.sessions if s.id == "7f3c2a10")
    assert [t.thread for t in shop.turns] == ["main", "agent-b81e", "main"]


def test_tool_results_are_attached_to_the_next_request_of_their_thread(fixtures):
    loaded = claude_code.load([fixtures / "claude_code"])
    shop = next(s for s in loaded.sessions if s.id == "7f3c2a10")
    by_id = {t.id: t for t in shop.turns}
    assert by_id["msg_01"].tool_results == ()
    # 4000 characters and 402 characters, at four characters per token, rounded up.
    assert by_id["msg_02"].tool_results == (1000, 101)
    assert by_id["msg_s1"].tool_results == ()


def _assistant(mid, usage, ts="2026-11-30T10:00:00Z", model="claude-opus-5-5"):
    import json

    return json.dumps(
        {
            "sessionId": "s1",
            "type": "assistant",
            "timestamp": ts,
            "message": {"id": mid, "model": model, "usage": usage},
        }
    )


def test_speed_service_tier_and_geo_set_the_mode(tmp_path):
    base = {"input_tokens": 10, "output_tokens": 5}
    lines = [
        # The first streamed snapshot of msg_f has no speed yet; the merge keeps "fast".
        _assistant("msg_f", base),
        _assistant("msg_f", {**base, "speed": "fast", "inference_geo": "us"}),
        _assistant("msg_b", {**base, "service_tier": "batch"}, "2026-11-30T10:01:00Z"),
        _assistant("msg_p", {**base, "service_tier": "priority"}, "2026-11-30T10:02:00Z"),
        _assistant(
            "msg_s",
            {**base, "service_tier": "standard", "speed": "standard", "inference_geo": "global"},
            "2026-11-30T10:03:00Z",
        ),
    ]
    path = tmp_path / "s1.jsonl"
    path.write_text("\n".join(lines) + "\n")
    (session,) = claude_code.load([path]).sessions
    assert [(t.id, t.mode, t.geo) for t in session.turns] == [
        ("msg_f", "fast", "us"),
        ("msg_b", "batch", None),
        ("msg_p", "priority", None),
        ("msg_s", "standard", None),
    ]


def test_fast_us_request_is_billed_at_fast_rates_times_1_1(tmp_path):
    from rebill.bill import bill
    from rebill.pricing import PriceBook

    usage = {"input_tokens": 0, "output_tokens": 1_000_000, "speed": "fast", "inference_geo": "us"}
    path = tmp_path / "s1.jsonl"
    path.write_text(_assistant("msg_f", usage) + "\n")
    _, total = bill(claude_code.load([path]).sessions, PriceBook.default(), group="total")
    assert round(total.cost.total, 6) == 44.0  # Opus 5.5 fast output is $40/MTok, x1.1
