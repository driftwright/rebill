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
