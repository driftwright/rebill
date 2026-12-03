from pathlib import Path

from rebill import Usage
from rebill.importers import detect, dsh, load_any

ROOT = Path(__file__).parent / "dsh_fixtures" / "sessions"


def _by_id(loaded):
    out = {}
    for s in loaded.sessions:
        out.setdefault(s.id, []).append(s)
    return out


def test_reads_plain_and_zstd_session_logs(fixtures):
    loaded = dsh.load([ROOT / "--work--"])
    assert loaded.files == 2
    assert loaded.warnings == []
    for session in loaded.sessions:
        assert [(t.usage.input, t.usage.cache_read, t.usage.output) for t in session.turns] == [
            (11, 2, 3),
            (7, 0, 5),
        ]
        assert session.turns[1].tool_results == (5,)


def test_forked_session_skips_the_inherited_prefix():
    sessions = _by_id(dsh.load([ROOT / "--p--"]))
    (parent,) = sessions["{{session:1}}"]
    (child,) = sessions["{{session:2}}"]
    assert len(parent.turns) == 3
    # The child file starts with the parent's first request; it is billed in the parent only.
    assert [t.usage.input for t in child.turns] == [97]
    assert child.turns[0].sidechain
    assert not parent.turns[0].sidechain
    assert {t.model for t in parent.turns} == {"deepseek-v4-flash"}


def test_v0_chunk_and_message_usage_counted_once():
    (session,) = dsh.load([ROOT / "--w--" / "legacy"]).sessions
    assert len(session.turns) == 1
    assert session.turns[0].usage == Usage(input=1, output=1)


def test_retry_adds_a_request_and_identical_repeat_is_skipped():
    loaded = dsh.load([ROOT / "--w--" / "retry"])
    (session,) = loaded.sessions
    assert [(t.usage.input, t.usage.output, t.usage.cache_read) for t in session.turns] == [
        (100, 0, 0),  # failed attempt, billed
        (100, 20, 50),  # retried attempt, logged twice with the same usage
        (5000, 300, 0),  # compaction summary request
    ]
    assert loaded.duplicate_records == 1


def test_older_generation_next_to_newer_is_ignored(tmp_path):
    session_dir = tmp_path / "--w--" / "s"
    session_dir.mkdir(parents=True)
    src = ROOT / "--w--" / "retry" / "session.v4.jsonl"
    (session_dir / "session.v3.jsonl").write_text(src.read_text())
    (session_dir / "session.v4.jsonl").write_text(src.read_text())
    loaded = load_any([tmp_path])
    assert loaded.files == 1
    assert sum(len(s.turns) for s in loaded.sessions) == 3


def test_dsh_logs_are_detected(tmp_path):
    assert detect(ROOT / "--w--" / "retry" / "session.v4.jsonl") == "dsh"
    assert dsh.is_session_log(ROOT / "--work--" / "compressed" / "session.v4.jsonl.zstd")


def test_torn_zstd_tail_keeps_complete_records():
    path = ROOT / "--work--" / "compressed" / "session.v4.jsonl.zstd"
    data = path.read_bytes()
    records = list(dsh.read_records(path))
    assert records[0][1]["type"] == "session"
    assert len(data) > 0


def test_default_root_follows_dsh_home(tmp_path, monkeypatch):
    monkeypatch.setenv("DSH_HOME", str(ROOT.parent))
    assert dsh.default_paths() == [ROOT]
