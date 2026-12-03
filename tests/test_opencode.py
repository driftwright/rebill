import json
import sqlite3

import pytest

from rebill import Usage
from rebill.bill import bill
from rebill.cli import main
from rebill.importers import load_any, opencode
from rebill.pricing import PriceBook


def _msg(model, inp, out, reasoning=0, read=0, write=0, cost=0.0, created=1_795_562_220_494):
    return json.dumps(
        {
            "time": {"created": created},
            "model": {"id": model, "providerID": "anthropic"},
            "cost": cost,
            "tokens": {
                "input": inp,
                "output": out,
                "reasoning": reasoning,
                "cache": {"read": read, "write": write},
            },
        }
    )


@pytest.fixture
def v2_db(tmp_path):
    path = tmp_path / "opencode.db"
    con = sqlite3.connect(path)
    con.executescript(
        """
        create table session_v2 (id text primary key, parent_id text, directory text);
        create table session_message (id text primary key, session_id text, type text,
                                      seq integer, data text);
        insert into session_v2 values ('root', null, '/home/dev/app'), ('child', 'root', '/x');
        """
    )
    rows = [
        ("m1", "root", "assistant", 1, _msg("claude-sonnet-4-6", 1000, 200, 50, 0, 3000, 0.0205)),
        ("u1", "root", "user", 2, json.dumps({"text": "hi"})),
        (
            "m2",
            "child",
            "assistant",
            3,
            _msg("claude-haiku-4-5", 500, 100, created=1_795_562_230_000),
        ),
        ("m3", "root", "assistant", 4, _msg("claude-sonnet-4-6", 0, 0)),
        ("m4", "root", "assistant", 5, "{not json"),
    ]
    con.executemany("insert into session_message values (?,?,?,?,?)", rows)
    con.commit()
    con.close()
    return path


def test_v2_database(v2_db):
    loaded = opencode.load([v2_db])
    (session,) = loaded.sessions
    assert session.id == "root" and session.cwd == "/home/dev/app"
    assert [t.id for t in session.turns] == ["m1", "m2"]
    m1, m2 = session.turns
    assert m1.usage == Usage(input=1000, output=250, reasoning=50, cache_writes={"5m": 3000})
    assert m1.recorded_cost == 0.0205 and m1.provider == "anthropic"
    assert m2.sidechain and m2.recorded_cost is None
    assert (m1.thread, m2.thread) == ("main", "child")
    assert loaded.malformed_lines == 1


def test_recorded_cost_matches_list_price(v2_db):
    _, total = bill(opencode.load([v2_db]).sessions, PriceBook.default())
    # 1000*3 + 250*15 + 3000*3.75 = 18,000 micro-dollars... per million tokens:
    assert total.cost_of_recorded == pytest.approx((1000 * 3 + 250 * 15 + 3000 * 3.75) / 1e6)


def test_legacy_message_table(tmp_path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("create table message (id text, session_id text, data text)")
    data = json.loads(_msg("gpt-5", 10, 5))
    data.pop("model")
    data.update(role="assistant", modelID="gpt-5", providerID="openai")
    con.execute("insert into message values ('a', 's', ?)", (json.dumps(data),))
    con.execute("insert into message values ('b', 's', ?)", (json.dumps({"role": "user"}),))
    con.commit()
    con.close()
    (session,) = opencode.load([path]).sessions
    assert [(t.model, t.provider) for t in session.turns] == [("gpt-5", "openai")]


def test_json_file_storage(tmp_path):
    storage = tmp_path / "storage"
    (storage / "message" / "ses_1").mkdir(parents=True)
    (storage / "session" / "proj").mkdir(parents=True)
    (storage / "session" / "proj" / "ses_1.json").write_text(
        json.dumps({"id": "ses_1", "directory": "/srv/api"})
    )
    data = json.loads(_msg("claude-opus-4-5", 7, 3))
    data["role"] = "assistant"
    (storage / "message" / "ses_1" / "msg_a.json").write_text(json.dumps(data))
    loaded = load_any([tmp_path], agents=("opencode",))
    (session,) = loaded.sessions
    assert session.cwd == "/srv/api" and session.turns[0].id == "msg_a"


def test_cli_reads_a_database_path(v2_db, capsys):
    assert main(["bill", str(v2_db), "--by", "agent", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["lines"][0]["key"] == "opencode"
    assert doc["total"]["recorded_requests"] == 1


def test_default_paths_follow_xdg(tmp_path, monkeypatch):
    (tmp_path / "opencode").mkdir()
    (tmp_path / "opencode" / "opencode.db").write_bytes(b"")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert opencode.default_paths() == [tmp_path / "opencode" / "opencode.db"]


def test_cli_check_infers_prices_for_unpriced_models(tmp_path, capsys):
    path = tmp_path / "opencode.db"
    con = sqlite3.connect(path)
    con.execute("create table session_message (id, session_id, type, seq, data)")
    for i in range(8):
        inp, out, read = 1000 + 37 * i * i, 100 + 11 * i, 5000 * i
        cost = (inp * 0.6 + out * 2.2 + read * 0.11) / 1e6
        con.execute(
            "insert into session_message values (?, 's', 'assistant', ?, ?)",
            (f"m{i}", i, _msg("house-model", inp, out, read=read, cost=cost)),
        )
    con.commit()
    con.close()
    out_file = tmp_path / "inferred.json"
    assert main(["check", str(path), "--infer-prices", str(out_file)]) == 0
    text = capsys.readouterr().out
    assert "house-model: 8 request(s)" in text and "no price here" in text
    doc = json.loads(out_file.read_text())
    tier = doc["models"]["house-model"]["periods"][0]["tiers"][0]
    assert tier == pytest.approx({"input": 0.6, "output": 2.2, "cache_read": 0.11})
    assert "cache_write" not in tier
    assert main(["bill", str(path), "--prices", str(out_file), "--json"]) == 0
    total = json.loads(capsys.readouterr().out)["total"]
    assert total["compared"]["computed"] == pytest.approx(total["compared"]["recorded"])


def test_cli_check_with_nothing_recorded(fixtures, capsys):
    assert main(["check", str(fixtures / "codex")]) == 0
    assert "No requests with a recorded cost" in capsys.readouterr().out


def _tool(text=None, error=None, legacy=False):
    if legacy:
        return json.dumps({"type": "tool", "state": {"status": "completed", "output": text}})
    state = (
        {"status": "error", "error": error}
        if error
        else {
            "status": "completed",
            "content": [{"type": "text", "text": text}],
        }
    )
    return json.dumps({"type": "tool", "name": "bash", "state": state})


def test_tool_parts_flow_into_the_next_request_of_their_session(tmp_path):
    path = tmp_path / "opencode.db"
    con = sqlite3.connect(path)
    con.executescript(
        """
        create table session_v2 (id text primary key, parent_id text, directory text);
        create table session_message (id, session_id, type, seq, data);
        create table session_part (message_id, session_id, ordinal, type, data);
        insert into session_v2 values ('root', null, '/a'), ('child', 'root', '/a');
        """
    )
    msgs = [
        ("m1", "root", 1, _msg("claude-sonnet-4-6", 10, 5, created=1000)),
        ("m2", "root", 2, _msg("claude-sonnet-4-6", 0, 0, created=2000)),  # no usage
        ("m3", "root", 3, _msg("claude-sonnet-4-6", 10, 5, created=3000)),
        ("c1", "child", 4, _msg("claude-haiku-4-5", 10, 5, created=1500)),
        ("c2", "child", 5, _msg("claude-haiku-4-5", 10, 5, created=2500)),
    ]
    con.executemany(
        "insert into session_message values (?, ?, 'assistant', ?, ?)",
        [(m, s, q, d) for m, s, q, d in msgs],
    )
    parts = [
        ("m1", "root", 0, "tool", _tool("a" * 400)),
        ("m1", "root", 1, "text", json.dumps({"type": "text", "text": "x" * 999})),
        ("m2", "root", 0, "tool", _tool(error="b" * 40)),
        ("c1", "child", 0, "tool", _tool("c" * 8)),
    ]
    con.executemany("insert into session_part values (?, ?, ?, ?, ?)", parts)
    con.commit()
    con.close()
    (session,) = opencode.load([path]).sessions
    by_id = {t.id: t.tool_results for t in session.turns}
    # m2 had no usage, so m1's and m2's tool output both reach m3; the child is separate.
    assert by_id == {"m1": (), "m3": (100, 10), "c1": (), "c2": (2,)}


def test_tool_parts_in_json_storage(tmp_path):
    storage = tmp_path / "storage"
    for d in ("message/ses_1", "part/msg_a"):
        (storage / d).mkdir(parents=True)
    for name, created in (("msg_a", 1), ("msg_b", 2)):
        data = json.loads(_msg("claude-opus-4-5", 7, 3, created=created))
        data["role"] = "assistant"
        (storage / "message" / "ses_1" / f"{name}.json").write_text(json.dumps(data))
    (storage / "part" / "msg_a" / "prt_1.json").write_text(_tool("z" * 41, legacy=True))
    (session,) = opencode.load([storage]).sessions
    assert [t.tool_results for t in session.turns] == [(), (11,)]
