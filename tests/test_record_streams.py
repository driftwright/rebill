import asyncio
import json
from types import SimpleNamespace as NS

from rebill import Usage
from rebill.importers import sdk_log
from rebill.record import recording


def anthropic_events():
    yield NS(
        type="message_start",
        message=NS(
            id="msg_s",
            model="claude-sonnet-4-6",
            content=[{"type": "text", "text": "never logged"}],
            usage={
                "input_tokens": 12,
                "cache_read_input_tokens": 30_000,
                "cache_creation_input_tokens": 2_000,
                "output_tokens": 1,
            },
        ),
    )
    yield NS(type="content_block_delta", delta=NS(text="secret output"))
    yield NS(type="message_delta", usage={"output_tokens": 640})
    yield NS(type="message_stop")


def openai_events():
    yield NS(type="response.created", response=NS(id="resp_s", usage=None))
    yield NS(type="response.output_text.delta", delta="secret output")
    yield NS(
        type="response.completed",
        response=NS(
            id="resp_s",
            model="gpt-5",
            service_tier="flex",
            usage={
                "input_tokens": 5_000,
                "input_tokens_details": {"cached_tokens": 4_096},
                "output_tokens": 300,
                "output_tokens_details": {"reasoning_tokens": 100},
            },
        ),
    )


def chat_chunks():
    yield NS(id="c1", model="gpt-5", choices=[NS(delta="hi")], usage=None)
    yield NS(
        id="c1",
        model="gpt-5",
        choices=[],
        usage={"prompt_tokens": 900, "completion_tokens": 40},
    )


def google_chunks():
    for out in (10, 25, 60):
        yield NS(
            response_id="g1",
            model_version="gemini-3-flash-preview",
            usage_metadata={
                "prompt_token_count": 2_000,
                "candidates_token_count": out,
                "total_token_count": 2_000 + out,
            },
        )


def client(make):
    """A fake SDK client whose create(stream=True) and generate_content_stream stream ``make()``."""
    return NS(
        messages=NS(create=lambda **kw: make() if kw.get("stream") else None),
        responses=NS(create=lambda **kw: make()),
        models=NS(generate_content_stream=lambda **kw: make()),
    )


def turns(log):
    return {t.id: t for s in sdk_log.load([log]).sessions for t in s.turns}


def test_streams_are_passed_through_and_recorded_once(tmp_path):
    log = tmp_path / "s.jsonl"
    for make, call in (
        (anthropic_events, lambda c: c.messages.create(stream=True)),
        (openai_events, lambda c: c.responses.create(stream=True)),
        (chat_chunks, lambda c: c.responses.create(stream=True)),
        (google_chunks, lambda c: c.models.generate_content_stream(model="x")),
    ):
        wrapped = recording(client(make), path=log, session="s")
        assert [type(e) for e in call(wrapped)] == [type(e) for e in make()]
    lines = log.read_text().splitlines()
    assert len(lines) == 4
    assert "secret" not in log.read_text() and "never logged" not in log.read_text()
    got = turns(log)
    assert got["msg_s"].usage == Usage(
        input=12, cache_read=30_000, cache_writes={"5m": 2_000}, output=640
    )
    assert got["resp_s"].usage == Usage(input=904, cache_read=4_096, output=300, reasoning=100)
    assert got["resp_s"].mode == "flex"
    assert got["c1"].usage == Usage(input=900, output=40)
    assert got["g1"].usage == Usage(input=2_000, output=60)


class Closable:
    def __init__(self, items):
        self.items, self.closed, self.exited = list(items), False, False

    def __iter__(self):
        return iter(self.items)

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.exited = True


def test_closing_or_leaving_a_stream_early_records_what_arrived(tmp_path):
    log = tmp_path / "early.jsonl"
    inner = Closable(anthropic_events())
    wrapped = recording(NS(messages=NS(create=lambda **kw: inner)), path=log)
    with wrapped.messages.create(stream=True) as stream:
        for event in stream:
            if event.type == "content_block_delta":
                break
    assert inner.exited
    (line,) = [json.loads(x) for x in log.read_text().splitlines()]
    assert line["usage"]["output_tokens"] == 1  # the delta never arrived
    stream = recording(NS(messages=NS(create=lambda **kw: inner)), path=log).messages.create(
        stream=True
    )
    stream.close()
    stream.close()
    # Closed before any event: no usage arrived, so there is nothing honest to write.
    assert inner.closed and len(log.read_text().splitlines()) == 1


def test_a_stream_without_usage_writes_nothing(tmp_path):
    log = tmp_path / "none.jsonl"
    wrapped = recording(client(lambda: iter([NS(type="ping")])), path=log)
    assert len(list(wrapped.messages.create(stream=True))) == 1
    assert not log.exists()


async def _agen(items):
    for item in items:
        yield item


def test_async_clients_are_recorded(tmp_path):
    log = tmp_path / "async.jsonl"

    async def create(**kw):
        if kw.get("stream"):
            return _agen(list(anthropic_events()))
        return NS(
            id="msg_a", model="claude-sonnet-4-6", usage={"input_tokens": 5, "output_tokens": 7}
        )

    wrapped = recording(NS(messages=NS(create=create)), path=log)

    async def run():
        message = await wrapped.messages.create(model="m")
        assert message.id == "msg_a"
        return [e async for e in await wrapped.messages.create(stream=True)]

    assert len(asyncio.run(run())) == 4
    got = turns(log)
    assert got["msg_a"].usage == Usage(input=5, output=7)
    assert got["msg_s"].usage.output == 640
