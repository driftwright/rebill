"""Readers that turn an agent's on-disk transcripts into :class:`rebill.Session` records."""

from __future__ import annotations

from dataclasses import dataclass, field

from rebill.model import Session


@dataclass
class Loaded:
    """Sessions read from disk plus what had to be skipped or merged on the way."""

    sessions: list[Session] = field(default_factory=list)
    files: int = 0
    malformed_lines: int = 0
    duplicate_records: int = 0
    warnings: list[str] = field(default_factory=list)

    def extend(self, other: Loaded) -> None:
        self.sessions.extend(other.sessions)
        self.files += other.files
        self.malformed_lines += other.malformed_lines
        self.duplicate_records += other.duplicate_records
        self.warnings.extend(other.warnings)


def detect(path) -> str | None:
    """Guess which agent wrote a JSONL transcript from its first records."""
    from rebill.importers._common import read_jsonl

    for n, (_, rec) in enumerate(read_jsonl(path)):
        if n >= 20:
            break
        if rec is None:
            continue
        if "rebill_log" in rec:
            return "sdk"
        if rec.get("type") == "session" and isinstance(rec.get("version"), int):
            return "dsh"
        if rec.get("type") in ("session_meta", "turn_context", "event_msg", "response_item"):
            return "codex"
        if (
            isinstance(rec.get("type"), str)
            and rec["type"].startswith("session.")
            and "data" in rec
        ):
            return "copilot-cli"
        if "projectHash" in rec or rec.get("type") == "gemini" or {"$set", "$rewindTo"} & set(rec):
            return "gemini-cli"
        if "sessionId" in rec or rec.get("type") in ("summary", "assistant", "user"):
            return "claude-code"
    return None


AGENTS = ("claude-code", "codex", "opencode", "gemini-cli", "copilot-cli", "dsh", "sdk")


def _is_opencode(path) -> bool:
    from pathlib import Path

    path = Path(path).expanduser()
    if path.is_file():
        return path.suffix == ".db"
    return (path / "opencode.db").is_file() or (path / "storage" / "message").is_dir()


def load_any(paths=None, agents: tuple[str, ...] = AGENTS) -> Loaded:
    """Load every supported transcript under ``paths`` (default: each agent's local store)."""
    from pathlib import Path

    from rebill.importers import (
        claude_code,
        codex,
        copilot_cli,
        dsh,
        gemini_cli,
        opencode,
        sdk_log,
    )
    from rebill.importers._common import iter_jsonl_files

    readers = {
        "claude-code": claude_code,
        "codex": codex,
        "opencode": opencode,
        "gemini-cli": gemini_cli,
        "copilot-cli": copilot_cli,
        "dsh": dsh,
        "sdk": sdk_log,
    }
    result = Loaded()
    if paths is None:
        for name in agents:
            result.extend(readers[name].load())
        return result
    paths = list(paths)
    buckets: dict[str, list] = {name: [] for name in agents}
    if "opencode" in buckets:
        buckets["opencode"] = [p for p in paths if _is_opencode(p)]
    for path in iter_jsonl_files(p for p in paths if not _is_opencode(p)):
        if dsh.generation(path) is not None and dsh.is_compressed(path):
            if "dsh" in buckets:
                buckets["dsh"].append(path)
            continue
        kind = detect(path)
        if kind in buckets:
            buckets[kind].append(path)
    if "dsh" in buckets:
        # Compressed dsh logs are ``session.vN.jsonl.zstd``, which the JSONL glob misses,
        # and a session directory can hold older format generations next to the current one.
        for path in dsh.session_files(p for p in paths if Path(p).expanduser().is_dir()):
            # A compressed log with no decoder available is still passed on, so the
            # dsh reader can say why it was skipped.
            if path not in buckets["dsh"] and (
                dsh.is_session_log(path) or (dsh.is_compressed(path) and not dsh.can_decode_zstd())
            ):
                buckets["dsh"].append(path)
        buckets["dsh"] = dsh.current_generations(buckets["dsh"])
    if "gemini-cli" in buckets:
        # Older Gemini CLI versions wrote one JSON file per session.
        buckets["gemini-cli"].extend(
            p
            for p in gemini_cli.recording_files(paths)
            if p.suffix == ".json" and Path(p).name.startswith("session-")
        )
    for name, files in buckets.items():
        if files:
            result.extend(readers[name].load(files))
    return result
