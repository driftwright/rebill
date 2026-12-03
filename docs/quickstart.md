# Quickstart

A five-minute setup for a day of many agent sessions. Every command below reads
the transcripts your tools already write; nothing leaves your machine.

## 1. Install

```bash
pip install rebill
```

Python 3.10+. Check it: `rebill --version`.

## 2. Where your logs are

With no paths, `rebill` reads each supported tool's default location:

| Tool | Default location | Override |
| --- | --- | --- |
| Claude Code | `~/.claude/projects/<project>/<session>.jsonl` (subagents in `<session>/subagents/`) | `$CLAUDE_CONFIG_DIR` (comma-separated list allowed) |
| Codex CLI | `~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl` and `~/.codex/archived_sessions/` | `$CODEX_HOME` |
| OpenCode | `~/.local/share/opencode/opencode.db`, or the older `storage/message/` files | `$XDG_DATA_HOME` |
| Gemini CLI | `~/.gemini/tmp/<project>/chats/session-*.jsonl` (older versions: `session-*.json`) | `$GEMINI_CLI_HOME` |
| GitHub Copilot CLI | `~/.copilot/session-state/<id>/events.jsonl` | `$COPILOT_HOME` |
| Your own SDK calls | `~/.rebill/requests/<date>.jsonl`, written by `rebill.record` | `$REBILL_LOG` (a file, read in addition) |

You can also pass files or directories: `rebill bill path/to/logs`. The format is
detected per file.

**Not supported:** Cursor and other agents without a reader above (for example
Windsurf, Cline/Roo, Aider, Amp). `rebill` doesn't look in their log locations,
and files in a format it doesn't recognise are skipped without a message; if a
path you pass holds none of the supported formats, `rebill` says
`No sessions found.` and exits 1. Your own code that calls the Anthropic, OpenAI or
Google SDKs can still be logged with `rebill.record` (see
[Log your own SDK calls](../README.md#log-your-own-sdk-calls)).

Copilot CLI only stores per-model session totals, so `bill`, model swaps and
`gate` work for it, but cache, compaction and tool-output replays leave those
sessions as recorded.

## 3. First commands

```bash
rebill bill --by day        # cost per day
rebill bill --by model      # which models the money went to
```

The default grouping, `--by session`, prints one row per session, which is long
when you run hundreds of them; `--top 10` keeps the most expensive rows.

**If the cost column shows `$0.00*`**, the models you used aren't in the bundled
price table (it covers Anthropic, OpenAI and Google models). When the tool
recorded its own cost, as OpenCode does, `rebill check` works out the rates from
it and writes them to a price file:

```bash
rebill check --infer-prices ~/rebill-prices.json
rebill bill --by day --prices ~/rebill-prices.json
```

Pass `--prices ~/rebill-prices.json` to every other command the same way.

Other first looks:

```bash
rebill bill --by session --top 10 --prices ~/rebill-prices.json   # most expensive sessions
rebill timeline <session-id-prefix> --prices ~/rebill-prices.json # cache hits and rebuilds, request by request
rebill whatif --model claude-sonnet-4-6 --prices ~/rebill-prices.json
rebill compare --sweep compact-at=60k,100k,150k --prices ~/rebill-prices.json
```

`timeline` needs a session id or a unique prefix; `rebill bill --by session
--top 10` lists ids.

## 4. End-of-day habit: one HTML report

```bash
rebill report --since 2026-12-04 --until 2026-12-04 --format html -o ~/rebill/2026-12-04.html --prices ~/rebill-prices.json
```

`--since` and `--until` take a day in **UTC**, both inclusive; `--since` alone
runs from that day up to now. Days are UTC, so sessions late in the evening in a
time zone ahead of UTC can fall on the next UTC day.
The report lists the most expensive sessions (`--top`, default 20) with a
collapsible drill-down per session. Without `-o` it prints Markdown.

## 5. Compare two days, or before and after a change

`rebill gate BEFORE AFTER` prices two sets of transcripts with the same table and
compares cost per session. It exits 0 (pass), 1 (cost per session rose past
`--max-increase`, default 10%) or 2 (can't judge: too few sessions or unpriced
models).

Two days from the same store, with the per-side date windows:

```bash
rebill gate ~/.local/share/opencode/opencode.db ~/.local/share/opencode/opencode.db \
  --before-since 2026-12-04 --before-until 2026-12-04 \
  --after-since 2026-12-05 --after-until 2026-12-05 \
  --prices ~/rebill-prices.json
```

**Branches or setups.** If the two runs left their transcripts in separate
directories (a copy of the logs per run, Codex rollouts from different days,
Claude Code project directories for different worktrees, or your own SDK log
written to one file per run), pass those directories as the two sides:

```bash
rebill gate runs/main runs/experiment --max-increase 10
```

OpenCode keeps every project in one database, so there is no per-branch
directory. Compare by day as above, or snapshot the database before the change.
Copy the `-wal` file next to it as well, or recent sessions are missing from the
copy:

```bash
mkdir -p ~/rebill/before && cp ~/.local/share/opencode/opencode.db* ~/rebill/before/
# ... work on the branch ...
rebill gate ~/rebill/before ~/.local/share/opencode/opencode.db \
  --after-since 2026-12-04 --prices ~/rebill-prices.json
```

Without `--after-since`, the after side still holds every earlier session too,
which dilutes the change. `--after-since` keeps only requests from the first day
of the new work (UTC) onwards.

Sessions are skewed and a few long ones dominate, so read the 90% interval the
gate prints next to the change; `--confident` fails only when the low end of
that interval passes the limit. Different days also hold different tasks, so a
day-to-day change mixes the change you made with the work you happened to do.

## 6. The key caveat: what-if numbers are estimates

`whatif`, `compare` and what-if reports re-price the requests you actually made.
A model swap keeps the same requests, in the same order, with the same cache
hits, and only changes the price per token. A different model would have taken a
different path: more or fewer turns, different tool calls, different context
sizes. Treat those numbers as the price of the work you did under other rates,
not a forecast of what the other setup would cost. Replays of compaction and
tool-output caps also rest on estimated sizes and print a range.
