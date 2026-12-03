# Roadmap

Each milestone is a slice that ships on its own: code, tests and docs, with the
CLI usable at every step. Order is the current plan, not a promise.

## Done

- [x] **M1 Usage model.** Disjoint buckets (input, cache read, per-lifetime cache
  writes, output, reasoning), sessions and turns.
- [x] **M2 Price table.** Dated periods, per-request long-context tiers, per-lifetime
  cache-write rates, aliases, user overrides. Bundled Anthropic and OpenAI list
  prices as of 2026-12-03.
- [x] **M3 Claude Code reader.** `message.id` de-duplication, subagent files as
  sidechain turns, synthetic messages skipped, old logs without a cache breakdown.
- [x] **M4 Codex reader.** Repeated `token_count` frames dropped, cached input split
  out, delta from running totals when `last_token_usage` is missing.
- [x] **M5 `rebill bill`.** Group by session/model/day/agent, JSON output, unpriced
  models flagged, agent-recorded cost compared with recomputed cost.
- [x] **M6 `rebill whatif --model`.** Model swap with glob and main/subagent scope,
  tokenizer scale factor.

- [x] **M7 OpenCode reader.** SQLite store (v2 `session_message`, legacy `message`)
  and the older JSON file storage; child sessions folded in as sidechains; the
  recorded per-message cost is compared with recomputed cost.
- [x] **M8 Calibration.** `rebill check`: recorded vs recomputed cost per model, the
  requests that disagree most, and least-squares rates for unpriced models written
  out as a `--prices` file. On a real 9,417-request OpenCode store the inferred
  rates reproduce the recorded total exactly.
- [x] **M9 Request timeline.** Requests carry a thread; `rebill timeline SESSION` labels
  each one hit, idle rebuild, model switch, other rebuild, first or uncached.
- [x] **M10 Cache lifetime policy.** `whatif --cache-ttl 5m|30m|1h|12h`, combinable with
  `--model`.
- [x] **M12 Tool-output cap policy.** `whatif --cap-tool-output N`: the excess leaves the first request's new tokens and every later
  cached prefix until compaction. Policies chain on rewritten sessions.
- [x] **M11 Tool-output sizing.** Tool results sized for Claude Code, Codex and
  OpenCode and attached to the request that carried them in; the chars/4 estimate
  is corrected per session from real prompt growth (`rebill.sizing`).
- [x] **M13 Compaction policy.** `whatif --compact-at N [--summary-tokens N]` adds
  the summary request, rebuilds the cache after it and carries the shorter
  history forward; reports the number of compactions. Policies may now add
  requests.
- [x] **M14 Policy files and sweeps.** `rebill compare --policies FILE.toml
  --sweep KEY=V1,V2`: `[base]` plus `[scenario.NAME]` tables, sweeps crossed with
  each other and with the scenarios, one row per scenario.
- [x] **M15 Pricing modifiers.** Batch, flex, fast and ultrafast modes and
  Anthropic's US-only inference (1.1x), read from Claude Code's `usage` (`speed`,
  `service_tier`, `inference_geo`) and Codex's `thread_settings_applied` tier;
  `bill --by mode`, `whatif --mode/--geo`.
- [x] **M16a Gemini CLI and Copilot CLI.** Gemini chat recordings (JSONL and the
  older JSON), rewinds still billed, subagents as sidechains; Copilot CLI
  per-model session totals from `session.shutdown` as multi-request records.
- [x] **M16 SDK request logs.** `rebill.record` wraps an Anthropic, OpenAI or
  Google client and appends usage-only JSONL; the `sdk` reader prices it with
  each provider's rules. Unchecked transcript assumptions are listed in the
  README; samples from more users would still help.
- [x] **M17 Ranges on estimates.** `whatif` and `compare` price a tool-output cap
  at the 25th and 75th percentile of each session's size calibration and a
  compaction at half and double the summary size, and print the range (also in
  `--json`). Exact what-ifs (model, cache lifetime, mode) show none.
- [x] **M18 Reports.** `rebill report` writes Markdown or self-contained HTML:
  summary, top sessions, a `<details>` drill-down per session by model, and the
  what-if columns and ranges when given `whatif` options.
- [x] **SDK streams.** The recorder logs `stream=True` and
  `generate_content_stream` calls, sync or async, once each, from the usage the
  stream reports.
- [x] **M19 Price table checks.** `scripts/check_prices.py` reads the Anthropic,
  OpenAI and Google pricing pages (their Markdown versions), lists every price
  that differs from the table with its source, and `--apply` writes the changes
  for review. A weekly workflow runs it.
- [x] **M20 CI gate.** `rebill gate BEFORE AFTER` compares mean or median cost
  per session (or request) between two transcript sets, with a bootstrap
  interval, and exits 1 past `--max-increase`, 2 when it can't judge.
- [x] **Gemini service tiers.** Priority prices in the table and the price
  check; the recorder logs the tier Google says served a call (the
  `x-gemini-service-tier` header the GenAI SDK keeps) and the one it asked
  for, and Gemini SDK calls bill in that tier. Interactions API calls
  (`client.interactions.create`) are recorded and read as well.

## Next

- [ ] **M21 Release.** Versioned PyPI release with a stable JSON schema.
  Prepared: single-sourced version, `py.typed`, a CI job that builds and
  smoke-tests the wheel, `--json` format 1 documented in docs/json.md and pinned
  by tests, CHANGELOG.md and RELEASING.md. Left: tagging and uploading.

## Open questions

- **Gemini interactions.** Whether an interaction's `service_tier` field is
  the tier that served it or the one asked for, and how a multi-step agent
  interaction's totals should be split into requests for long-context pricing.
- **Copilot CLI resumed sessions.** Whether a resumed session's
  `session.shutdown` totals are cumulative or cover only the resumed part is
  unsettled; rebill reads the last one as covering the whole session. Needs a
  real resumed `events.jsonl`.
