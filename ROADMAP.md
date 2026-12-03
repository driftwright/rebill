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

## Next

- [ ] **M9 Request timeline.** Per session, the gap between consecutive requests on
  the same thread and model, and which requests were cache hits, rebuilds after an
  idle gap, or rebuilds after a model switch. Shown by `rebill timeline SESSION`.
- [ ] **M10 Cache lifetime policy.** `whatif --cache-ttl 1h|5m`: replay the timeline
  with a different cache lifetime. A rebuild after a gap shorter than the new
  lifetime becomes a cache read; writes are re-priced at the new lifetime's rate.
- [ ] **M11 Prompt reconstruction.** Rebuild each request's prompt as layers (system
  and tools, conversation, tool results) from transcript content, with token
  estimates scaled per session to match the recorded prompt sizes.
- [ ] **M12 Tool-output cap policy.** `whatif --cap-tool-output N`: truncate tool
  results above N tokens and carry the smaller prompt forward through later
  requests and their cache reads.
- [ ] **M13 Compaction policy.** `whatif --compact-at N`: compact when the prompt
  crosses N tokens. Charges the summary request and the rebuild after it, and
  reports how many compactions and how much context they would have cut.
- [ ] **M14 Policy files and sweeps.** Describe several policies in one TOML file
  and run them together; `--sweep compact-at=100k,150k,250k` prints one row per
  value.
- [ ] **M15 Pricing modifiers.** Batch, Anthropic fast mode, US-only inference
  (1.1x), and OpenAI flex/priority where the transcript records them.
- [ ] **M16 More readers.** Gemini CLI, Copilot CLI and the OpenAI/Anthropic SDK
  request logs, each with fixtures from real (redacted) files.
- [ ] **M17 Uncertainty.** Every what-if reports what it held fixed and a range when
  estimates (token counts of reconstructed layers) feed it.
- [ ] **M18 Reports.** Markdown and HTML reports with per-session drill-down, for
  pasting into a pull request or a team wiki.
- [ ] **M19 Price table updates.** A script that diffs the bundled table against the
  providers' published prices, so updates are reviewed changes with sources.
- [ ] **M20 CI gate.** Compare two transcript sets (before/after a config change) and
  fail when cost per session rose past a threshold.
- [ ] **M21 Release.** Versioned PyPI release with a stable JSON schema.
