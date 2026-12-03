# Changelog

All notable changes to rebill. The `--json` output follows its own `format`
number, described in [docs/json.md](docs/json.md); a change to it is called out
here.

## 0.1.0 (unreleased)

First release.

### Readers

- Claude Code, Codex CLI, OpenCode and Gemini CLI transcripts, request by
  request; GitHub Copilot CLI per-model session totals.
- Opt-in request logs for your own Anthropic, OpenAI and Google SDK calls
  (`rebill.record`), sync, async and streamed.
- Repeated usage records merged, subagents kept as sidechains, cache writes
  split by lifetime, served mode (batch, flex, fast, ultrafast) and US-only
  inference read where the transcript records them.

### Commands

- `bill`: cost at list prices by session, model, day, agent or mode, checked
  against any cost the agent recorded.
- `whatif`: another model, cache lifetime, tool-output cap, compaction point,
  mode or region, with what was held fixed and a range when estimates feed it.
- `compare`: several what-ifs side by side from a policy file or sweeps.
- `report`: Markdown or HTML bills with a drill-down per session.
- `gate`: fail CI when cost per session rose between two transcript sets, with a
  bootstrap interval and a breakdown by model or agent.
- `timeline`, `check`, `prices`.

### Prices

- Bundled, dated, sourced price table for Anthropic, OpenAI and Google models,
  including long-context tiers, per-model fast and ultrafast rates, OpenAI's pro
  models, and Gemini's per-model batch and flex rates.
- `scripts/check_prices.py` compares it with the providers' pricing pages; a
  weekly workflow runs it.

### JSON

- `--json` output is `format` 1, documented in docs/json.md and pinned by tests.
