# rebill

Re-bill coding-agent sessions from the transcripts they already leave on disk.

`rebill` reads the local session logs of coding agents (Claude Code and Codex CLI
first), prices every model request with an explicit, dated price table, and then
answers the question usage dashboards can't: **what would these same sessions have
cost under a different model or a different caching or compaction policy?**

Status: early development. See [ROADMAP.md](ROADMAP.md).
