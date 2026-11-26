# Claude environment setup report (2026-10-10)

Scope note: this session ran in a Linux sandbox linked to the project folder. Your real harness (Puku CLI on Windows, `puku-cli`) was NOT reachable,
so nothing could be loaded/verified inside Puku. "VERIFIED" below means: server started in the Linux sandbox and answered MCP initialize + tools/list.

## Before-state
Harness: Puku CLI (`.puku-cli/settings.local.json` allows `puku-cli mcp:*`); model not determinable from here. Windows host, Node v24, conda present.
Project `.mcp.json` (untracked in git): filesystem, context7 (remote HTTP), github, sequential-thinking, playwright. `vision` is NOT in this file (must be user-level config; untouched, unverified).
No CLAUDE.md, no docs/, no requirements/pyproject. Git working tree has many pre-existing uncommitted changes/deletions (configs, data/splits, results) — left alone.

## MCP servers
| Server | Status | Notes |
|---|---|---|
| filesystem | VERIFIED (sandbox, 14 tools) | scoped to project dir only; unchanged |
| sequential-thinking | VERIFIED (sandbox, 1 tool) | unchanged; marginal value over native reasoning — candidate to remove |
| context7 | REQUIRES USER ACTION | remote https://mcp.context7.com/mcp unreachable from sandbox (proxy 403), so untested. Works without key; free key gives higher limits. Tools: resolve-library-id, query-docs |
| github | REQUIRES USER ACTION | `@modelcontextprotocol/server-github` is DEPRECATED on npm (last 2025.4.8). Needs GITHUB_PERSONAL_ACCESS_TOKEN env var. Consider official github/github-mcp-server; not swapped without your approval |
| playwright | INSTALLED (pre-existing), not tested | not needed for core thesis work; candidate to remove |
| git (NEW) | INSTALLED + VERIFIED (sandbox, 12 tools, git_log read OK) | `uvx mcp-server-git`, pinned to project repo. Needs `uv` on Windows. It exposes WRITE tools (git_commit/add/reset/checkout): keep permission prompts on or add deny rules |
| fetch (NEW) | INSTALLED + VERIFIED (sandbox, tool: fetch) | `uvx mcp-server-fetch`; use for arXiv/Crossref API URLs and docs pages |
| vision | NOT VISIBLE | preserved; check with `puku-cli mcp list` |

Note: npm `mcp-server-git` is a security placeholder — the correct package is the PyPI one used above.

## Skills / plugins
| Candidate | Status | Notes |
|---|---|---|
| obra/superpowers | REQUIRES USER ACTION | Legit upstream (MIT). Documented installs cover Claude Code and many CLIs, Puku is not listed; try `/plugin install superpowers@claude-plugins-official` only if Puku supports plugins |
| anthropics/skills | REQUIRES USER ACTION | Legit; I did not inspect individual skills. docx/pdf/pptx/xlsx are source-available. Relevant at most: pdf (reading papers) |
| Serena (oraios/serena) | REQUIRES USER ACTION | Legit, MIT, active. Official: `uv tool install -p 3.13 serena-agent`, `serena init`, then configure client launch command. README says do NOT install via marketplace. Not added to .mcp.json (unverified on your machine) |
| arXiv MCP (arxiv-mcp-server) | SKIPPED | Inconsistent results (PyPI 0.1.0 vs 0.8.2, differing entry points) -> identity/version unclear. Use fetch against export.arxiv.org instead |
| OmniRoute | SKIPPED | Probably github.com/diegosouzapw/OmniRoute, an API gateway to many providers; identity only from web search, security concerns raised in coverage, and not a thesis need |
| Caveman | SKIPPED | Likely JuliusBrussee/caveman (terse-output skill). Reported savings modest; terse style hurts thesis writing/review quality |
| "Context Window", "Caveman Context 7" | UNVERIFIED | No identifiable upstream; not installed. Tell me the repo URLs if you meant specific ones |
| Research-specific skills (lit review, PyG, geospatial, stats) | NOT DONE | Not searched/vetted yet; no installs |

## Files changed/created (all in project folder)
- `.mcp.json` (added git, fetch) — backup `.mcp.json.bak-before-setup`
- `CLAUDE.md` (thesis operating rules; confirm Puku reads it, else copy to its equivalent)
- `docs/README.md, experiment_registry.md, decision_log.md, known_issues.md, research_log.md, setup_report.md`
No data, checkpoints, results, or source code touched.

## Rollback
`mv .mcp.json.bak-before-setup .mcp.json`; delete `CLAUDE.md` and `docs/`.

## Your next steps (in Puku)
1. `puku-cli mcp list` then `puku-cli mcp doctor` — confirm git/fetch/context7/filesystem connect and `vision` still works; confirm `uv --version` works on Windows (`pip install uv` if not).
2. Set GITHUB_PERSONAL_ACCESS_TOKEN as an environment variable if you use github MCP.
3. Decide on Serena and Superpowers per above.
4. Later: audit pass using the CLAUDE.md checklist, writing findings into `docs/known_issues.md`.
