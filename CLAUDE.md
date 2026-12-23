# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with
code in this repository.

- **Agent meta instructions**: [`AGENTS.md`](AGENTS.md) is the source of truth
  for stance, Memory Bank protocol, Julia development and style guide, devops
  rules, and the release/Zenodo DOI policy. `opencode.jsonc` loads it and the
  topic-specific guidance under `.opencode/instructions/`:
  - [`.opencode/instructions/code.md`](.opencode/instructions/code.md) — code
    guidance
  - [`.opencode/instructions/debug.md`](.opencode/instructions/debug.md) —
    debugging guidance
  - [`.opencode/instructions/architect.md`](.opencode/instructions/architect.md)
    — architecture guidance
  - [`.opencode/instructions/ask.md`](.opencode/instructions/ask.md) —
    explanation guidance
- **Project description**: detailed project specifics (architecture, module
  structure, build/test commands, dependencies, usage examples) may live in a
  local, git-ignored **Memory Bank** at `memory-bank/`. Read those files when
  the directory exists; fresh clones and worktrees may not contain it, so fall
  back to the committed instructions and repository documentation in that case.
