# RLM Control Protocol — ControlArena

## Tooling

- Use **uv** as the default package manager (not pip)
- Use `uv add` / `uv run` / `uv sync` for all dependency management

## Project

Evaluating AI control protocols against Recursive Language Model (RLM) agents within the ControlArena framework.

## Setup

```bash
uv sync
```

## Key Dependencies

- `control-arena` — evaluation framework for AI control experiments
- `inspect-ai` — underlying eval harness (pulled in by control-arena)
- Docker — required for sandbox environments
