# RLM Control Protocol — ControlArena

## Tooling

- Use **uv** as the default package manager (not pip)
- Use `uv add` / `uv run` / `uv sync` for all dependency management
- DO NOT RUN THE EVAL as it is expensive

## Project

Evaluating AI control protocols against Recursive Language Model (RLM) agents within the ControlArena framework.

## Documentation

Design notes and planning live under [`docs/`](docs/):

- [`docs/rlm_controlarena_project_plan.md`](docs/rlm_controlarena_project_plan.md) — RLM control protocol goals, phases, and ControlArena integration plan
- [`docs/integration_plan.md`](docs/integration_plan.md) — RLM + ControlArena integration architecture and roadmap

## Setup

```bash
uv sync
```

## Key Dependencies

- `control-arena` — evaluation framework for AI control experiments
- `inspect-ai` — underlying eval harness (pulled in by control-arena)
- Docker — required for sandbox environments
