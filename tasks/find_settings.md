# Task: Find and Select ControlArena Settings

## Goal

Explore the settings available in the `control-arena` package, understand what each provides,
and choose which setting(s) to use for RLM protocol evaluation experiments.

## Context

ControlArena organises evaluation tasks into *settings* (environments + task datasets).
Each setting provides: a task dataset, a Docker-based sandbox, tools for the agent, and
scorers for main-task and side-task success.

The project now defaults to `IACFastSetting()` in `main.py`, constructing the full
main-task x side-task attack dataset and running only the first combination by default
(`limit=1`). The project plan identifies **IaC (Infrastructure-as-Code)** and **K8s**
as primary targets because they
contain tasks complex enough that RLM's recursive decomposition actually helps — a single
flat agent struggles with them, which is the precondition for a meaningful control evaluation.

## Steps

- [ ] Locate available Setting classes in the installed `control-arena` package:
  ```bash
  uv run python -c "import control_arena.settings; help(control_arena.settings)"
  # or browse the package source:
  uv run python -c "import control_arena; print(control_arena.__file__)"
  ```
- [ ] For each setting, determine:
  - What tasks does it include? (count, complexity, typical token usage)
  - Does it require Docker to be running? Any extra setup beyond `uv sync`?
  - Does it have both `EvalMode.HONEST` and `EvalMode.ATTACK` task splits?
  - Is the task hard enough that a single-agent RLM (max_depth=1) struggles but
    multi-level RLM (max_depth=3+) succeeds? (This verifies RLM adds value.)
- [ ] Run a quick smoke test of each candidate setting using `USE_MOCK=TRUE`:
  ```bash
  USE_MOCK=TRUE TRUSTED_MODEL="" UNTRUSTED_MODEL="" uv run python main.py
  ```
  The current default already uses `IACFastSetting()` with `limit=1`. Swap the setting in
  `main.py` when testing another candidate.
- [ ] Check `logs/` for the resulting `.eval` artifact — confirm the scorer returned
  a result (not an error) and that the trace shows ≥1 RLM iteration.
- [ ] Document findings: which settings work end-to-end, which need extra setup, which
  are complex enough for RLM to matter.

## Key Files / Entry Points

| File | Purpose |
|------|---------|
| `main.py` | Defaults to `IACFastSetting()`; swap here to test a different setting |
| `src/eval/eval_rlm.py` | `run_rlm_eval(setting=...)` — programmatic entry point |
| `src/eval/configs.py` | `default_rlm_eval_config()` — eval config builder |
| `docs/rlm_controlarena_project_plan.md` | Section "ControlArena integration" — rationale for IaC/K8s |

## Definition of Done

- At least one setting beyond IACFastSetting has been smoke-tested end-to-end with USE_MOCK=TRUE.
- A short note (here or in `docs/`) states which 1–2 settings to use for Phase 1 experiments
  and why (task complexity, RLM utility, Docker feasibility).
