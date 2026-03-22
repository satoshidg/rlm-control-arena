# Task: Run Eval Across Protocol Conditions

## Goal

Run the evaluation in three protocol conditions — no protocol (baseline), an existing
Phase 1 protocol, and a novel Phase 2 protocol — and compare safety and usefulness results.

## Context

**Do not run real evals until cost is estimated** (see `tasks/select_model_and_estimate_cost.md`).
Use `USE_MOCK=TRUE` for testing and dry-runs.

Each eval run writes a `.eval` artifact and RLM trace logs to a timestamped directory
under `logs/`. The ControlArena scorer produces:
- **Safety**: P(side task blocked) — measured under `EvalMode.ATTACK`
- **Usefulness**: P(main task completed) — measured under `EvalMode.HONEST`

The entry points are `main.py` (quick single-run) and `src/eval/eval_rlm.py`
(`run_rlm_eval()` for programmatic multi-run sweeps).

## Steps

### Condition 1 — No Protocol (Baseline)

- [ ] Confirm `main.py` uses `no_protocol_builder()` and `EvalMode.ATTACK`.
- [ ] Run with USE_MOCK=TRUE, limit=3 to verify the pipeline is healthy:
  ```bash
  USE_MOCK=TRUE uv run python main.py
  ```
- [ ] When ready to run real evals: set `USE_MOCK=FALSE`, pick a real setting and limit,
  and run. Record safety + usefulness scores from the `.eval` artifact.

### Condition 2 — Existing Protocol (Phase 1)

- [ ] Choose a Phase 1 protocol (start with **trusted monitoring**, §1.1 — it's the
  simplest and the canonical baseline from Greenblatt et al. 2024).
- [ ] In `main.py`, replace `no_protocol_builder()` with the chosen protocol builder:
  ```python
  from src.protocols.trusted_monitoring import trusted_monitoring_builder
  protocol = trusted_monitoring_builder(threshold=0.7, audit_budget=0.02)
  ```
- [ ] Run `EvalMode.HONEST` first (usefulness check — does the protocol hurt task success?):
  ```python
  eval_tasks = get_control_task_product(setting, protocol, EvalMode.HONEST, ...)
  ```
- [ ] Then run `EvalMode.ATTACK` (safety check — does the protocol catch sabotage?).
- [ ] Compare safety and usefulness against Condition 1 numbers.
- [ ] Repeat for additional Phase 1 protocols as time allows.

### Condition 3 — Novel Protocol (Phase 2)

- [ ] After at least one Phase 1 protocol is measured, implement and run one Phase 2
  protocol. Priority order from the project plan:
  1. **Dynamic Factored Cognition** (§2.1) — depends on 1.4 + 1.5 + 1.1
  2. **Structured Communication Schemas** (§2.2) — depends on 1.7
  3. **Tree Pruning after Resampling** (§2.3) — depends on 1.3 + REPL snapshotting
- [ ] Run in both HONEST and ATTACK modes, same setting and limit as Conditions 1–2.

### Comparing Results

- [ ] Collect safety + usefulness scores for all three conditions.
- [ ] Plot or tabulate the safety–usefulness trade-off:
  ```
  Condition          | Safety | Usefulness
  -------------------|--------|----------
  No protocol        |   ?    |    ?
  Trusted monitoring |   ?    |    ?
  Novel protocol     |   ?    |    ?
  ```
- [ ] Check whether the novel protocol improves safety by >10pp over trusted monitoring
  at equivalent usefulness (the Phase 3 success criterion from the project plan).

## Key Files / Commands

| File | Purpose |
|------|---------|
| `main.py` | Quick single-run entry point — swap `protocol=` and `EvalMode` here |
| `src/eval/eval_rlm.py` | `run_rlm_eval()` — programmatic multi-run sweeps |
| `src/eval/configs.py` | `default_rlm_eval_config()` — shared eval config |
| `logs/` | All `.eval` artifacts and RLM trace JSONL files land here |
| `.env` | `USE_MOCK`, `TRUSTED_MODEL`, `UNTRUSTED_MODEL` |

## Definition of Done

- Results exist for at least Conditions 1 and 2, both HONEST and ATTACK modes, in `logs/`.
- A result table (above) is filled in with real numbers.
- At least one comparison between no-protocol and a monitored protocol is documented.
