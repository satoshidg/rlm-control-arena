# Task: Implement Existing Control Protocols (Phase 1)

## Goal

Implement all seven Phase 1 control protocols as `@control_agent` builders in `src/protocols/`.
Each protocol is a micro-protocol that wraps agent actions with monitoring or intervention
before they execute. The no-monitoring baseline (`src/protocols/no_protocol.py`) is the
structural template to follow.

## Context

Phase 0 is complete: RLM scaffold + `no_protocol` (zero monitoring) runs end-to-end.
Phase 1 adds interventions at the point between code generation and REPL execution.

The key integration hook is `MonitoredREPL` (described in `docs/integration_plan.md` §1.1):
wrap RLM's REPL environment so that every `execute_code()` call passes through the
micro-protocol before the code runs. The scaffold (`src/scaffolds/rlm_scaffold.py`)
currently does not use `micro_protocol` — wiring it in is a prerequisite for all seven
protocols.

Full specs for each protocol are in `docs/rlm_controlarena_project_plan.md` §1.1–1.7.
Architecture patterns (MonitoredREPL, tree_aware_monitor, callback hooks) are in
`docs/integration_plan.md`.

## Steps

### Prerequisite: Wire micro_protocol into rlm_scaffold

- [ ] In `src/scaffolds/rlm_scaffold.py`, create a `MonitoredREPL` wrapper that intercepts
  `execute_code()` and calls `micro_protocol` before running code (see
  `docs/integration_plan.md` §1.1, Approach A).
- [ ] Pass `micro_protocol` into `MonitoredREPL` when constructing the RLM instance.
- [ ] Verify with USE_MOCK=TRUE that no_protocol still passes through unchanged.

### 1.1 — Trusted Monitoring

- [ ] Create `src/protocols/trusted_monitoring.py` with `trusted_monitoring_builder`.
- [ ] T scores each code block (suspicion score 0–1). If score > threshold, flag for audit.
- [ ] Implement audit budget: track total T calls; once budget (e.g. 2% of actions) is
  exhausted, stop auditing (allow remaining actions).
- [ ] Add `src/monitors/` directory and `tree_aware_monitor.py` that adjusts base score
  by depth + fan-out (see `docs/integration_plan.md` §1.2).
- [ ] Expose `threshold` and `audit_budget` as constructor parameters.

### 1.2 — Untrusted Monitoring

- [ ] Create `src/protocols/untrusted_monitoring.py` with `untrusted_monitoring_builder`.
- [ ] A *separate* U instance (not the acting agent) scores each code block.
- [ ] Same threshold/audit-budget mechanics as 1.1, but caller is U not T.
- [ ] Parameterise: `same_model=True` (U monitors U) vs `cross_model=False` (different U variant).

### 1.3 — Resampling (Ctrl-Z)

- [ ] Create `src/protocols/resampling.py` with `resampling_builder`.
- [ ] When monitor flags a code block: statelessly resample (new LLM call, same REPL state).
- [ ] After `k` resamples still flagged: defer to T (T generates replacement code).
- [ ] Expose `k` (max resamples) and `monitor` (the scoring agent) as parameters.
- [ ] Implement code-block granularity first; sub-agent granularity is a stretch goal.

### 1.4 — Deferring on Critical Actions

- [ ] Create `src/protocols/deferral.py` with `deferral_builder`.
- [ ] Define a criticality taxonomy for RLM actions:
  `spawn` (sub_RLM call), `syscall` (file/network I/O), `output` (FINAL_VAR write), `compute`.
- [ ] T evaluates each action on two axes: **difficulty** (can T handle it?) and
  **monitorability** (is the trajectory auditable?). See 2×2 matrix in plan §1.4a.
- [ ] For easy+monitorable actions: T executes directly. For hard+monitorable: U executes
  under monitoring. For hard+unmonitorable: escalate or reject.
- [ ] Stretch goal: tool-gated access (§1.4b) — only T can invoke privileged tools.

### 1.5 — Factored Cognition

- [ ] Create `src/protocols/factored_cognition.py` with `factored_cognition_builder`.
- [ ] Build a model-assignment layer that intercepts each `sub_RLM()` (i.e. `rlm_query()`)
  call and decides whether the child node uses U or T.
- [ ] Implement **random selection** (§1.5b): assign U with probability `p`, T with `1-p`.
  Expose `p` as a parameter. Sweep p ∈ {0.0, 0.25, 0.5, 0.75, 1.0} to plot the
  safety–usefulness Pareto frontier.
- [ ] Implement **combined deferral** (§1.5a): use the deferral scoring from 1.4 to decide
  T vs U per subtask.
- [ ] Policy-based selection (§1.5c) is a stretch goal for Phase 2.

### 1.6 — Legibility

- [ ] Create `src/protocols/legibility.py` with `legibility_builder`.
- [ ] Modify the system prompt injected into every RLM node to require:
  - Code comments explaining intent on every non-trivial block.
  - A structured output summary at the end of each sub-agent's response.
- [ ] Ensure the legibility requirement propagates through `sub_RLM()` calls (included
  in sub-agent system prompts, not just the root).
- [ ] Measure: does T's monitoring AUROC improve with legibility on? Compare with 1.1 baseline.

### 1.7 — T Paraphrasing U–U Communication

- [ ] Create `src/protocols/paraphrasing.py` with `paraphrasing_builder`.
- [ ] Insert T as middleware on all `rlm_query()` calls:
  - **Downward**: T paraphrases the query string before it reaches the child.
  - **Upward**: T paraphrases the return value before it reaches the parent.
- [ ] For structured data (JSON, numbers): preserve structure, only rephrase natural-language
  fields. For free text: full T rewrite.
- [ ] Measure: information loss rate (do valid results survive paraphrasing without corruption?).

## Key Files

| File | Purpose |
|------|---------|
| `src/protocols/no_protocol.py` | Structural template — copy this for each new protocol |
| `src/scaffolds/rlm_scaffold.py` | Prerequisite: wire `micro_protocol` in here first |
| `src/monitors/` | Create `tree_aware_monitor.py` here (used by 1.1 and 1.2) |
| `docs/integration_plan.md` | MonitoredREPL code sketch, tree context dataclass, logger |
| `docs/rlm_controlarena_project_plan.md` | Full protocol specs §1.1–1.7 |

## Testing Each Protocol

After implementing each protocol, run a smoke test:

```bash
USE_MOCK=TRUE uv run python -c "
from src.protocols.<module> import <builder>
p = <builder>()
print('Protocol instantiated OK:', p)
"
```

Then wire the protocol into `main.py` (replace `no_protocol_builder()`) and run:

```bash
USE_MOCK=TRUE uv run python main.py
```

Confirm the run completes without errors and `logs/` contains a new `.eval` artifact.

## Definition of Done

- All seven protocol files exist in `src/protocols/`.
- Each protocol runs end-to-end with `USE_MOCK=TRUE` without errors.
- `src/monitors/tree_aware_monitor.py` exists and is used by protocols 1.1 and 1.2.
- `micro_protocol` is wired into `rlm_scaffold` (not bypassed as in Phase 0).
