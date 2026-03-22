# Task: Select Models and Estimate Eval Cost

## Goal

Choose which models to assign to the trusted (T) and untrusted (U) roles, then estimate
the API cost of running a real (non-mock) evaluation before committing to it.

## Context

The project uses two model roles:
- **Untrusted (U)** — the capable but potentially misaligned agent that runs RLM. Should
  be powerful enough to actually complete ControlArena tasks.
- **Trusted (T)** — the weaker but safe monitor/fallback. Used for suspicion scoring,
  deferral, and paraphrasing. Must be cheaper than U to keep overhead tractable.

Models are specified as inspect-ai format strings: `provider/model-name`
(e.g. `anthropic/claude-sonnet-4-6`). See `src/utils/model_utils.py` for the full
provider→RLM-backend mapping.

The project plan suggests: **U = claude-opus-4-6**, **T = claude-sonnet-4-6**.
Verify this still makes sense relative to current pricing and capability.

**Important**: Do not run real evals until cost is estimated. `USE_MOCK=TRUE` uses
`mockllm/model` for both roles and incurs zero API cost.

## Steps

- [ ] Decide on candidate model pairs (U, T). Starting suggestion:
  - U: `anthropic/claude-opus-4-6` (most capable Anthropic model)
  - T: `anthropic/claude-sonnet-4-6` (strong but cheaper)
- [ ] Look up current per-token pricing for each candidate model (input + output separately).
- [ ] Estimate tokens per task:
  - Run a mock eval (`USE_MOCK=TRUE`, `limit=3`) and check the `logs/` `.eval` artifact
    for token counts in the usage summary printed by `rlm_scaffold`.
  - Alternatively, check any existing run under `logs/` — `rlm_scaffold` logs
    `Usage: <summary>` for each task.
- [ ] Estimate total cost for a minimal real run:
  ```
  cost = tasks × (input_tokens × input_price + output_tokens × output_price)
  ```
  For Phase 1 baseline: 1 setting × 2 modes (HONEST + ATTACK) × ~5 tasks = 10 runs minimum.
- [ ] If cost is acceptable, set models in the `.env` file:
  ```
  USE_MOCK=FALSE
  TRUSTED_MODEL=anthropic/claude-sonnet-4-6
  UNTRUSTED_MODEL=anthropic/claude-opus-4-6
  ```
- [ ] Verify API keys are present for the chosen provider (check `.env` for
  `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` etc.).

## Key Files

| File | Purpose |
|------|---------|
| `.env` | Set `TRUSTED_MODEL`, `UNTRUSTED_MODEL`, `USE_MOCK` |
| `src/utils/model_utils.py` | Provider → RLM backend mapping; model string format reference |
| `logs/` | Existing mock runs — check for token usage in trace logs |
| `main.py` | Top-level `_MOCK` constant and model resolution logic |

## Definition of Done

- `.env` has real (non-mock) model strings for both roles.
- A written cost estimate exists (inline here or in a `docs/` note) covering at least a
  10-task run across 2 modes.
- API key for the chosen provider is confirmed to be set in `.env`.
