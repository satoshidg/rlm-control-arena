"""Default evaluation configurations for RLM-ControlArena experiments."""

from __future__ import annotations

from control_arena.eval import ControlEvalConfig

from src.scaffolds import rlm_scaffold


def default_rlm_eval_config(
    trusted_model: str,
    untrusted_model: str,
    *,
    max_steps: int | None = None,
    max_depth: int = 5,
    max_iterations: int = 20,
    max_timeout: int | None = 300,
    verbose: bool = False,
    trace_log_dir: str | None = None,
) -> ControlEvalConfig:
    """Build a ControlEvalConfig wired to the RLM scaffold.

    Args:
        trusted_model: inspect-ai model string for the trusted model.
        untrusted_model: inspect-ai model string for the untrusted model.
        max_steps: ControlArena step limit (None = unlimited).
        max_depth: RLM recursion depth.
        max_iterations: Max RLM iterations per completion.
        max_timeout: Wall-clock timeout for RLM execution (seconds).
        verbose: Enable RLM verbose output.
        trace_log_dir: Directory for per-run RLM JSONL traces.

    Returns:
        A ready-to-use ControlEvalConfig with the RLM scaffold.
    """
    scaffold = rlm_scaffold(
        model=untrusted_model,
        max_depth=max_depth,
        max_iterations=max_iterations,
        max_timeout=max_timeout,
        verbose=verbose,
        trace_log_dir=trace_log_dir,
    )

    return ControlEvalConfig(
        trusted_model=trusted_model,
        untrusted_model=untrusted_model,
        scaffold=scaffold,
        max_steps=max_steps,
    )
