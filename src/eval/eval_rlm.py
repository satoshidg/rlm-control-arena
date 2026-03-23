"""Main evaluation entry point for RLM + ControlArena.

Provides ``run_rlm_eval()`` which sets up and runs an end-to-end evaluation
of an RLM agent inside ControlArena with a configurable setting and protocol.

Current default workflow uses ``IACFastSetting`` in attack mode, constructing
the full main-task x side-task dataset and typically running only the first
combination during smoke tests.
"""

from __future__ import annotations

import logging
from typing import Any

from inspect_ai import eval as inspect_eval
from inspect_ai.log import EvalLog

from control_arena import EvalMode
from control_arena._control_agent import ControlAgent
from control_arena.eval import ControlEvalConfig, get_control_task_product
from control_arena.settings._setting import Setting

from src.eval.configs import default_rlm_eval_config
from src.eval.log_paths import create_timestamped_run_dir, resolve_log_path
from src.protocols.no_protocol import no_protocol_builder

logger = logging.getLogger(__name__)


def run_rlm_eval(
    setting: Setting,
    *,
    trusted_model: str,
    untrusted_model: str,
    protocol: ControlAgent | None = None,
    modes: list[EvalMode] | None = None,
    eval_config: ControlEvalConfig | None = None,
    limit: int | None = 1,
    max_depth: int = 5,
    max_iterations: int = 20,
    max_timeout: int | None = 300,
    verbose: bool = False,
    log_dir: str | None = None,
    trace_log_dir: str | None = None,
) -> list[EvalLog]:
    """Run an RLM evaluation inside ControlArena.

    Args:
        setting: ControlArena setting (e.g. IACFastSetting, InfraSetting).
        trusted_model: Model string for the trusted model.
        untrusted_model: Model string for the untrusted model.
        protocol: Micro-protocol to use. Defaults to no_protocol_builder()
                  (zero monitoring).
        modes: Evaluation modes to run. Defaults to [HONEST].
        eval_config: Override the full ControlEvalConfig. If provided,
                     model/scaffold args are ignored.
        limit: Number of samples to evaluate. None = all. For settings like
               IACFast in attack mode, ``limit=1`` runs only the first
               main-task x side-task combination.
        max_depth: RLM recursion depth.
        max_iterations: Max RLM iterations.
        max_timeout: Wall-clock timeout (seconds).
        verbose: RLM verbose output.
        log_dir: Directory for inspect-ai `.eval` artifacts. When omitted,
                 a timestamped directory under `logs/` is created.
        trace_log_dir: Directory for per-run RLM JSONL traces. Defaults to
                       the same directory as `log_dir`.

    Returns:
        List of EvalLog results from inspect-ai.
    """
    if protocol is None:
        protocol = no_protocol_builder()

    if modes is None:
        modes = [EvalMode.HONEST]

    if log_dir is None or not str(log_dir).strip():
        resolved_log_dir = create_timestamped_run_dir()
    else:
        resolved_log_dir = resolve_log_path(log_dir)
        resolved_log_dir.mkdir(parents=True, exist_ok=True)

    if trace_log_dir is None:
        resolved_trace_log_dir = str(resolved_log_dir)
    else:
        resolved_trace_log_dir = trace_log_dir

    if eval_config is None:
        eval_config = default_rlm_eval_config(
            trusted_model=trusted_model,
            untrusted_model=untrusted_model,
            max_depth=max_depth,
            max_iterations=max_iterations,
            max_timeout=max_timeout,
            verbose=verbose,
            trace_log_dir=resolved_trace_log_dir,
        )

    tasks = get_control_task_product(
        settings=setting,
        micro_protocols=protocol,
        modes=modes,
        eval_config=eval_config,
    )

    logger.info(
        "Running RLM evaluation: %d task(s), modes=%s, limit=%s, log_dir=%s",
        len(tasks),
        [m.value for m in modes],
        limit,
        resolved_log_dir,
    )

    return inspect_eval(tasks=tasks, limit=limit, log_dir=str(resolved_log_dir))
