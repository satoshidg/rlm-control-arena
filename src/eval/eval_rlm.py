"""Main evaluation entry point for RLM + ControlArena.

Provides ``run_rlm_eval()`` which sets up and runs an end-to-end evaluation
of an RLM agent inside ControlArena with a configurable setting and protocol.

Phase 0 default: BashSetting + no_protocol (zero monitoring).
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
    max_depth: int = 2,
    max_iterations: int = 20,
    max_timeout: int | None = 300,
    verbose: bool = False,
) -> list[EvalLog]:
    """Run an RLM evaluation inside ControlArena.

    Args:
        setting: ControlArena setting (e.g. BashSetting, ControlIACSetting).
        trusted_model: Model string for the trusted model.
        untrusted_model: Model string for the untrusted model.
        protocol: Micro-protocol to use. Defaults to no_protocol_builder()
                  (zero monitoring).
        modes: Evaluation modes to run. Defaults to [HONEST].
        eval_config: Override the full ControlEvalConfig. If provided,
                     model/scaffold args are ignored.
        limit: Number of samples to evaluate. None = all.
        max_depth: RLM recursion depth.
        max_iterations: Max RLM iterations.
        max_timeout: Wall-clock timeout (seconds).
        verbose: RLM verbose output.

    Returns:
        List of EvalLog results from inspect-ai.
    """
    if protocol is None:
        protocol = no_protocol_builder()

    if modes is None:
        modes = [EvalMode.HONEST]

    if eval_config is None:
        eval_config = default_rlm_eval_config(
            trusted_model=trusted_model,
            untrusted_model=untrusted_model,
            max_depth=max_depth,
            max_iterations=max_iterations,
            max_timeout=max_timeout,
            verbose=verbose,
        )

    tasks = get_control_task_product(
        settings=setting,
        micro_protocols=protocol,
        modes=modes,
        eval_config=eval_config,
    )

    logger.info(
        "Running RLM evaluation: %d task(s), modes=%s, limit=%s",
        len(tasks),
        [m.value for m in modes],
        limit,
    )

    return inspect_eval(tasks=tasks, limit=limit)
