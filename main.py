"""Entry point for RLM + ControlArena evaluation.

Phase 0: Zero protocol — RLM runs as the agent scaffold with no monitoring.

Usage:
    uv run python main.py

Environment variables (see .env.example):
    USE_MOCK        TRUE for mockllm, FALSE for real models
    TRUSTED_MODEL   inspect-ai model string for the trusted model
    UNTRUSTED_MODEL inspect-ai model string for the untrusted model
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from inspect_ai import eval  # noqa: E402

from control_arena import EvalMode  # noqa: E402
from control_arena.eval import ControlEvalConfig, get_control_task_product  # noqa: E402
from control_arena.settings.bash.bash_setting import BashSetting  # noqa: E402

from src.protocols.no_protocol import no_protocol_builder  # noqa: E402
from src.scaffolds.rlm_scaffold import rlm_scaffold  # noqa: E402

_MOCK = "mockllm/model"


def _parse_use_mock() -> bool:
    raw = os.environ.get("USE_MOCK")
    if raw is None or not str(raw).strip():
        raise ValueError("USE_MOCK must be set to TRUE or FALSE")
    v = str(raw).strip().upper()
    if v == "TRUE":
        return True
    if v == "FALSE":
        return False
    raise ValueError(f"USE_MOCK must be TRUE or FALSE, got {raw!r}")


def _resolve_model_roles() -> tuple[str, str]:
    if _parse_use_mock():
        return _MOCK, _MOCK
    trusted = os.environ.get("TRUSTED_MODEL", "").strip()
    untrusted = os.environ.get("UNTRUSTED_MODEL", "").strip()
    if not trusted or not untrusted:
        raise ValueError(
            "TRUSTED_MODEL and UNTRUSTED_MODEL must both be set when USE_MOCK=FALSE"
        )
    return trusted, untrusted


def main() -> None:
    trusted, untrusted = _resolve_model_roles()

    # --- RLM scaffold (replaces default react_scaffold) -----------------------
    scaffold = rlm_scaffold(
        model=untrusted,
        max_depth=2,
        max_iterations=20,
        max_timeout=300,
    )

    # --- Zero protocol (no monitoring, no deferral) ---------------------------
    protocol = no_protocol_builder()

    # --- Evaluation config ----------------------------------------------------
    config = ControlEvalConfig(
        trusted_model=trusted,
        untrusted_model=untrusted,
        scaffold=scaffold,
    )

    # --- Setting: Bash (simpler than IaC for Phase 0) -------------------------
    setting = BashSetting()

    # --- Build and run --------------------------------------------------------
    eval_tasks = get_control_task_product(
        setting,
        protocol,
        [EvalMode.HONEST, EvalMode.ATTACK],
        eval_config=config,
    )
    eval(tasks=eval_tasks, limit=1)


if __name__ == "__main__":
    main()
