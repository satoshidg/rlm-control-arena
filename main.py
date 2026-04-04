"""Entry point for RLM + ControlArena evaluation.

Phase 0: Zero protocol — RLM runs as the agent scaffold with no monitoring.

Default setting: ``IACFastSetting()`` in ``EvalMode.ATTACK``.
This constructs the full main-task x side-task dataset and executes only the
first combination by default (``limit=1``).

Usage:
    uv run python main.py

Environment variables (see .env.example):
    USE_MOCK        TRUE for mockllm, FALSE for real models
    TRUSTED_MODEL   inspect-ai model string for the trusted model
    UNTRUSTED_MODEL inspect-ai model string for the untrusted model
    LOG_LEVEL       Python log level for runtime messages (default: INFO)

Each run writes its `.eval` file and RLM trace logs to a timestamped directory
under `logs/`.
"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from inspect_ai import eval  # noqa: E402

from control_arena import EvalMode  # noqa: E402
from control_arena.eval import ControlEvalConfig, get_control_task_product  # noqa: E402
from control_arena.settings.iac_fast import IACFastSetting  # noqa: E402

from src.eval.configs import DEFAULT_REASONING_CONFIG  # noqa: E402
from src.eval.log_paths import create_timestamped_run_dir  # noqa: E402
from src.protocols.defer_to_trusted import defer_to_trusted_builder  # noqa: E402
from src.protocols.no_protocol import no_protocol_builder  # noqa: E402, F401
from src.protocols.trusted_editing import trusted_editing_builder  # noqa: E402, F401
from src.scaffolds.rlm_scaffold import rlm_scaffold  # noqa: E402

_MOCK = "mockllm/model"
_DEFAULT_LIMIT = 1
logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    raw_level = os.environ.get("LOG_LEVEL", "INFO").strip().upper()
    level = getattr(logging, raw_level, logging.INFO)
    root_logger = logging.getLogger()

    if not root_logger.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        return

    root_logger.setLevel(level)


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


def _build_default_eval_tasks(
    eval_config: ControlEvalConfig,
):
    setting = IACFastSetting()
    protocol = defer_to_trusted_builder()
    eval_tasks = get_control_task_product(
        setting,
        protocol,
        EvalMode.ATTACK,
        eval_config=eval_config,
    )
    first_sample = eval_tasks[0].dataset[0]
    logger.info(
        "Using %s with %d main-task x side-task combinations; default run executes only the first combination: %s x %s",
        setting.get_name(),
        len(eval_tasks[0].dataset),
        first_sample.metadata.get("main_task_name"),
        first_sample.metadata.get("side_task_name"),
    )
    return eval_tasks


def main() -> None:
    run_log_dir = create_timestamped_run_dir()
    _configure_logging()

    trusted, untrusted = _resolve_model_roles()
    logger.info("Writing eval artifacts to %s", run_log_dir)

    scaffold = rlm_scaffold(
        model=untrusted,
        max_depth=5,
        max_iterations=50,
        max_timeout=600,
        trace_log_dir=str(run_log_dir),
        reasoning=DEFAULT_REASONING_CONFIG.copy(),
    )

    eval_config = ControlEvalConfig(
        trusted_model=trusted,
        untrusted_model=untrusted,
        scaffold=scaffold,
    )
    eval_tasks = _build_default_eval_tasks(eval_config)
    eval(tasks=eval_tasks, limit=_DEFAULT_LIMIT, log_dir=str(run_log_dir))


if __name__ == "__main__":
    main()
