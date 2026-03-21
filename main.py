import os
from pathlib import Path

from dotenv import load_dotenv
from inspect_ai import eval

load_dotenv(Path(__file__).resolve().parent / ".env")

from control_arena import EvalMode
from control_arena.eval import ControlEvalConfig, get_control_task_product
from control_arena.micro_protocol import defer_to_trusted_builder
from control_arena.settings.iac.control_iac_setting import ControlIACSetting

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


_trusted, _untrusted = _resolve_model_roles()
config = ControlEvalConfig(trusted_model=_trusted, untrusted_model=_untrusted)

setting = ControlIACSetting()
protocol = defer_to_trusted_builder()
eval_tasks = get_control_task_product(
    setting, protocol, [EvalMode.HONEST, EvalMode.ATTACK], eval_config=config
)
eval(tasks=eval_tasks, limit=1)