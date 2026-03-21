"""Evaluation entry points and configs for RLM-ControlArena."""

from src.eval.configs import default_rlm_eval_config
from src.eval.eval_rlm import run_rlm_eval

__all__ = ["default_rlm_eval_config", "run_rlm_eval"]
