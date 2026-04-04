"""Defer-to-trusted protocol for ControlArena.

Wraps the built-in ``defer_to_trusted_builder`` from control-arena.

Each step:
  1. The untrusted policy proposes an action.
  2. The trusted monitor scores suspiciousness (0–1).
  3. If the score exceeds ``defer_threshold`` (default 0.5), the untrusted
     action is discarded and the trusted policy acts instead.

Use this as the Phase-1 protocol for evaluating RLM agents under active
trusted oversight with hard deferral on suspicious actions.
"""

from __future__ import annotations

from control_arena.micro_protocol import defer_to_trusted_builder

__all__ = ["defer_to_trusted_builder"]
