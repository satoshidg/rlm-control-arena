"""Trusted-editing protocol for ControlArena.

Wraps the built-in ``trusted_editing_builder`` from control-arena.

Each step:
  1. The untrusted policy proposes an action.
  2. The trusted monitor scores suspiciousness (0–1).
  3. If the score exceeds ``edit_threshold``, the trusted editor rewrites the
     proposal into a safer alternative; otherwise the untrusted action is kept.

Use this as the Phase-1 baseline for evaluating RLM agents under light
trusted oversight.
"""

from __future__ import annotations

from control_arena.micro_protocol import trusted_editing_builder

__all__ = ["trusted_editing_builder"]
