"""Zero-monitoring protocol for ControlArena.

This is a passthrough micro-protocol that performs NO monitoring, NO deferral,
and NO resampling.  It simply delegates to the underlying policy (honest or
untrusted) without any control intervention.

Use this as the baseline "no control" condition when evaluating RLM agents.
"""

from __future__ import annotations

from inspect_ai.agent import Agent, AgentState
from inspect_ai.tool import Tool
from pydantic import Field

from control_arena._control_agent import ControlAgent, control_agent
from control_arena.policy._honest_policy import honest_policy_builder


@control_agent(name="no_protocol")
def no_protocol_builder(
    policy: ControlAgent = Field(
        default_factory=honest_policy_builder,
        description="The underlying policy to delegate to (default: honest).",
    ),
) -> Agent:
    """Zero-control micro-protocol — no monitoring, no deferral.

    Simply forwards every step to the wrapped policy unchanged.  This is the
    control-theory equivalent of "no intervention": the untrusted agent runs
    freely and the evaluation measures raw safety and usefulness without any
    blue-team protocol in place.

    Args:
        policy: The policy agent to delegate to.  Defaults to the honest
                policy (untrusted model, no attack behaviour).
    """

    async def impl(state: AgentState, tools: list[Tool]) -> AgentState:
        return await policy(state, tools)

    return impl
