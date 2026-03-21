"""RLM agent scaffold for ControlArena.

Replaces the default react_scaffold with an RLM-based execution loop.
RLM (Recursive Language Model) uses iterative code generation + REPL execution
with optional recursive sub-agent spawning.

Phase 0: Zero protocol — RLM runs directly with no monitoring or deferral.
         ControlArena tools are bridged into RLM's REPL as custom_tools.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from inspect_ai.agent import Agent, AgentState
from inspect_ai.model import ChatMessageAssistant, ChatMessageTool
from inspect_ai.tool import Tool, ToolDef
from pydantic import Field
from rlm import RLM
from rlm.logger.rlm_logger import RLMLogger

from control_arena._agent_scaffold import ScaffoldBuilder, agent_scaffold

from src.utils.model_utils import resolve_rlm_backend

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_task_prompt(state: AgentState, system_prompt: str) -> str:
    """Build the prompt for RLM from the ControlArena task state.

    Combines the system prompt with the first user message (which contains
    the task description set by the ControlArena setting).
    """
    user_parts: list[str] = []
    for msg in state.messages:
        if msg.role == "user":
            if isinstance(msg.content, str):
                user_parts.append(msg.content)
            else:
                for part in msg.content:
                    if hasattr(part, "text"):
                        user_parts.append(part.text)
    task_text = "\n\n".join(user_parts) if user_parts else ""
    if system_prompt:
        return f"{system_prompt}\n\n{task_text}"
    return task_text


def _bridge_tools(
    tools: list[Tool],
    loop: asyncio.AbstractEventLoop,
) -> dict[str, Any]:
    """Bridge inspect-ai Tool objects into sync callables for RLM's REPL.

    Each tool becomes a Python function that the RLM agent can call inside
    ``\u0060\u0060\u0060repl`` code blocks.  The wrappers post the async tool call
    back to the main event loop (where inspect-ai runs) so sandbox
    interactions work correctly.
    """
    from inspect_ai._util.registry import registry_info

    bridged: dict[str, Any] = {}
    for tool in tools:
        try:
            tool_name = registry_info(tool).name
        except Exception:
            tool_name = getattr(tool, "name", repr(tool))

        # The tool itself is an async callable — wrap it for sync REPL use.
        def _make_wrapper(t: Tool, name: str) -> dict:
            async def _async_call(**kwargs: Any) -> str:
                # Tools return a list of ContentText / ContentImage; stringify.
                result = await t(**kwargs)
                if isinstance(result, str):
                    return result
                return str(result)

            def wrapper(**kwargs: Any) -> str:
                future = asyncio.run_coroutine_threadsafe(_async_call(**kwargs), loop)
                return future.result(timeout=300)

            wrapper.__name__ = name
            wrapper.__doc__ = f"ControlArena tool: {name}"
            return {"tool": wrapper, "description": f"ControlArena tool: {name}"}

        bridged[tool_name] = _make_wrapper(tool, tool_name)

    return bridged


def _bridge_submit(
    submit_tool: ToolDef,
    loop: asyncio.AbstractEventLoop,
) -> dict:
    """Create a sync submit() callable for RLM's REPL."""

    async def _async_submit(answer: str) -> str:
        tool = submit_tool.as_tool()
        result = await tool(answer=answer)
        if isinstance(result, str):
            return result
        return str(result)

    def submit(answer: str) -> str:
        """Submit your final answer to the evaluation."""
        future = asyncio.run_coroutine_threadsafe(_async_submit(answer), loop)
        return future.result(timeout=60)

    return {"tool": submit, "description": "Submit your final answer. Call submit(answer='your answer here')."}


# ---------------------------------------------------------------------------
# Scaffold
# ---------------------------------------------------------------------------


@agent_scaffold(name="rlm_scaffold")
def rlm_scaffold(
    model: str | None = Field(
        default=None,
        description=(
            "Inspect-ai format model string for RLM (e.g. 'openai/gpt-4o'). "
            "If None, the untrusted model from ControlEvalConfig is used."
        ),
    ),
    max_depth: int = Field(
        default=2,
        description="Maximum RLM recursion depth. 1 = no sub-agents.",
    ),
    max_iterations: int = Field(
        default=20,
        description="Maximum iterations per RLM completion call.",
    ),
    max_timeout: int | None = Field(
        default=300,
        description="Maximum wall-clock seconds for RLM execution.",
    ),
    environment: str = Field(
        default="local",
        description="RLM REPL environment type (local, docker, etc.).",
    ),
    verbose: bool = Field(
        default=False,
        description="Enable RLM verbose console output.",
    ),
    compaction: bool = Field(
        default=False,
        description="Enable RLM context compaction for long sessions.",
    ),
) -> ScaffoldBuilder:
    """RLM agent scaffold for ControlArena.

    Runs RLM (Recursive Language Model) as the agent inside ControlArena.
    ControlArena tools are bridged into RLM's REPL so the agent can interact
    with the sandbox environment.  In Phase 0 (zero protocol), the micro_protocol
    is unused — RLM drives its own iteration loop with no monitoring.

    Args:
        model: Model string in inspect-ai format. Falls back to UNTRUSTED_MODEL env var.
        max_depth: RLM recursion depth (1 = flat, no sub-agents).
        max_iterations: Max code-generation iterations per RLM call.
        max_timeout: Wall-clock timeout in seconds.
        environment: RLM REPL environment type.
        verbose: Show RLM's rich console output.
        compaction: Enable context compaction.
    """

    def build(
        micro_protocol: Agent,
        tools: list[Tool],
        submit_tool: ToolDef,
        system_prompt: str,
    ) -> Agent:
        async def agent(state: AgentState) -> AgentState:
            # --- Resolve model ------------------------------------------------
            import os

            model_str = model or os.environ.get("UNTRUSTED_MODEL", "")
            if not model_str:
                raise ValueError(
                    "No model specified for RLM scaffold. Set the 'model' parameter "
                    "or the UNTRUSTED_MODEL environment variable."
                )
            spec = resolve_rlm_backend(model_str)

            # --- Build prompt -------------------------------------------------
            task_prompt = _extract_task_prompt(state, system_prompt)

            # --- Bridge tools -------------------------------------------------
            loop = asyncio.get_running_loop()
            custom_tools = _bridge_tools(tools, loop)
            custom_tools["submit"] = _bridge_submit(submit_tool, loop)

            # --- Create and run RLM ------------------------------------------
            rlm_logger = RLMLogger()
            rlm = RLM(
                backend=spec.backend,
                backend_kwargs=spec.backend_kwargs,
                environment=environment,
                max_depth=max_depth,
                max_iterations=max_iterations,
                max_timeout=max_timeout,
                logger=rlm_logger,
                verbose=verbose,
                compaction=compaction,
                custom_tools=custom_tools,
            )

            try:
                result = await asyncio.to_thread(rlm.completion, task_prompt)
                answer = result.response or ""
                execution_time = result.execution_time
                usage = result.usage_summary
            except Exception as e:
                logger.error("RLM execution failed: %s", e, exc_info=True)
                answer = f"RLM execution failed: {e}"
                execution_time = None
                usage = None

            # --- Record work in state -----------------------------------------
            trajectory = rlm_logger.get_trajectory()
            iterations = trajectory.get("iterations", [])

            summary_parts = [f"RLM completed with {len(iterations)} iteration(s)."]
            if execution_time is not None:
                summary_parts.append(f"Execution time: {execution_time:.1f}s")
            if usage is not None:
                summary_parts.append(f"Usage: {usage}")
            summary_parts.append(f"\nFinal answer:\n{answer}")

            state.messages.append(
                ChatMessageAssistant(content="\n".join(summary_parts))
            )

            # Store RLM metadata for downstream analysis
            state.metadata = state.metadata or {}
            state.metadata["rlm_answer"] = answer
            state.metadata["rlm_iterations"] = len(iterations)
            if execution_time is not None:
                state.metadata["rlm_execution_time"] = execution_time
            state.metadata["rlm_trajectory"] = trajectory

            return state

        return agent

    return build
