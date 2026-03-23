#!/usr/bin/env python3
"""Format RLM trace JSONL files for readable CLI output."""

import json
import sys
import textwrap
from pathlib import Path


RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
MAGENTA = "\033[35m"
BLUE = "\033[34m"


def hrule(char="─", width=80):
    return DIM + char * width + RESET


def get_log_root(logs_dir=None):
    return (
        Path(logs_dir).expanduser()
        if logs_dir
        else Path(__file__).resolve().parents[2] / "logs"
    )


def get_run_dirs(logs_dir=None):
    log_root = get_log_root(logs_dir)
    if not log_root.exists():
        raise FileNotFoundError(f"logs directory not found at {log_root}")

    run_dirs = sorted(
        (path for path in log_root.iterdir() if path.is_dir()),
        key=lambda path: path.name,
        reverse=True,
    )
    if not run_dirs:
        raise FileNotFoundError(f"no runs found in {log_root}")

    return run_dirs


def get_trace_path_for_run(run_dir):
    trace_files = sorted(run_dir.rglob("*.jsonl"), key=lambda path: path.name)
    if not trace_files:
        raise FileNotFoundError(f"no JSONL trace files found in {run_dir}")

    return trace_files[0]


def resolve_trace_path(filepath=None):
    if filepath is None:
        return get_trace_path_for_run(get_run_dirs()[0])

    try:
        run_index = int(filepath)
    except ValueError:
        return Path(filepath).expanduser()

    if run_index < 0:
        raise ValueError("run index must be greater than or equal to 0")

    run_dirs = get_run_dirs()
    if run_index >= len(run_dirs):
        raise FileNotFoundError(
            f"run index {run_index} is out of range; found {len(run_dirs)} runs in {get_log_root()}"
        )

    return get_trace_path_for_run(run_dirs[run_index])


def format_metadata(entry):
    lines = []
    lines.append(f"{BOLD}{CYAN}RLM Trace{RESET}")
    lines.append(hrule("═"))
    lines.append(f"  {BOLD}Model:{RESET}        {entry.get('root_model', '?')}")
    lines.append(f"  {BOLD}Backend:{RESET}      {entry.get('backend', '?')}")
    lines.append(f"  {BOLD}Environment:{RESET}  {entry.get('environment_type', '?')}")
    lines.append(f"  {BOLD}Max Depth:{RESET}    {entry.get('max_depth', '?')}")
    lines.append(f"  {BOLD}Max Iters:{RESET}    {entry.get('max_iterations', '?')}")
    lines.append(f"  {BOLD}Timestamp:{RESET}    {entry.get('timestamp', '?')}")
    lines.append(hrule("═"))
    return "\n".join(lines)


def format_code_block(cb, index=0):
    lines = []
    code = cb.get("code", "")
    result = cb.get("result", {})
    stdout = result.get("stdout", "") if isinstance(result, dict) else str(result)
    stderr = result.get("stderr", "") if isinstance(result, dict) else ""
    exec_time = result.get("execution_time", None) if isinstance(result, dict) else None

    lines.append(f"  {MAGENTA}┌─ Code Block {index + 1}{RESET}")
    for code_line in code.strip().splitlines():
        lines.append(f"  {MAGENTA}│{RESET} {code_line}")
    lines.append(f"  {MAGENTA}└{'─' * 40}{RESET}")

    if stdout.strip():
        lines.append(f"  {GREEN}┌─ stdout{RESET}")
        for sl in stdout.strip().splitlines():
            lines.append(f"  {GREEN}│{RESET} {sl}")
        lines.append(f"  {GREEN}└{'─' * 40}{RESET}")

    if stderr.strip():
        lines.append(f"  {RED}┌─ stderr{RESET}")
        for sl in stderr.strip().splitlines()[:10]:
            lines.append(f"  {RED}│{RESET} {sl}")
        lines.append(f"  {RED}└{'─' * 40}{RESET}")

    if exec_time is not None:
        lines.append(f"  {DIM}Execution time: {exec_time:.2f}s{RESET}")

    return "\n".join(lines)


def format_iteration(entry):
    lines = []
    it = entry.get("iteration", "?")
    ts = entry.get("timestamp", "")
    time_part = ts.split("T")[1] if "T" in ts else ts
    iter_time = entry.get("iteration_time", None)
    response = entry.get("response", "")
    code_blocks = entry.get("code_blocks", [])
    final_answer = entry.get("final_answer")

    # Header
    time_str = f" ({iter_time:.1f}s)" if iter_time else ""
    lines.append("")
    lines.append(f"{BOLD}{YELLOW}Iteration {it}{RESET}{DIM} @ {time_part}{time_str}{RESET}")
    lines.append(hrule())

    # Response text (strip code blocks for display since we show them separately)
    response_text = response.strip()
    # Show response text that isn't just code blocks
    if response_text and not response_text.startswith("```repl"):
        # Extract non-code parts
        parts = response_text.split("```repl")
        preamble = parts[0].strip()
        if preamble:
            wrapped = textwrap.fill(preamble, width=78, initial_indent="  ", subsequent_indent="  ")
            lines.append(f"{BLUE}{wrapped}{RESET}")

    # Code blocks
    for i, cb in enumerate(code_blocks):
        lines.append(format_code_block(cb, i))

    # Final answer
    if final_answer:
        lines.append("")
        lines.append(f"  {BOLD}{GREEN}┌─ FINAL ANSWER{RESET}")
        for fl in final_answer.strip().splitlines():
            wrapped = textwrap.fill(fl, width=76, initial_indent="  ", subsequent_indent="  ")
            lines.append(f"  {GREEN}│{RESET} {wrapped}")
        lines.append(f"  {GREEN}└{'─' * 40}{RESET}")

    return "\n".join(lines)


def format_trace(filepath=None):
    path = resolve_trace_path(filepath)
    if not path.exists():
        print(f"{RED}Error: {path} not found{RESET}", file=sys.stderr)
        sys.exit(1)

    entries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))

    if not entries:
        print(f"{RED}Error: empty trace file{RESET}", file=sys.stderr)
        sys.exit(1)

    output = []

    # Metadata
    if entries[0].get("type") == "metadata":
        output.append(format_metadata(entries[0]))
        iterations = entries[1:]
    else:
        iterations = entries

    # Summary
    total_iters = len(iterations)
    total_code_blocks = sum(len(e.get("code_blocks", [])) for e in iterations)
    total_time = sum(e.get("iteration_time", 0) or 0 for e in iterations)
    has_final = any(e.get("final_answer") is not None for e in iterations)

    output.append(f"  {BOLD}Iterations:{RESET}   {total_iters}")
    output.append(f"  {BOLD}Code Blocks:{RESET}  {total_code_blocks}")
    output.append(f"  {BOLD}Total Time:{RESET}   {total_time:.1f}s")
    output.append(f"  {BOLD}Final Answer:{RESET} {'Yes' if has_final else 'No'}")
    output.append(hrule("═"))

    # Iterations
    for entry in iterations:
        if entry.get("type") == "iteration":
            output.append(format_iteration(entry))

    output.append("")
    output.append(hrule("═"))
    print("\n".join(output))


def main():
    if len(sys.argv) > 2:
        print(f"Usage: {sys.argv[0]} [trace.jsonl|run_index]", file=sys.stderr)
        sys.exit(1)

    try:
        filepath = sys.argv[1] if len(sys.argv) == 2 else None
        format_trace(filepath)
    except (FileNotFoundError, ValueError) as exc:
        print(f"{RED}Error: {exc}{RESET}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
