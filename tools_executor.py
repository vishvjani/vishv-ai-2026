# -*- coding: utf-8 -*-
# ╔══════════════════════════════════════════════════════════════════╗
# ║   VISHV TOOL EXECUTOR — Routes LLM tool calls to implementations ║
# ║   🔒 SECURITY HARDENED — Sandboxed code execution                ║
# ╚══════════════════════════════════════════════════════════════════╝

import json
import io
import contextlib
import subprocess
import time
import shlex
from typing import Dict, Any

# Sandboxed code execution
try:
    from RestrictedPython import compile_restricted, safe_globals, limited_builtins
    from RestrictedPython.Guards import guarded_iter_unpack_sequence, safer_getattr
    RESTRICTED_PYTHON_AVAILABLE = True
except ImportError:
    RESTRICTED_PYTHON_AVAILABLE = False
    print("⚠️  RestrictedPython not available. Code execution is UNSAFE!")
    print("   Install: pip install RestrictedPython")

# Import existing ai.py functions
from ai import (
    research_agent,
    smart_web_assistant,
    smart_file_finder,
    system_control,
    vision_handler,
    data_handler,
    diagram_agent,
    vishv_code_engine,
    memory,
)

# Optional metrics tracking
try:
    from vishv_metrics import VishvMetrics
    _metrics = VishvMetrics()
    METRICS_AVAILABLE = True
except Exception:
    _metrics = None
    METRICS_AVAILABLE = False


def execute_tool(tool_name: str, arguments: Dict[str, Any]) -> str:
    """
    Route a tool call (from the LLM) to the actual implementation.
    Returns a string result to feed back into the conversation.
    """
    preview = json.dumps(arguments, ensure_ascii=False)[:80]
    print(f"\n⚙️  Tool: {tool_name}({preview}...)")

    start_ms = int(time.time() * 1000)
    result = ""
    success = True

    try:
        result = _dispatch(tool_name, arguments)
    except Exception as e:
        result = f"Tool error [{tool_name}]: {str(e)}"
        success = False

    elapsed_ms = int(time.time() * 1000) - start_ms

    if METRICS_AVAILABLE and _metrics:
        try:
            _metrics.log_tool_call(tool_name, arguments, result, elapsed_ms, success)
        except Exception:
            pass

    return result


def _dispatch(tool_name: str, arguments: Dict[str, Any]) -> str:
    """Internal dispatcher — maps tool names to functions."""

    # ── web_research ──────────────────────────────────────────────
    if tool_name == "web_research":
        query = arguments["query"]
        deep  = arguments.get("deep", False)
        if deep:
            return research_agent(query)
        return smart_web_assistant(query)

    # ── run_code (🔒 SANDBOXED) ───────────────────────────────────
    elif tool_name == "run_code":
        code = arguments["code"]
        lang = arguments.get("language", "python")

        if lang == "bash":
            # 🔒 SECURITY: Never use shell=True with user input
            # Parse command safely
            try:
                cmd_parts = shlex.split(code)
            except ValueError as e:
                return f"Invalid bash command: {e}"
            
            # Whitelist allowed commands (customize as needed)
            ALLOWED_COMMANDS = ["echo", "ls", "pwd", "date", "whoami", "cat", "grep"]
            if cmd_parts and cmd_parts[0] not in ALLOWED_COMMANDS:
                return f"Command '{cmd_parts[0]}' not allowed. Allowed: {', '.join(ALLOWED_COMMANDS)}"
            
            try:
                result = subprocess.run(
                    cmd_parts,  # 🔒 Use list, not string
                    shell=False,  # 🔒 Never use shell=True
                    capture_output=True,
                    text=True,
                    timeout=10,  # 🔒 Shorter timeout
                )
                return result.stdout or result.stderr or "Command completed (no output)"
            except subprocess.TimeoutExpired:
                return "Command timed out (10s limit)"
            except Exception as e:
                return f"Command execution error: {e}"

        # Python — 🔒 SANDBOXED EXECUTION
        if not RESTRICTED_PYTHON_AVAILABLE:
            return "❌ Code execution disabled (RestrictedPython not installed). Install: pip install RestrictedPython"
        
        try:
            # Compile with RestrictedPython
            byte_code = compile_restricted(
                code,
                filename='<vishv_sandboxed>',
                mode='exec'
            )
            
            if byte_code.errors:
                return f"Code compilation errors: {', '.join(byte_code.errors)}"
            
            # Safe execution environment
            safe_locals = {
                '__builtins__': limited_builtins,
                '_getattr_': safer_getattr,
                '_iter_unpack_sequence_': guarded_iter_unpack_sequence,
                '_print_': lambda *args: print(*args),  # Allow print
            }
            
            # Capture output
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(byte_code.code, safe_globals, safe_locals)
            
            result = output.getvalue()
            return result or "Code executed successfully (no output)"
            
        except Exception as e:
            return f"Sandboxed execution error: {type(e).__name__}: {str(e)}"

    # ── analyze_file ──────────────────────────────────────────────
    elif tool_name == "analyze_file":
        file_path = arguments["file_path"]
        question  = arguments.get("question", "analyze this file")
        return data_handler(f"analyze {file_path} {question}")

    # ── memory_recall ─────────────────────────────────────────────
    elif tool_name == "memory_recall":
        query = arguments["query"]
        result = memory.search_memories(query)
        return result or "No relevant memories found."

    # ── vision_analyze ────────────────────────────────────────────
    elif tool_name == "vision_analyze":
        action   = arguments["action"]
        question = arguments.get("question", "describe this")
        if action == "screenshot":
            return vision_handler(f"screenshot {question}")
        fp = arguments.get("file_path", "")
        return vision_handler(f"analyze image {fp} {question}")

    # ── system_action (🔒 RESTRICTED) ─────────────────────────────
    elif tool_name == "system_action":
        action = arguments["action"]
        target = arguments.get("target", "")
        
        # 🔒 SECURITY: Whitelist allowed system actions
        ALLOWED_ACTIONS = ["screenshot", "volume", "brightness", "wifi_status"]
        if action not in ALLOWED_ACTIONS:
            return f"System action '{action}' not allowed. Allowed: {', '.join(ALLOWED_ACTIONS)}"
        
        # 🔒 Sanitize target to prevent command injection
        if target:
            # Remove dangerous characters
            dangerous_chars = [';', '&', '|', '`', '$', '(', ')', '<', '>', '\n', '\r']
            for char in dangerous_chars:
                if char in target:
                    return f"Invalid target: contains dangerous character '{char}'"
        
        return system_control(f"{action} {target}".strip())

    # ── generate_diagram ──────────────────────────────────────────
    elif tool_name == "generate_diagram":
        dtype = arguments["type"]
        desc  = arguments["description"]
        return diagram_agent(f"generate {dtype} diagram for {desc}")

    else:
        return f"Unknown tool: {tool_name}"
