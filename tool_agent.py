# -*- coding: utf-8 -*-
# ╔══════════════════════════════════════════════════════════════════╗
# ║   VISHV TOOL AGENT — Agentic Loop with Structured Tool Calling  ║
# ║   LLM decides which tools to call — no keyword matching         ║
# ╚══════════════════════════════════════════════════════════════════╝

import json
import os

from tools_schema import VISHV_TOOLS
from tools_executor import execute_tool
from ai import memory, VISHV_SYSTEM_PROMPT, API_AVAILABLE, GROQ_AVAILABLE

# ── Clients (lazy-init to avoid double-init cost) ─────────────────
_openai_client = None
_groq_client   = None


def _get_openai():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
        _openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return _openai_client


def _get_groq():
    global _groq_client
    if _groq_client is None:
        from groq import Groq
        _groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return _groq_client


# ── System prompt extension for tool usage ────────────────────────
_TOOL_RULES = """

TOOL USAGE RULES:
- Use web_research for any factual/current info questions
- Use run_code for calculations, data processing, file generation
- Use memory_recall at the start to check if you know the user
- Chain tools: research → analyze → synthesize
- After gathering info, give a comprehensive final answer
- Always cite which tools you used
"""


# ══════════════════════════════════════════════════════════════════
# OpenAI GPT-4o Tool Agent
# ══════════════════════════════════════════════════════════════════
def run_tool_agent(user_input: str, max_rounds: int = 6) -> str:
    """
    Main agentic loop using OpenAI GPT-4o.
    The LLM decides which tools to call; loop runs until a final
    text answer is produced (no more tool_calls).
    """
    if not API_AVAILABLE:
        return run_tool_agent_groq(user_input, max_rounds)

    client = _get_openai()
    messages = [
        {"role": "system", "content": VISHV_SYSTEM_PROMPT + _TOOL_RULES},
        {"role": "user",   "content": user_input},
    ]
    tool_calls_made = []

    for round_num in range(max_rounds):
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=VISHV_TOOLS,
            tool_choice="auto",
            temperature=0.2,
            max_tokens=2000,
        )
        msg = response.choices[0].message
        messages.append(msg)

        # No tool calls → final answer ready
        if not msg.tool_calls:
            final = msg.content or ""
            memory.add_memory(f"Q: {user_input}\nA: {final[:500]}")
            return final

        # Execute each tool call
        for tool_call in msg.tool_calls:
            name   = tool_call.function.name
            args   = json.loads(tool_call.function.arguments)
            print(f"\n🔧 Tool call {round_num + 1}: {name}")
            result = execute_tool(name, args)
            tool_calls_made.append({"tool": name, "args": args, "result": result[:200]})
            messages.append({
                "role":         "tool",
                "tool_call_id": tool_call.id,
                "content":      result,
            })

    # Max rounds reached — synthesize
    messages.append({
        "role":    "user",
        "content": "Please synthesize everything gathered so far into a final comprehensive answer.",
    })
    final_resp = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        temperature=0.2,
        max_tokens=2000,
    )
    return final_resp.choices[0].message.content or ""


# ══════════════════════════════════════════════════════════════════
# Groq Llama-3.3 Tool Agent (faster, cheaper)
# ══════════════════════════════════════════════════════════════════
def run_tool_agent_groq(user_input: str, max_rounds: int = 4) -> str:
    """
    Groq-based tool agent using llama-3.3-70b-versatile.
    Faster and cheaper than GPT-4o for most tasks.
    """
    if not GROQ_AVAILABLE:
        return "❌ No API available. Check your API keys in .env"

    groq = _get_groq()
    messages = [
        {"role": "system", "content": VISHV_SYSTEM_PROMPT + _TOOL_RULES},
        {"role": "user",   "content": user_input},
    ]

    for _ in range(max_rounds):
        response = groq.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            tools=VISHV_TOOLS,
            tool_choice="auto",
            temperature=0.2,
            max_tokens=2000,
        )
        msg = response.choices[0].message

        # Groq returns tool_calls as objects — normalise for history
        tool_calls_raw = msg.tool_calls or []
        messages.append({
            "role":       "assistant",
            "content":    msg.content or "",
            "tool_calls": [tc.dict() for tc in tool_calls_raw],
        })

        if not tool_calls_raw:
            final = msg.content or ""
            memory.add_memory(f"Q: {user_input}\nA: {final[:500]}")
            return final

        for tc in tool_calls_raw:
            args   = json.loads(tc.function.arguments)
            result = execute_tool(tc.function.name, args)
            messages.append({
                "role":         "tool",
                "tool_call_id": tc.id,
                "content":      result,
            })

    return "Max tool rounds reached — please try a more specific question."


# ══════════════════════════════════════════════════════════════════
# Smart router — picks best agent automatically
# ══════════════════════════════════════════════════════════════════
def run_smart_tool_agent(user_input: str, prefer: str = "groq") -> str:
    """
    Route to Groq (fast/cheap) or OpenAI (complex reasoning) based on preference.
    Falls back gracefully if the preferred API is unavailable.
    """
    if prefer == "groq" and GROQ_AVAILABLE:
        return run_tool_agent_groq(user_input)
    if API_AVAILABLE:
        return run_tool_agent(user_input)
    if GROQ_AVAILABLE:
        return run_tool_agent_groq(user_input)
    return "❌ No API available. Check your API keys in .env"


# ── Quick test ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing VISHV Tool Agent...")
    result = run_smart_tool_agent("What is 2 + 2? Use run_code to verify.")
    print(f"\nResult: {result}")
