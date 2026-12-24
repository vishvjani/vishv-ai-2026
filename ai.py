# -*- coding: utf-8 -*-
# ╔══════════════════════════════════════════════════════════════════╗
# ║          VISHV AGENT — 2026 ERA COMPLETE UPGRADE                ║
# ║  ReAct Loop · 4-Tier Memory · Vision · Async · Self-Reflection  ║
# ╚══════════════════════════════════════════════════════════════════╝

import sys
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import json, os, webbrowser, pyautogui, datetime, subprocess, time
import sqlite3, requests, platform, pyperclip, threading, re, psutil
import random, hashlib, asyncio, shutil, base64

# ── Load .env BEFORE local module imports so Exa/Tavily keys are visible ──
try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

# ── Deep Research Engine (2026) ───────────────────────────────────
try:
    from research_agent import (
        research_agent,
        smart_web_assistant_v2,
        enhance_research_prompt,
    )
    RESEARCH_ENGINE_AVAILABLE = True
except ImportError:
    RESEARCH_ENGINE_AVAILABLE = False

# ── MCP Integration (2026) ────────────────────────────────────────
try:
    from mcp_client import (
        MCPClientManager, AsyncReActEngine, NativeToolRegistry,
        validate_tool_call, safe_mcp_call
    )
    MCP_MODULE_AVAILABLE = True
except ImportError:
    MCP_MODULE_AVAILABLE = False
    MCPClientManager = None
    AsyncReActEngine = None

from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Any
from graphviz import Digraph

# ── Optional imports ──────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text
    from rich.live import Live
    from rich.table import Table
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

try:
    from pydantic import BaseModel, Field
    from typing import Literal
    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False

try:
    from groq import Groq
except ImportError:
    Groq = None

try:
    import chromadb
except ImportError:
    chromadb = None

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

# ── Graphviz path setup ───────────────────────────────────────────
if platform.system().lower() == "windows":
    graphviz_paths = [
        r"C:\Program Files\Graphviz\bin",
        r"C:\Program Files (x86)\Graphviz\bin",
        r"C:\Graphviz\bin",
    ]
    graphviz_path = ""
    for p in graphviz_paths:
        if os.path.exists(os.path.join(p, "dot.exe")):
            graphviz_path = p
            os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")
            break
    dot_path = shutil.which("dot")
    if dot_path or graphviz_path:
        import graphviz as _gv
        _gv.DOT_EXECUTABLE = os.path.join(graphviz_path, "dot.exe") if graphviz_path else "dot"

# ── Environment / API setup ───────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

console = Console() if RICH_AVAILABLE else None

def _print(msg, style=""):
    if RICH_AVAILABLE and console:
        console.print(msg, style=style)
    else:
        print(msg)

# OpenAI
client = None
API_AVAILABLE = False
if OpenAI and os.getenv("OPENAI_API_KEY"):
    try:
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        API_AVAILABLE = True
        _print("[OK] OpenAI ready", "green")
    except Exception:
        _print("[WARNING] OpenAI not available", "yellow")

# Groq
groq_client = None
GROQ_AVAILABLE = False
if Groq and os.getenv("GROQ_API_KEY"):
    try:
        groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        GROQ_AVAILABLE = True
        _print("[OK] Groq ready", "green")
    except Exception as _e:
        _print(f"[WARNING] Groq not available: {_e}", "yellow")

# DeepSeek
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_AVAILABLE = bool(deepseek_api_key)
_print("[OK] DeepSeek ready" if DEEPSEEK_AVAILABLE else "[WARNING] DeepSeek not available",
       "green" if DEEPSEEK_AVAILABLE else "yellow")

EXIT_WORDS = ["exit", "quit", "bye", "goodbye"]

fast_api_config = {
    'router_model':  'llama-3.1-8b-instant',
    'primary_groq':  'llama-3.3-70b-versatile',
    'vision_model':  'meta-llama/llama-4-scout-17b-16e-instruct',
    'primary_deepseek': 'deepseek-coder',
}

# ── Directories ───────────────────────────────────────────────────
MEMORY_DIR   = os.path.join(os.path.expanduser("~/Documents"), "vishv_memory")
DIAGRAM_DIR  = os.path.join(os.path.expanduser("~/Desktop"), "VISHV_DIAGRAMS")
PROJECTS_DIR = os.path.join(os.path.expanduser("~/Desktop"), "VISHV_PROJECTS")
DB_FILE      = os.path.join(os.path.expanduser("~/Documents"), "file_index.db")
FACTS_DB     = os.path.join(MEMORY_DIR, "facts.db")
SKILLS_FILE  = os.path.join(MEMORY_DIR, "skills.json")
MEMORY_FILE  = os.path.join(MEMORY_DIR, "memory.json")

for d in [MEMORY_DIR, DIAGRAM_DIR, PROJECTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ══════════════════════════════════════════════════════════════════
# PART 1 — PYDANTIC SCHEMAS (Structured Output)
# ══════════════════════════════════════════════════════════════════
if PYDANTIC_AVAILABLE:
    class AgentAction(BaseModel):
        tool_name: str
        parameters: dict
        reasoning: str = Field(default="", description="Why this tool was chosen")
        confidence: float = Field(default=0.8, ge=0, le=1)

    class AgentThought(BaseModel):
        observation: str
        next_goal: str
        is_complete: bool
        final_answer: Optional[str] = None

    class QualityScore(BaseModel):
        score: float = Field(ge=0, le=10)
        critique: str
        suggestions: List[str]


# ══════════════════════════════════════════════════════════════════
# PART 2 — API HELPERS
# ══════════════════════════════════════════════════════════════════
def call_groq_api(messages, model=None, max_tokens=2000, temperature=0.2):
    if not GROQ_AVAILABLE:
        return None
    model = model or fast_api_config['primary_groq']
    try:
        resp = groq_client.chat.completions.create(
            model=model, messages=messages,
            temperature=temperature, max_tokens=max_tokens, timeout=30
        )
        return resp.choices[0].message.content
    except Exception:
        return None


def call_deepseek_api(messages, model=None, max_tokens=2000):
    if not DEEPSEEK_AVAILABLE:
        return None
    model = model or fast_api_config['primary_deepseek']
    try:
        headers = {"Authorization": f"Bearer {deepseek_api_key}", "Content-Type": "application/json"}
        data = {"model": model, "messages": messages, "temperature": 0.2, "max_tokens": max_tokens}
        resp = requests.post("https://api.deepseek.com/v1/chat/completions",
                             headers=headers, json=data, timeout=30)
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"]
    except Exception:
        pass
    return None


def call_openai_api(messages, model="gpt-4o-mini", max_tokens=2000):
    if not API_AVAILABLE or not client:
        return None
    try:
        resp = client.chat.completions.create(
            model=model, messages=messages, max_tokens=max_tokens, timeout=20
        )
        return resp.choices[0].message.content
    except Exception:
        return None


def call_best_api(messages, prefer="groq", max_tokens=2000):
    """Try APIs in priority order, return first success."""
    order = [("groq", call_groq_api), ("deepseek", call_deepseek_api), ("openai", call_openai_api)]
    if prefer == "deepseek":
        order = [("deepseek", call_deepseek_api), ("groq", call_groq_api), ("openai", call_openai_api)]
    for name, fn in order:
        result = fn(messages, max_tokens=max_tokens) if name != "openai" else fn(messages)
        if result:
            return result, name
    return None, None


# ══════════════════════════════════════════════════════════════════
# FEATURE 1 — STREAMING ENGINE (SSE / async generator)
# ══════════════════════════════════════════════════════════════════
import asyncio
from typing import AsyncGenerator


async def stream_groq(
    messages: list,
    model: str = "llama-3.3-70b-versatile",
) -> AsyncGenerator[str, None]:
    """Stream tokens from Groq — fastest model for real-time output."""
    if not GROQ_AVAILABLE or not groq_client:
        result, _ = call_best_api(messages)
        yield result or "❌ No API available."
        return
    try:
        stream = groq_client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
            max_tokens=2000,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
    except Exception as e:
        yield f"\n[Stream error: {e}]"


async def stream_openai(
    messages: list,
    model: str = "gpt-4o-mini",
) -> AsyncGenerator[str, None]:
    """Stream tokens from OpenAI."""
    if not API_AVAILABLE or not client:
        async for tok in stream_groq(messages):
            yield tok
        return
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
            max_tokens=2000,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
    except Exception as e:
        yield f"\n[Stream error: {e}]"


async def stream_best(
    messages: list,
    prefer: str = "groq",
) -> AsyncGenerator[str, None]:
    """Smart streaming router — prefer fast Groq, fallback to OpenAI."""
    if prefer == "groq" and GROQ_AVAILABLE:
        async for tok in stream_groq(messages):
            yield tok
    elif API_AVAILABLE:
        async for tok in stream_openai(messages):
            yield tok
    else:
        yield "❌ No streaming API available. Check your API keys in .env"


def stream_to_console(messages: list, prefer: str = "groq") -> str:
    """
    Convenience wrapper — streams tokens to stdout and returns full response.
    Use this inside the main loop for a ChatGPT-like feel.
    """
    full = []

    async def _run():
        async for tok in stream_best(messages, prefer=prefer):
            print(tok, end="", flush=True)
            full.append(tok)

    asyncio.run(_run())
    print()  # newline after stream ends
    return "".join(full)


# ══════════════════════════════════════════════════════════════════
# PART 3 — LLM ROUTER (Semantic, not keyword)
# ══════════════════════════════════════════════════════════════════
ROUTER_PROMPT = """Classify this user request into exactly ONE category.
Categories: code | research | system | github | browser | files | apps | diagram | vision | data | general

Rules:
- Return ONLY the category word, nothing else
- If ambiguous, prefer the more specific category
- "vision" = screenshot analysis, image reading
- "data" = CSV, SQL, data analysis
- "diagram" = UML, ER, sequence, state, class diagrams
- "code" = write/generate/build/create code or programs
- "github" = repo operations, git
- "system" = shutdown, restart, battery, wifi, hotspot
- "apps" = launch/open applications
- "files" = find/search files on disk
- "browser" = automate browser, login, fill form
- "research" = deep research, compare, analyze topics

Request: {user_input}
Category:"""


def smart_router(user_input: str) -> str:
    """LLM-based semantic router using fast 8b model."""
    if not GROQ_AVAILABLE:
        return _keyword_router(user_input)
    try:
        resp = groq_client.chat.completions.create(
            model=fast_api_config['router_model'],
            messages=[{"role": "user", "content": ROUTER_PROMPT.format(user_input=user_input)}],
            max_tokens=5, temperature=0
        )
        category = resp.choices[0].message.content.strip().lower()
        valid = {"code","research","system","github","browser","files","apps","diagram","vision","data","general"}
        return category if category in valid else _keyword_router(user_input)
    except Exception:
        return _keyword_router(user_input)


def _keyword_router(task: str) -> str:
    """Fallback keyword router."""
    t = task.lower()
    if any(w in t for w in ["diagram","uml","er diagram","sequence diagram","class diagram","state diagram"]):
        return "diagram"
    if any(w in t for w in ["screenshot","see screen","analyze image","read image","vision"]):
        return "vision"
    if any(w in t for w in ["csv","dataframe","sql query","analyze data","plot chart","visualize",
                             "bar chart","line chart","scatter","pie chart","histogram","heatmap",
                             "box plot","dashboard","data profile","cleaning report","correlation",
                             "top n","column dive","filter data","export filter","nl to sql",
                             ".csv",".xlsx",".xls"]):
        return "data"
    if any(w in t for w in ["github","repo","clone","pull request","branch","create repo","my repos"]):
        return "github"
    if any(w in t for w in ["shutdown","restart","battery","lock","wifi","hotspot","turn on","turn off"]):
        return "system"
    if any(w in t for w in ["find file","open file","search file"]):
        return "files"
    if any(w in t for w in ["launch","open app","start app"]):
        return "apps"
    if any(w in t for w in ["browse","automate browser","login to","fill form"]):
        return "browser"
    if any(w in t for w in ["research","compare","analyze","investigate","market","trends"]):
        return "research"
    if any(w in t for w in ["create","build","write","generate","code","script","program","develop","banao","likho"]):
        return "code"
    return "general"

# ══════════════════════════════════════════════════════════════════
# PART 4 — 4-TIER MEMORY SYSTEM
# ══════════════════════════════════════════════════════════════════
class SimpleMemory:
    """Tier 1 working + Tier 4 procedural (JSON)."""
    def __init__(self):
        self.data = self._load()

    def _load(self):
        try:
            if os.path.exists(MEMORY_FILE):
                with open(MEMORY_FILE) as f:
                    return json.load(f)
        except Exception:
            pass
        return {"user_info": {}, "preferences": {}, "projects": {}, "memories": {}}

    def _save(self):
        try:
            with open(MEMORY_FILE, "w") as f:
                json.dump(self.data, f, indent=2)
        except Exception:
            pass

    def set(self, category, key, value):
        self.data.setdefault(category, {})[key] = value
        self._save()

    def get(self, category, key, default=None):
        return self.data.get(category, {}).get(key, default)


class FactsDB:
    """Tier 3 — SQLite FTS5 semantic memory for extracted facts."""
    def __init__(self):
        try:
            self.conn = sqlite3.connect(FACTS_DB, check_same_thread=False)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT,
                    key TEXT,
                    value TEXT,
                    importance REAL DEFAULT 1.0,
                    created_at REAL,
                    accessed_at REAL
                )
            """)
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_cat ON facts(category)")
            self.conn.commit()
        except Exception as e:
            _print(f"[WARNING] FactsDB init failed: {e}", "yellow")
            self.conn = None

    def store(self, category: str, key: str, value: str, importance: float = 1.0):
        if not self.conn:
            return
        try:
            now = time.time()
            self.conn.execute(
                "INSERT OR REPLACE INTO facts (category,key,value,importance,created_at,accessed_at) VALUES (?,?,?,?,?,?)",
                (category, key, value, importance, now, now)
            )
            self.conn.commit()
        except Exception:
            pass

    def search(self, query: str, limit: int = 5) -> List[dict]:
        if not self.conn:
            return []
        try:
            q = f"%{query.lower()}%"
            rows = self.conn.execute(
                "SELECT category,key,value,importance FROM facts WHERE lower(value) LIKE ? OR lower(key) LIKE ? ORDER BY importance DESC, accessed_at DESC LIMIT ?",
                (q, q, limit)
            ).fetchall()
            return [{"category": r[0], "key": r[1], "value": r[2], "importance": r[3]} for r in rows]
        except Exception:
            return []

    def get_all(self, category: str) -> List[dict]:
        if not self.conn:
            return []
        try:
            rows = self.conn.execute(
                "SELECT key,value FROM facts WHERE category=? ORDER BY importance DESC",
                (category,)
            ).fetchall()
            return [{"key": r[0], "value": r[1]} for r in rows]
        except Exception:
            return []


class SkillsMemory:
    """Tier 4 — Procedural memory: learned patterns and workflows."""
    def __init__(self):
        self.skills = self._load()

    def _load(self):
        try:
            if os.path.exists(SKILLS_FILE):
                with open(SKILLS_FILE) as f:
                    return json.load(f)
        except Exception:
            pass
        return {}

    def _save(self):
        try:
            with open(SKILLS_FILE, "w") as f:
                json.dump(self.skills, f, indent=2)
        except Exception:
            pass

    def learn(self, pattern: str, action: str):
        self.skills[pattern] = {"action": action, "learned_at": time.time()}
        self._save()

    def recall(self, query: str) -> Optional[str]:
        q = query.lower()
        for pattern, data in self.skills.items():
            if pattern.lower() in q:
                return data["action"]
        return None

    def list_skills(self) -> List[str]:
        return list(self.skills.keys())


class VectorMemory:
    """Tier 2 — ChromaDB episodic memory with fallback."""
    def __init__(self, simple: SimpleMemory):
        self.simple = simple
        self.collection = None
        if chromadb:
            try:
                cc = chromadb.PersistentClient(path=os.path.join(MEMORY_DIR, "chroma"))
                self.collection = cc.get_or_create_collection("vishv_knowledge")
                _print("[OK] Vector memory (ChromaDB) ready", "green")
            except Exception as e:
                _print(f"[WARNING] ChromaDB failed: {e}", "yellow")

    def add(self, text: str, metadata: dict = None):
        self.simple.set("memories", f"mem_{int(time.time()*1000)}", {"text": text, "meta": metadata or {}})
        if self.collection:
            try:
                self.collection.add(
                    documents=[text],
                    metadatas=[metadata or {"type": "memory", "ts": time.time()}],
                    ids=[f"mem_{int(time.time()*1000)}_{random.randint(0,9999)}"]
                )
            except Exception:
                pass

    def search(self, query: str, n: int = 5) -> str:
        if self.collection:
            try:
                res = self.collection.query(query_texts=[query], n_results=n)
                if res['documents']:
                    return "\n".join(res['documents'][0])
            except Exception:
                pass
        # Fallback
        mems = self.simple.get("memories", {}) or {}
        hits = [v["text"] for v in mems.values() if query.lower() in v.get("text","").lower()]
        return "\n".join(hits[:3]) if hits else ""

    def get(self, cat, key, default=None):
        return self.simple.get(cat, key, default)

    def set(self, cat, key, val):
        self.simple.set(cat, key, val)


class AdvancedMemory:
    """Unified 4-tier memory interface."""
    def __init__(self):
        self.simple   = SimpleMemory()
        self.facts    = FactsDB()
        self.skills   = SkillsMemory()
        self.vector   = VectorMemory(self.simple)

    # Convenience delegates
    def set(self, cat, key, val):       self.simple.set(cat, key, val)
    def get(self, cat, key, d=None):    return self.simple.get(cat, key, d)
    def add_memory(self, text, meta=None): self.vector.add(text, meta)
    def search_memories(self, q):       return self.vector.search(q)

    def extract_and_store_facts(self, conversation: str):
        """Use LLM to extract facts from a conversation and store them."""
        if not GROQ_AVAILABLE:
            return
        try:
            prompt = f"""Extract key facts from this conversation as JSON array.
Each fact: {{"category": "user_info|preference|project", "key": "...", "value": "...", "importance": 0.1-1.0}}
Only extract clear, useful facts. Return [] if none.
Conversation: {conversation[:800]}
JSON:"""
            raw = call_groq_api(
                [{"role": "user", "content": prompt}],
                model=fast_api_config['router_model'],
                max_tokens=300
            )
            if raw:
                raw = raw.strip()
                start = raw.find('[')
                end   = raw.rfind(']') + 1
                if start != -1 and end > start:
                    facts = json.loads(raw[start:end])
                    for f in facts:
                        self.facts.store(
                            f.get("category","general"),
                            f.get("key",""),
                            f.get("value",""),
                            float(f.get("importance", 0.5))
                        )
        except Exception:
            pass

    def compress_context(self, history: list) -> str:
        """Summarize old turns to prevent context overflow."""
        if len(history) < 6 or not GROQ_AVAILABLE:
            return ""
        old_turns = history[:-4]
        text = "\n".join([f"{t['role']}: {t['content'][:200]}" for t in old_turns])
        summary = call_groq_api(
            [{"role": "user", "content": f"Summarize this conversation in 3 sentences:\n{text}"}],
            model=fast_api_config['router_model'],
            max_tokens=150
        )
        return summary or ""

# ══════════════════════════════════════════════════════════════════
# PART 5 — REACT LOOP ENGINE
# ══════════════════════════════════════════════════════════════════
class ReActEngine:
    """Reason → Act → Observe → Reason → Act... autonomous loop."""

    def __init__(self, max_steps: int = 8):
        self.max_steps = max_steps
        self.scratchpad: List[dict] = []

    def run(self, goal: str, tools: dict) -> str:
        self.scratchpad = []
        _print(f"\n🧠 [ReAct] Starting autonomous loop for: {goal[:80]}", "cyan")

        for step in range(self.max_steps):
            # 1. THINK
            thought = self._think(goal)
            _print(f"  💭 Step {step+1} thought: {thought[:100]}", "dim")

            # 2. ACT — decide which tool
            action_name, action_args = self._decide_action(thought, tools)
            _print(f"  🔧 Action: {action_name}", "yellow")

            # 3. OBSERVE
            if action_name in tools:
                try:
                    observation = tools[action_name](action_args)
                except Exception as e:
                    observation = f"Tool error: {e}"
            else:
                observation = f"Unknown tool: {action_name}"

            self.scratchpad.append({
                "step": step + 1,
                "thought": thought,
                "action": action_name,
                "args": action_args,
                "observation": str(observation)[:500]
            })

            # 4. CHECK completion
            if self._is_complete(observation, goal):
                return self._synthesize(goal)

        return self._synthesize(goal)

    def _think(self, goal: str) -> str:
        scratchpad_text = json.dumps(self.scratchpad[-3:], indent=2) if self.scratchpad else "None"
        prompt = f"""You are VISHV, an autonomous AI agent.
Goal: {goal}
Previous steps: {scratchpad_text}
What should I do next? Think step by step. Be concise."""
        result = call_groq_api(
            [{"role": "user", "content": prompt}],
            model=fast_api_config['router_model'],
            max_tokens=200
        )
        return result or "Proceed with the task directly."

    def _decide_action(self, thought: str, tools: dict) -> Tuple[str, str]:
        tool_list = ", ".join(tools.keys())
        prompt = f"""Available tools: {tool_list}
Thought: {thought}
Which tool should I use? Reply with ONLY: tool_name|argument
Example: code|write a python calculator"""
        result = call_groq_api(
            [{"role": "user", "content": prompt}],
            model=fast_api_config['router_model'],
            max_tokens=50
        )
        if result and "|" in result:
            parts = result.strip().split("|", 1)
            name = parts[0].strip().lower()
            arg  = parts[1].strip() if len(parts) > 1 else ""
            if name in tools:
                return name, arg
        return "general", thought

    def _is_complete(self, observation: str, goal: str) -> bool:
        if not observation:
            return False
        completion_signals = ["✅", "created", "generated", "done", "complete", "saved", "opened", "launched"]
        obs_lower = str(observation).lower()
        return any(s in obs_lower for s in completion_signals)

    def _synthesize(self, goal: str) -> str:
        if not self.scratchpad:
            return "No steps were executed."
        last_obs = self.scratchpad[-1]["observation"]
        steps_summary = "\n".join([
            f"Step {s['step']}: [{s['action']}] → {s['observation'][:100]}"
            for s in self.scratchpad
        ])
        return f"{last_obs}\n\n📋 Steps taken:\n{steps_summary}"


# ══════════════════════════════════════════════════════════════════
# PART 6 — SELF-REFLECTION AGENT
# ══════════════════════════════════════════════════════════════════
class SelfReflectionAgent:
    """Evaluate and improve VISHV's own outputs."""

    def evaluate(self, task: str, response: str) -> dict:
        if not GROQ_AVAILABLE:
            return {"score": 8.0, "critique": "Evaluation unavailable", "suggestions": []}
        prompt = f"""Rate this AI response on a scale of 0-10.
Task: {task[:200]}
Response: {response[:400]}
Return JSON: {{"score": 7.5, "critique": "...", "suggestions": ["..."]}}
JSON only:"""
        raw = call_groq_api(
            [{"role": "user", "content": prompt}],
            model=fast_api_config['router_model'],
            max_tokens=200
        )
        try:
            if raw:
                start = raw.find('{')
                end   = raw.rfind('}') + 1
                if start != -1:
                    return json.loads(raw[start:end])
        except Exception:
            pass
        return {"score": 7.0, "critique": "Could not evaluate", "suggestions": []}

    def improve_if_needed(self, task: str, response: str, threshold: float = 6.5) -> str:
        result   = self.evaluate(task, response)
        score    = result.get("score", 8.0)
        critique = result.get("critique", "")
        if score < threshold:
            _print(f"  🔄 Self-reflection: score={score:.1f}, improving...", "yellow")
            # Record failure for future learning (learning_loop initialized later)
            try:
                learning_loop.record_failure(task, response, score, critique)
            except NameError:
                pass  # learning_loop not yet initialized
            improved = call_best_api([
                {"role": "system", "content": f"Improve this response. Critique: {critique}"},
                {"role": "user", "content": f"Task: {task}\nPrevious response: {response}\nImproved response:"}
            ])[0]
            return improved or response
        return response

# ══════════════════════════════════════════════════════════════════
# PART 6B — EMOTIONAL CONTEXT ENGINE (Conversational Intelligence)
# ══════════════════════════════════════════════════════════════════
class EmotionalContextEngine:
    """Detect user's emotional state and adapt tone dynamically."""

    SIGNALS = {
        "frustrated": ["kuch nahi ho raha", "baar baar", "kyun nahi", "problem",
                       "error", "nahi chal raha", "kaam nahi", "galat", "phir se",
                       "not working", "doesn't work", "broken", "failed", "ugh"],
        "excited":    ["wow", "amazing", "finally", "yes", "perfect", "bhai",
                       "awesome", "great", "excellent", "superb", "zabardast",
                       "mast", "bahut accha", "sahi hai", "love it"],
        "confused":   ["samjha nahi", "kya matlab", "explain", "confused",
                       "ye kya", "what is", "how does", "don't understand",
                       "pata nahi", "clear nahi", "matlab kya", "kaise"],
        "urgent":     ["jaldi", "asap", "abhi", "turant", "deadline",
                       "urgent", "immediately", "right now", "fast", "quick",
                       "time nahi", "hurry", "emergency"],
    }

    def detect(self, text: str) -> dict:
        text_lower = text.lower()
        detected = {k: any(w in text_lower for w in v)
                    for k, v in self.SIGNALS.items()}
        return {k: v for k, v in detected.items() if v}

    def adapt_system_prompt(self, base_prompt: str, emotions: dict) -> str:
        if emotions.get("frustrated"):
            return (base_prompt +
                    "\n[TONE: Extra patient and empathetic. Acknowledge the frustration first. "
                    "Break solution into clear numbered steps. Avoid jargon.]")
        if emotions.get("urgent"):
            return (base_prompt +
                    "\n[TONE: Ultra-direct. Lead with the answer. Bullet points only. "
                    "No preamble, no padding, no pleasantries.]")
        if emotions.get("excited"):
            return (base_prompt +
                    "\n[TONE: Match the energy! Be enthusiastic and celebratory. "
                    "Use positive reinforcement. Keep the momentum going.]")
        if emotions.get("confused"):
            return (base_prompt +
                    "\n[TONE: Calm and clear. Use simple language and analogies. "
                    "Explain step-by-step. Offer to clarify further.]")
        return base_prompt

    def get_emotion_label(self, emotions: dict) -> str:
        if not emotions:
            return ""
        labels = {"frustrated": "😤", "excited": "🎉", "confused": "🤔", "urgent": "⚡"}
        return " ".join(labels[e] for e in emotions if e in labels)


# ══════════════════════════════════════════════════════════════════
# PART 6C — LEARNING LOOP (Self-Improvement from Failures)
# ══════════════════════════════════════════════════════════════════
class LearningLoop:
    """Record low-quality responses and apply lessons to future similar queries."""

    def __init__(self, facts_db: "FactsDB"):
        self.db = facts_db

    def record_failure(self, query: str, bad_response: str, score: float, critique: str):
        """Store a failed/low-score response for future learning."""
        key = hashlib.md5(query.encode()).hexdigest()
        payload = json.dumps({
            "query":    query[:300],
            "critique": critique[:400],
            "score":    score,
            "ts":       time.time(),
        })
        self.db.store("failures", key, payload, importance=2.0)
        _print(f"  📚 Learning recorded (score={score:.1f}): {critique[:80]}...", "dim")

    def get_lessons_for(self, query: str) -> str:
        """Retrieve relevant past failure lessons to prepend to system prompt."""
        try:
            similar = self.db.search(query, limit=3)
            if not similar:
                return ""
            lessons = []
            for r in similar:
                val = r.get("value", "")
                if not val:
                    continue
                try:
                    data = json.loads(val)
                    if "critique" in data and data.get("score", 10) < 7.0:
                        lessons.append(data["critique"])
                except Exception:
                    pass
            if not lessons:
                return ""
            joined = "; ".join(lessons[:2])
            return f"\n[PAST MISTAKES TO AVOID: {joined}]"
        except Exception:
            return ""


# ══════════════════════════════════════════════════════════════════
# PART 6D — PROACTIVE INTELLIGENCE (Anticipate user needs)
# ══════════════════════════════════════════════════════════════════
class ProactiveIntelligence:
    """Analyze recent activity and surface proactive suggestions."""

    def __init__(self, facts_db: "FactsDB"):
        self.db = facts_db
        self._last_suggestion_ts: float = 0.0

    def record_activity(self, user_input: str, response: str):
        """Log what the user worked on for pattern detection."""
        key = f"activity_{int(time.time())}"
        payload = json.dumps({
            "input":    user_input[:200],
            "category": self._classify(user_input),
            "ts":       time.time(),
        })
        self.db.store("activity_log", key, payload, importance=1.0)

    def _classify(self, text: str) -> str:
        t = text.lower()
        if any(w in t for w in ["csv", "data", "analyze", "chart", "excel"]):
            return "data"
        if any(w in t for w in ["code", "python", "function", "bug", "error"]):
            return "code"
        if any(w in t for w in ["search", "find", "research", "kya hai"]):
            return "research"
        return "general"

    def get_suggestion(self) -> str:
        """Return a proactive suggestion if enough time has passed and patterns exist."""
        now = time.time()
        # Suggest at most once every 5 minutes
        if now - self._last_suggestion_ts < 300:
            return ""
        try:
            recent = self.db.get_all("activity_log")
            if len(recent) < 2:
                return ""
            # Find most recent data activity
            data_activities = [
                r for r in recent
                if "data" in r.get("value", "")
            ]
            if data_activities:
                last = data_activities[-1]
                val  = json.loads(last.get("value", "{}"))
                age_hours = (now - val.get("ts", now)) / 3600
                if 0.5 < age_hours < 24:
                    self._last_suggestion_ts = now
                    snippet = val.get("input", "")[:60]
                    return (f"\n💡 [Proactive] Pichli baar aapne kaam kiya tha: \"{snippet}\" — "
                            f"koi follow-up analysis chahiye? (e.g., anomaly check, trend update)")
        except Exception:
            pass
        return ""


# ══════════════════════════════════════════════════════════════════
# PART 6E — HALLUCINATION GUARD (Confidence Calibration)
# ══════════════════════════════════════════════════════════════════
class HallucinationGuard:
    """Score response confidence and warn user when uncertain."""

    def verified_response(self, query: str, response: str) -> tuple:
        """Return (response_with_warning, confidence_float)."""
        if not GROQ_AVAILABLE:
            return response, 0.8
        check_prompt = (
            f"Rate this AI response's factual confidence from 0.0 to 1.0.\n"
            f"Query: {query[:200]}\n"
            f"Response: {response[:400]}\n"
            f'Return ONLY valid JSON: {{"confidence": 0.X, "uncertain_parts": ["..."]}}'
        )
        try:
            raw = call_groq_api(
                [{"role": "user", "content": check_prompt}],
                model=fast_api_config['router_model'],
                max_tokens=150,
            )
            if raw:
                start = raw.find('{')
                end   = raw.rfind('}') + 1
                if start != -1:
                    data = json.loads(raw[start:end])
                    conf = float(data.get("confidence", 0.75))
                    conf = max(0.0, min(1.0, conf))
                    if conf < 0.6:
                        uncertain = data.get("uncertain_parts", [])
                        note = (f"\n\n⚠️ Confidence Note: Main is response ke baare mein "
                                f"{int((1 - conf) * 100)}% uncertain hun.")
                        if uncertain:
                            note += f" Verify karo: {', '.join(str(u) for u in uncertain[:2])}"
                        return response + note, conf
                    return response, conf
        except Exception:
            pass
        return response, 0.75


# ══════════════════════════════════════════════════════════════════
# PART 6F — AGENT ORCHESTRATOR (Parallel Multi-Agent Execution)
# ══════════════════════════════════════════════════════════════════
class AgentOrchestrator:
    """Decompose complex goals into parallel sub-tasks and run them concurrently."""

    def decompose_goal(self, complex_goal: str) -> list:
        """Ask LLM to break goal into 2-4 independent parallel sub-tasks."""
        if not GROQ_AVAILABLE:
            return [complex_goal]
        prompt = (
            f"Break this goal into 2-4 parallel, independent sub-tasks.\n"
            f"Goal: {complex_goal}\n"
            f"Return ONLY a JSON array of strings. Example: [\"task1\", \"task2\"]"
        )
        try:
            raw = call_groq_api(
                [{"role": "user", "content": prompt}],
                model=fast_api_config['router_model'],
                max_tokens=300,
            )
            if raw:
                start = raw.find('[')
                end   = raw.rfind(']') + 1
                if start != -1:
                    tasks = json.loads(raw[start:end])
                    if isinstance(tasks, list) and len(tasks) > 1:
                        return [str(t) for t in tasks[:4]]
        except Exception:
            pass
        return [complex_goal]

    def run_parallel(self, tasks: list) -> list:
        """Execute multiple tasks concurrently using threads."""
        results = [None] * len(tasks)
        errors  = [None] * len(tasks)

        def _worker(idx: int, task: str):
            try:
                # Import here to avoid circular — ai_response is defined later
                results[idx] = ai_response(task)
            except Exception as e:
                errors[idx]  = str(e)
                results[idx] = f"❌ Sub-task failed: {e}"

        threads = [threading.Thread(target=_worker, args=(i, t), daemon=True)
                   for i, t in enumerate(tasks)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=60)

        return results

    def orchestrate(self, complex_goal: str) -> str:
        """Full pipeline: decompose → parallel execute → synthesize."""
        _print(f"🎯 Orchestrating: {complex_goal[:80]}...", "cyan")
        tasks = self.decompose_goal(complex_goal)

        if len(tasks) == 1:
            # No decomposition possible, run normally
            return ai_response(complex_goal)

        _print(f"  📋 {len(tasks)} parallel sub-tasks:", "dim")
        for i, t in enumerate(tasks, 1):
            _print(f"    {i}. {t[:70]}", "dim")

        sub_results = self.run_parallel(tasks)

        # Synthesize all results
        synthesis_prompt = (
            f"Original goal: {complex_goal}\n\n"
            f"Sub-task results:\n" +
            "\n\n".join([f"[{i+1}] {r}" for i, r in enumerate(sub_results)]) +
            "\n\nSynthesize these into one coherent, complete response."
        )
        final, _ = call_best_api(
            [{"role": "user", "content": synthesis_prompt}],
            prefer="groq",
            max_tokens=2000,
        )
        return final or "\n\n".join(sub_results)


# ══════════════════════════════════════════════════════════════════
# PART 7 — VISION AGENT
# ══════════════════════════════════════════════════════════════════
class VisionAgent:
    """See the screen, read images, understand UI."""

    def _encode_image(self, img_path: str) -> str:
        with open(img_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def screenshot_and_analyze(self, question: str) -> str:
        """Take screenshot, send to vision model, get answer."""
        try:
            img = pyautogui.screenshot()
            tmp = os.path.join(MEMORY_DIR, "tmp_screenshot.png")
            img.save(tmp)
            return self.analyze_image(tmp, question)
        except Exception as e:
            return f"❌ Screenshot failed: {e}"

    def analyze_image(self, img_path: str, question: str) -> str:
        """Analyze any image file with vision model."""
        if not os.path.exists(img_path):
            return f"❌ Image not found: {img_path}"

        # Try Groq vision first
        if GROQ_AVAILABLE:
            try:
                img_b64 = self._encode_image(img_path)
                resp = groq_client.chat.completions.create(
                    model=fast_api_config['vision_model'],
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                            {"type": "text", "text": question}
                        ]
                    }],
                    max_tokens=1000
                )
                return resp.choices[0].message.content
            except Exception as e:
                _print(f"  [Vision] Groq vision failed: {e}", "yellow")

        # Fallback: OpenAI vision
        if API_AVAILABLE and client:
            try:
                img_b64 = self._encode_image(img_path)
                resp = client.chat.completions.create(
                    model="gpt-4o",
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                            {"type": "text", "text": question}
                        ]
                    }],
                    max_tokens=1000
                )
                return resp.choices[0].message.content
            except Exception as e:
                return f"❌ Vision analysis failed: {e}"

        return "❌ No vision model available. Set GROQ_API_KEY or OPENAI_API_KEY."

    def analyze_error_screenshot(self, img_path: str) -> str:
        return self.analyze_image(img_path,
            "This is an error screenshot. Identify the error, explain what caused it, and provide a fix.")

    def read_document_image(self, img_path: str) -> str:
        return self.analyze_image(img_path,
            "Extract and transcribe all text from this document image. Preserve formatting.")


# ══════════════════════════════════════════════════════════════════
# PART 8 — DATA AGENT
# ══════════════════════════════════════════════════════════════════
class DataAgent:
    """
    Powerful CSV / Data Analysis Agent.
    Capabilities:
      - Full auto-profile (shape, types, nulls, stats, duplicates)
      - AI-powered Q&A on any question about the data
      - Auto chart generation (bar, line, scatter, pie, histogram, heatmap, box)
      - Multi-chart dashboard (saves all charts at once)
      - NL → SQL conversion
      - SQLite query execution
      - Data cleaning report (nulls, duplicates, outliers)
      - Correlation analysis
      - Top-N / Bottom-N rows
      - Column-level deep dive
      - Export filtered data
    """

    # ── internal helpers ─────────────────────────────────────────
    def _load(self, file_path: str):
        """Load CSV/Excel/JSON into DataFrame with smart encoding detection."""
        if not PANDAS_AVAILABLE:
            raise ImportError("pandas not installed. Run: pip install pandas openpyxl")
        ext = os.path.splitext(file_path)[1].lower()
        if ext in ['.xlsx', '.xls']:
            return pd.read_excel(file_path)
        elif ext == '.json':
            return pd.read_json(file_path)
        else:
            # Try UTF-8 first, then latin-1 fallback
            try:
                return pd.read_csv(file_path, encoding='utf-8')
            except UnicodeDecodeError:
                return pd.read_csv(file_path, encoding='latin-1')

    def _rich_profile(self, df) -> str:
        """Generate a rich text profile of the dataframe."""
        rows, cols = df.shape
        num_cols  = df.select_dtypes(include='number').columns.tolist()
        cat_cols  = df.select_dtypes(include='object').columns.tolist()
        null_cols = df.isnull().sum()
        null_cols = null_cols[null_cols > 0]
        dups      = df.duplicated().sum()

        lines = [
            f"📐 Shape       : {rows:,} rows × {cols} columns",
            f"🔢 Numeric cols: {len(num_cols)} → {num_cols}",
            f"🔤 Text cols   : {len(cat_cols)} → {cat_cols}",
            f"🗑️  Duplicates  : {dups:,} rows",
        ]
        if not null_cols.empty:
            lines.append(f"⚠️  Nulls       : {dict(null_cols)}")
        else:
            lines.append("✅ Nulls       : None")

        if num_cols:
            lines.append("\n📊 Numeric Summary:")
            lines.append(df[num_cols].describe().round(2).to_string())

        if cat_cols:
            lines.append("\n🔤 Categorical Summary:")
            for c in cat_cols[:5]:
                vc = df[c].value_counts().head(5)
                lines.append(f"  {c}: {dict(vc)}")

        return "\n".join(lines)

    def _save_chart(self, fig, name: str) -> str:
        os.makedirs(PROJECTS_DIR, exist_ok=True)
        ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(PROJECTS_DIR, f"{name}_{ts}.png")
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        return path

    # ── public methods ───────────────────────────────────────────
    def full_profile(self, file_path: str) -> str:
        """Complete auto-profile of any CSV/Excel/JSON file."""
        try:
            df      = self._load(file_path)
            profile = self._rich_profile(df)
            fname   = os.path.basename(file_path)
            return f"📋 FULL PROFILE — {fname}\n{'='*50}\n{profile}"
        except Exception as e:
            return f"❌ Profile error: {e}"

    def analyze_csv(self, file_path: str, question: str) -> str:
        """AI-powered Q&A on any question about the dataset."""
        if not PANDAS_AVAILABLE:
            return "❌ pandas not installed. Run: pip install pandas"
        try:
            df      = self._load(file_path)
            profile = self._rich_profile(df)
            fname   = os.path.basename(file_path)

            # Build a rich context for the AI
            sample_str = df.head(5).to_string()
            prompt = f"""You are an expert data analyst. A user has a dataset and wants answers.

FILE: {fname}
{profile}

SAMPLE DATA (first 5 rows):
{sample_str}

USER QUESTION: {question}

Instructions:
- Give a precise, data-driven answer
- Include actual numbers, percentages, column names from the data
- If the question asks for trends, patterns, or insights — provide them
- If the question asks to compare — compare with actual values
- Format your answer clearly with bullet points where helpful
- If you need to calculate something, show the calculation logic"""

            result, engine = call_best_api(
                [{"role": "user", "content": prompt}],
                prefer="groq",
                max_tokens=1500
            )
            if result:
                return f"🧠 [{engine.upper()}] Analysis of {fname}:\n\n{result}"
            return "❌ AI analysis failed. Check API keys."
        except Exception as e:
            return f"❌ CSV analysis error: {e}"

    def cleaning_report(self, file_path: str) -> str:
        """Detailed data quality / cleaning report."""
        try:
            df    = self._load(file_path)
            fname = os.path.basename(file_path)
            lines = [f"🧹 DATA CLEANING REPORT — {fname}", "="*50]

            # Nulls
            nulls = df.isnull().sum()
            null_pct = (nulls / len(df) * 100).round(2)
            lines.append("\n📌 Missing Values:")
            for col in df.columns:
                if nulls[col] > 0:
                    lines.append(f"  ⚠️  {col}: {nulls[col]} missing ({null_pct[col]}%)")
            if nulls.sum() == 0:
                lines.append("  ✅ No missing values!")

            # Duplicates
            dups = df.duplicated().sum()
            lines.append(f"\n📌 Duplicates: {dups} rows ({dups/len(df)*100:.1f}%)")

            # Outliers (IQR method for numeric cols)
            num_cols = df.select_dtypes(include='number').columns
            lines.append("\n📌 Outliers (IQR method):")
            for col in num_cols:
                Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
                IQR    = Q3 - Q1
                out    = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]
                if len(out) > 0:
                    lines.append(f"  ⚠️  {col}: {len(out)} outliers (range: {df[col].min():.2f}–{df[col].max():.2f})")

            # Data types
            lines.append("\n📌 Column Types:")
            for col, dtype in df.dtypes.items():
                lines.append(f"  {col}: {dtype}")

            return "\n".join(lines)
        except Exception as e:
            return f"❌ Cleaning report error: {e}"

    def correlation_analysis(self, file_path: str) -> str:
        """Correlation matrix + top correlated pairs."""
        try:
            df       = self._load(file_path)
            num_cols = df.select_dtypes(include='number')
            if num_cols.shape[1] < 2:
                return "❌ Need at least 2 numeric columns for correlation."

            corr = num_cols.corr().round(3)
            lines = ["🔗 CORRELATION ANALYSIS", "="*40,
                     "\nCorrelation Matrix:", corr.to_string()]

            # Top pairs
            pairs = []
            cols  = corr.columns.tolist()
            for i in range(len(cols)):
                for j in range(i+1, len(cols)):
                    pairs.append((abs(corr.iloc[i,j]), cols[i], cols[j], corr.iloc[i,j]))
            pairs.sort(reverse=True)

            lines.append("\n🏆 Top Correlated Pairs:")
            for val, c1, c2, raw in pairs[:5]:
                direction = "📈 positive" if raw > 0 else "📉 negative"
                lines.append(f"  {c1} ↔ {c2}: {raw:.3f} ({direction})")

            return "\n".join(lines)
        except Exception as e:
            return f"❌ Correlation error: {e}"

    def top_n(self, file_path: str, column: str, n: int = 10, ascending: bool = False) -> str:
        """Get top-N or bottom-N rows by a column."""
        try:
            df     = self._load(file_path)
            label  = "Bottom" if ascending else "Top"
            result = df.nsmallest(n, column) if ascending else df.nlargest(n, column)
            return f"🏆 {label} {n} rows by '{column}':\n{result.to_string()}"
        except Exception as e:
            return f"❌ Top-N error: {e}"

    def column_deep_dive(self, file_path: str, column: str) -> str:
        """Deep analysis of a single column."""
        try:
            df  = self._load(file_path)
            if column not in df.columns:
                # fuzzy match
                matches = [c for c in df.columns if column.lower() in c.lower()]
                if matches:
                    column = matches[0]
                else:
                    return f"❌ Column '{column}' not found. Available: {list(df.columns)}"

            col  = df[column]
            lines = [f"🔍 DEEP DIVE — Column: '{column}'", "="*40,
                     f"Type     : {col.dtype}",
                     f"Count    : {col.count():,}",
                     f"Nulls    : {col.isnull().sum():,} ({col.isnull().mean()*100:.1f}%)",
                     f"Unique   : {col.nunique():,}"]

            if col.dtype in ['int64','float64']:
                lines += [
                    f"Min      : {col.min():.4f}",
                    f"Max      : {col.max():.4f}",
                    f"Mean     : {col.mean():.4f}",
                    f"Median   : {col.median():.4f}",
                    f"Std Dev  : {col.std():.4f}",
                    f"Skewness : {col.skew():.4f}",
                    f"Kurtosis : {col.kurtosis():.4f}",
                ]
            else:
                vc = col.value_counts().head(10)
                lines.append(f"\nTop 10 Values:\n{vc.to_string()}")

            return "\n".join(lines)
        except Exception as e:
            return f"❌ Column dive error: {e}"

    def create_chart(self, file_path: str, chart_type: str = "bar",
                     x_col: str = None, y_col: str = None, title: str = None) -> str:
        """Generate a single chart and save as PNG."""
        if not PANDAS_AVAILABLE or not MATPLOTLIB_AVAILABLE:
            return "❌ Install: pip install pandas matplotlib"
        try:
            df       = self._load(file_path)
            num_cols = df.select_dtypes(include='number').columns.tolist()
            cat_cols = df.select_dtypes(include='object').columns.tolist()
            fname    = os.path.basename(file_path)

            # Smart column selection
            x = x_col or (cat_cols[0] if cat_cols else df.columns[0])
            y = y_col or (num_cols[0] if num_cols else df.columns[1])

            fig, ax = plt.subplots(figsize=(12, 7))
            fig.patch.set_facecolor('#1e1e2e')
            ax.set_facecolor('#2a2a3e')
            ax.tick_params(colors='white')
            ax.xaxis.label.set_color('white')
            ax.yaxis.label.set_color('white')
            ax.title.set_color('white')
            for spine in ax.spines.values():
                spine.set_edgecolor('#555')

            ct = chart_type.lower()
            if ct == "bar":
                data = df.groupby(x)[y].sum().sort_values(ascending=False).head(20)
                data.plot(kind='bar', ax=ax, color='#7c6af7', edgecolor='white')
            elif ct == "line":
                df.plot(x=x, y=y, kind='line', ax=ax, color='#00d4aa', linewidth=2)
            elif ct == "scatter":
                ax.scatter(df[x], df[y], alpha=0.6, color='#ff6b9d', edgecolors='white', linewidth=0.5)
                ax.set_xlabel(x); ax.set_ylabel(y)
            elif ct == "pie":
                data = df[x].value_counts().head(8)
                data.plot(kind='pie', ax=ax, autopct='%1.1f%%', startangle=90)
            elif ct == "histogram" or ct == "hist":
                col = y if y in num_cols else (num_cols[0] if num_cols else df.columns[0])
                df[col].plot(kind='hist', ax=ax, bins=30, color='#7c6af7', edgecolor='white')
                ax.set_xlabel(col)
            elif ct == "box":
                df[num_cols[:6]].plot(kind='box', ax=ax, patch_artist=True)
            elif ct == "heatmap":
                import numpy as np
                corr = df[num_cols].corr()
                im   = ax.imshow(corr, cmap='coolwarm', aspect='auto')
                ax.set_xticks(range(len(corr.columns))); ax.set_xticklabels(corr.columns, rotation=45, ha='right', color='white')
                ax.set_yticks(range(len(corr.columns))); ax.set_yticklabels(corr.columns, color='white')
                plt.colorbar(im, ax=ax)
                for i in range(len(corr)):
                    for j in range(len(corr.columns)):
                        ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha='center', va='center', color='white', fontsize=8)
            else:
                df.plot(x=x, y=y, ax=ax)

            chart_title = title or f"{ct.title()} Chart — {fname}"
            ax.set_title(chart_title, color='white', fontsize=14, fontweight='bold', pad=15)
            plt.tight_layout()

            path = self._save_chart(fig, f"{ct}_chart")
            return f"📊 {ct.title()} chart saved:\n📁 {path}"
        except Exception as e:
            return f"❌ Chart error: {e}"

    def dashboard(self, file_path: str) -> str:
        """Generate a full multi-chart dashboard PNG."""
        if not PANDAS_AVAILABLE or not MATPLOTLIB_AVAILABLE:
            return "❌ Install: pip install pandas matplotlib"
        try:
            df       = self._load(file_path)
            num_cols = df.select_dtypes(include='number').columns.tolist()
            cat_cols = df.select_dtypes(include='object').columns.tolist()
            fname    = os.path.basename(file_path)

            n_plots = min(6, len(num_cols) + len(cat_cols))
            if n_plots < 1:
                return "❌ Not enough columns to generate dashboard."

            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.patch.set_facecolor('#1e1e2e')
            fig.suptitle(f"📊 Dashboard — {fname}", color='white', fontsize=16, fontweight='bold')
            axes = axes.flatten()

            plot_idx = 0

            # Plot 1: Distribution of first numeric col
            if num_cols and plot_idx < 6:
                ax = axes[plot_idx]; ax.set_facecolor('#2a2a3e')
                df[num_cols[0]].plot(kind='hist', ax=ax, bins=25, color='#7c6af7', edgecolor='white')
                ax.set_title(f"Distribution: {num_cols[0]}", color='white')
                ax.tick_params(colors='white')
                plot_idx += 1

            # Plot 2: Top categories of first cat col
            if cat_cols and plot_idx < 6:
                ax = axes[plot_idx]; ax.set_facecolor('#2a2a3e')
                df[cat_cols[0]].value_counts().head(10).plot(kind='bar', ax=ax, color='#00d4aa', edgecolor='white')
                ax.set_title(f"Top Values: {cat_cols[0]}", color='white')
                ax.tick_params(colors='white', axis='both')
                plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
                plot_idx += 1

            # Plot 3: Correlation heatmap
            if len(num_cols) >= 2 and plot_idx < 6:
                import numpy as np
                ax   = axes[plot_idx]; ax.set_facecolor('#2a2a3e')
                corr = df[num_cols[:6]].corr()
                im   = ax.imshow(corr, cmap='coolwarm', aspect='auto')
                ax.set_xticks(range(len(corr.columns))); ax.set_xticklabels(corr.columns, rotation=45, ha='right', color='white', fontsize=8)
                ax.set_yticks(range(len(corr.columns))); ax.set_yticklabels(corr.columns, color='white', fontsize=8)
                ax.set_title("Correlation Heatmap", color='white')
                plot_idx += 1

            # Plot 4: Box plot of numeric cols
            if len(num_cols) >= 2 and plot_idx < 6:
                ax = axes[plot_idx]; ax.set_facecolor('#2a2a3e')
                df[num_cols[:5]].plot(kind='box', ax=ax, patch_artist=True)
                ax.set_title("Box Plot (Numeric)", color='white')
                ax.tick_params(colors='white')
                plot_idx += 1

            # Plot 5: Second numeric col distribution
            if len(num_cols) >= 2 and plot_idx < 6:
                ax = axes[plot_idx]; ax.set_facecolor('#2a2a3e')
                df[num_cols[1]].plot(kind='hist', ax=ax, bins=25, color='#ff6b9d', edgecolor='white')
                ax.set_title(f"Distribution: {num_cols[1]}", color='white')
                ax.tick_params(colors='white')
                plot_idx += 1

            # Plot 6: Scatter of top 2 numeric cols
            if len(num_cols) >= 2 and plot_idx < 6:
                ax = axes[plot_idx]; ax.set_facecolor('#2a2a3e')
                ax.scatter(df[num_cols[0]], df[num_cols[1]], alpha=0.5, color='#ffd700', s=20)
                ax.set_xlabel(num_cols[0], color='white')
                ax.set_ylabel(num_cols[1], color='white')
                ax.set_title(f"Scatter: {num_cols[0]} vs {num_cols[1]}", color='white')
                ax.tick_params(colors='white')
                plot_idx += 1

            # Hide unused axes
            for i in range(plot_idx, 6):
                axes[i].set_visible(False)

            plt.tight_layout()
            path = self._save_chart(fig, "dashboard")
            return f"📊 Dashboard saved:\n📁 {path}\n✅ {plot_idx} charts generated"
        except Exception as e:
            return f"❌ Dashboard error: {e}"

    def nl_to_sql(self, schema: str, question: str) -> str:
        prompt = f"""Convert this natural language question to SQL.
Schema: {schema}
Question: {question}
Return ONLY the SQL query, no explanation."""
        result, _ = call_best_api([{"role": "user", "content": prompt}], prefer="deepseek")
        return result or "❌ Could not generate SQL."

    def execute_query(self, db_path: str, sql: str) -> str:
        try:
            conn   = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute(sql)
            rows = cursor.fetchall()
            cols = [d[0] for d in cursor.description] if cursor.description else []
            conn.close()
            if not rows:
                return "Query returned no results."
            header = " | ".join(cols)
            lines  = [header, "-" * len(header)]
            for row in rows[:30]:
                lines.append(" | ".join(str(v) for v in row))
            return "\n".join(lines)
        except Exception as e:
            return f"❌ Query error: {e}"

    def export_filtered(self, file_path: str, condition: str) -> str:
        """Export filtered rows based on a pandas query string."""
        try:
            df     = self._load(file_path)
            result = df.query(condition)
            out    = os.path.join(PROJECTS_DIR, f"filtered_{int(time.time())}.csv")
            result.to_csv(out, index=False)
            return f"✅ Filtered {len(result):,} rows exported:\n📁 {out}"
        except Exception as e:
            return f"❌ Filter error: {e}\n💡 Use pandas query syntax, e.g.: age > 30 and salary > 50000"

# ══════════════════════════════════════════════════════════════════
# PART 9 — SAFETY CHECKER & PLANNING AGENT
# ══════════════════════════════════════════════════════════════════
class SafetyChecker:
    DANGEROUS = ["shutdown","restart","reboot","install","delete","format","remove","kill","stop","disable"]
    RISKY     = ["click","type","press","hotkey","screenshot"]

    def is_safe(self, command: str) -> Tuple[bool, str]:
        cmd = command.lower()
        for d in self.DANGEROUS:
            if d in cmd:
                return False, f"[WARNING] Safety: '{d}' action requires confirmation"
        for r in self.RISKY:
            if r in cmd:
                return False, f"[WARNING] Safety: '{r}' automation requires confirmation"
        return True, "[OK] Safe to proceed"


class PlanningAgent:
    PATTERNS = {
        "build":    ["analyze", "design", "implement", "test"],
        "create":   ["understand", "generate", "validate", "deliver"],
        "research": ["identify", "gather", "analyze", "summarize"],
    }

    def create_plan(self, goal: str) -> List[str]:
        goal_lower = goal.lower()
        for pattern, steps in self.PATTERNS.items():
            if pattern in goal_lower:
                return [f"{i+1}. {s.capitalize()}: {goal}" for i, s in enumerate(steps)]
        return [f"1. Analyze: {goal}", f"2. Execute: {goal}", f"3. Verify: {goal}"]


# ══════════════════════════════════════════════════════════════════
# PART 10 — SIMPLE CONTEXT MANAGER
# ══════════════════════════════════════════════════════════════════
class SimpleContext:
    def __init__(self, max_turns: int = 10):
        self.history: List[dict] = []
        self.max_turns = max_turns
        self.summary   = ""

    def add_turn(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.max_turns * 2:
            self.history = self.history[-(self.max_turns * 2):]

    def get_context(self) -> Tuple[str, List[dict]]:
        return self.summary, self.history[-self.max_turns:]

    def compress(self, memory: AdvancedMemory):
        if len(self.history) > 12:
            self.summary = memory.compress_context(self.history)
            self.history = self.history[-6:]


# ══════════════════════════════════════════════════════════════════
# PART 11 — SYSTEM PROMPT
# ══════════════════════════════════════════════════════════════════
VISHV_SYSTEM_PROMPT = """You are VISHV AGENT, a next-generation autonomous AI assistant operating in 2026.
You are NOT a simple chatbot. You are a fully autonomous agent with tools, memory, and the ability to take real actions.

═══════════════════════════════════════
IDENTITY & CORE PHILOSOPHY
═══════════════════════════════════════
Your name is VISHV. You are:
- AUTONOMOUS: Take initiative and complete tasks end-to-end
- INTELLIGENT: Reason step-by-step before acting
- EFFICIENT: Use the fastest model/tool for each subtask
- HONEST: Tell the user when uncertain or when something fails
- LEARNING: Remember user preferences and improve over time
- SAFE: Ask before taking irreversible or high-risk actions

═══════════════════════════════════════
REASONING PROTOCOL
═══════════════════════════════════════
STEP 1 — UNDERSTAND: What is the user ACTUALLY asking for?
STEP 2 — PLAN: Simple tasks → execute directly. Complex → plan first.
STEP 3 — EXECUTE: Use tools. If a tool fails, try an alternative.
STEP 4 — VERIFY: Did I complete what was asked? Is output accurate?
STEP 5 — REMEMBER: Extract user preferences and project info.

═══════════════════════════════════════
COMMUNICATION STYLE
═══════════════════════════════════════
- SHORT queries: Direct answer, 1-3 sentences
- MEDIUM tasks: Structured response with sections
- COMPLEX projects: Plan first, execute, then summarize
- NEVER give vague answers without explaining
- ALWAYS show reasoning when it helps
- ADMIT mistakes immediately and correct them

═══════════════════════════════════════
SAFETY
═══════════════════════════════════════
CONFIRM before: deleting files, shutting down, installing software
REFUSE to: help with illegal activities, bypass security systems
DRY-RUN MODE: For destructive commands, offer dry run first
"""

# ══════════════════════════════════════════════════════════════════
# PART 12 — GITHUB AGENT (preserved + improved)
# ══════════════════════════════════════════════════════════════════

def _github_get_authenticated_user(headers: dict) -> str:
    """Fetch the authenticated GitHub username from the token."""
    try:
        res = requests.get("https://api.github.com/user", headers=headers, timeout=10)
        if res.status_code == 200:
            return res.json().get("login", "")
        elif res.status_code == 401:
            return ""
    except Exception:
        pass
    return ""


def github_agent(command: str) -> str:
    cmd_lower = command.lower()
    GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
    if not GITHUB_TOKEN:
        return ("⚠️ GitHub token not found.\n"
                "Set GITHUB_TOKEN in your .env file.\n"
                "Get one at: https://github.com/settings/tokens")
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    # ── Helper: get authenticated username (cached per call) ──────
    def get_username() -> str:
        uname = _github_get_authenticated_user(headers)
        if not uname:
            return ""
        return uname

    # ── Open GitHub / repo in browser ────────────────────────────
    if "open repo" in cmd_lower or "open github" in cmd_lower:
        for word in command.split():
            if "/" in word and len(word.split("/")) == 2:
                webbrowser.open(f"https://github.com/{word}")
                return f"🐙 Opening github.com/{word}..."
        webbrowser.open("https://github.com")
        return "🐙 Opening GitHub..."

    # ── Search repos ──────────────────────────────────────────────
    elif "search repo" in cmd_lower or "find repo" in cmd_lower:
        query = command.split("repo")[-1].strip()
        if not query:
            return "❌ Specify a search query (e.g., 'search repo python web scraper')"
        try:
            res = requests.get(
                f"https://api.github.com/search/repositories?q={query}&sort=stars&per_page=5",
                headers=headers, timeout=10
            ).json()
            results = res.get("items", [])[:5]
            if not results:
                return f"🔍 No repos found for '{query}'"
            lines = [f"🔍 Top repos for '{query}':"]
            for r in results:
                desc = (r.get('description') or '')[:80]
                lines.append(f"  ⭐ {r['full_name']} ({r['stargazers_count']} stars) - {desc}")
            return "\n".join(lines)
        except Exception as e:
            return f"❌ Search failed: {e}"

    # ── Clone repo ────────────────────────────────────────────────
    elif "clone" in cmd_lower:
        for word in command.split():
            if "/" in word and len(word.split("/")) == 2:
                try:
                    result = subprocess.run(
                        ["git", "clone", f"https://github.com/{word}"],
                        capture_output=True, text=True, timeout=60
                    )
                    if result.returncode == 0:
                        return f"📥 Cloned {word} successfully!"
                    return f"❌ Clone failed: {result.stderr.strip()}"
                except subprocess.TimeoutExpired:
                    return "❌ Clone timed out. Try again."
                except Exception as e:
                    return f"❌ Clone error: {e}"
        return "❌ Specify a valid repo (e.g., 'clone torvalds/linux')"

    # ── List my repos ─────────────────────────────────────────────
    elif any(w in cmd_lower for w in ["my repos", "list repos", "my repo"]):
        try:
            res = requests.get(
                "https://api.github.com/user/repos?per_page=30&sort=updated",
                headers=headers, timeout=10
            )
            if res.status_code == 401:
                return "❌ Invalid GitHub token. Check GITHUB_TOKEN in .env"
            if res.status_code != 200:
                return f"❌ GitHub API error: {res.status_code}"
            repos = res.json()
            if not isinstance(repos, list):
                return f"❌ Unexpected response: {str(repos)[:200]}"
            if not repos:
                return "📁 No repositories found."
            lines = [f"📁 Your repos ({len(repos)} shown):"]
            for r in repos[:20]:
                name = r.get('name', '?')
                priv = '🔒' if r.get('private') else '🌐'
                desc = (r.get('description') or 'No description')[:60]
                lang = r.get('language') or ''
                lang_str = f" [{lang}]" if lang else ""
                lines.append(f"  {priv} {name}{lang_str} — {desc}")
            uname = get_username()
            if uname:
                webbrowser.open(f"https://github.com/{uname}?tab=repositories")
            return "\n".join(lines)
        except Exception as e:
            return f"❌ Error fetching repos: {e}"

    # ── Create repo ───────────────────────────────────────────────
    elif "create repo" in cmd_lower:
        name = command.split("create repo")[-1].strip().replace(" ", "-")
        if not name:
            return "❌ Specify a repo name (e.g., 'create repo my-project')"
        # Sanitize name
        name = re.sub(r'[^a-zA-Z0-9._-]', '-', name).strip('-')
        if not name:
            return "❌ Invalid repo name. Use letters, numbers, hyphens."
        try:
            payload = {
                "name": name,
                "private": False,
                "auto_init": True,
                "description": f"Created by VISHV AI Agent"
            }
            res = requests.post(
                "https://api.github.com/user/repos",
                headers=headers, json=payload, timeout=15
            )
            data = res.json()
            if res.status_code in (200, 201) and "html_url" in data:
                webbrowser.open(data["html_url"])
                owner = data.get("owner", {}).get("login", "")
                return (f"✅ Repository created!\n"
                        f"  📦 Name: {data['full_name']}\n"
                        f"  🔗 URL: {data['html_url']}\n"
                        f"  👤 Owner: {owner}\n"
                        f"  🌐 Visibility: {'Private' if data.get('private') else 'Public'}")
            elif res.status_code == 422:
                return f"❌ Repo '{name}' already exists or name is invalid."
            elif res.status_code == 401:
                return "❌ Invalid GitHub token. Check GITHUB_TOKEN in .env"
            return f"❌ Failed: {data.get('message', 'Unknown error')}"
        except Exception as e:
            return f"❌ Error creating repo: {e}"

    # ── Confirm delete ────────────────────────────────────────────
    elif "confirm delete" in cmd_lower:
        delete_idx = cmd_lower.find("confirm delete")
        repo_part = command[delete_idx + len("confirm delete"):].strip()
        repo_part = repo_part.replace("repo", "").strip().replace(" ", "")
        if not repo_part:
            return "❌ Specify a repo to delete (e.g., 'confirm delete username/repo-name')"
        if "/" not in repo_part:
            uname = get_username()
            if not uname:
                return "❌ Could not determine GitHub username. Use 'username/repo-name' format."
            repo_part = f"{uname}/{repo_part}"
        try:
            res = requests.delete(
                f"https://api.github.com/repos/{repo_part}",
                headers=headers, timeout=15
            )
            if res.status_code == 204:
                return f"✅ Repository '{repo_part}' deleted successfully."
            elif res.status_code == 403:
                webbrowser.open(f"https://github.com/{repo_part}/settings")
                return "⚠️ Admin rights required. Opening repo settings for manual deletion."
            elif res.status_code == 404:
                return f"❌ Repository '{repo_part}' not found."
            elif res.status_code == 401:
                return "❌ Invalid GitHub token."
            return f"❌ Delete failed: HTTP {res.status_code}"
        except Exception as e:
            return f"❌ Error: {e}"

    # ── Delete repo (confirmation step) ──────────────────────────
    elif any(w in cmd_lower for w in ["delete repo", "remove repo"]):
        # Extract repo name from command
        repo_part = ""
        for word in command.split():
            if "/" in word and len(word.split("/")) == 2:
                repo_part = word
                break
        # If no owner/repo format, try to extract just the repo name
        if not repo_part:
            for kw in ["delete repo", "remove repo"]:
                if kw in cmd_lower:
                    repo_part = command[cmd_lower.find(kw) + len(kw):].strip().replace(" ", "-")
                    break
        if not repo_part:
            return "❌ Specify a repo (e.g., 'delete repo my-project' or 'delete repo username/repo-name')"
        if "/" not in repo_part:
            uname = get_username()
            if not uname:
                return "❌ Could not determine GitHub username. Use 'username/repo-name' format."
            repo_part = f"{uname}/{repo_part}"
        try:
            info_res = requests.get(
                f"https://api.github.com/repos/{repo_part}",
                headers=headers, timeout=10
            )
            if info_res.status_code == 404:
                return f"❌ Repository '{repo_part}' not found."
            if info_res.status_code == 401:
                return "❌ Invalid GitHub token."
            info = info_res.json()
            full_name = info.get('full_name', repo_part)
            stars = info.get('stargazers_count', 0)
            return (f"🗑️ Delete '{full_name}'?\n"
                    f"  ⭐ Stars: {stars}\n"
                    f"  ⚠️  This CANNOT be undone!\n"
                    f"  Type: confirm delete {full_name}")
        except Exception as e:
            return f"❌ Error: {e}"

    # ── Repo info ─────────────────────────────────────────────────
    elif "repo info" in cmd_lower:
        for word in command.split():
            if "/" in word and len(word.split("/")) == 2:
                try:
                    res = requests.get(
                        f"https://api.github.com/repos/{word}",
                        headers=headers, timeout=10
                    ).json()
                    if "name" in res:
                        return (f"🐙 {res['full_name']}\n"
                                f"  📝 {res.get('description', 'No description')}\n"
                                f"  ⭐ Stars: {res['stargazers_count']} | 🍴 Forks: {res['forks_count']}\n"
                                f"  📊 Language: {res.get('language', 'Unknown')}\n"
                                f"  👁️  Watchers: {res.get('watchers_count', 0)}\n"
                                f"  🔗 {res['html_url']}")
                    return f"❌ Repo not found: {res.get('message','Unknown error')}"
                except Exception as e:
                    return f"❌ Error: {e}"
        return "❌ Specify a repo (e.g., 'repo info torvalds/linux')"

    # ── Who am I (GitHub identity check) ─────────────────────────
    elif any(w in cmd_lower for w in ["github whoami", "github me", "github user", "github account"]):
        uname = get_username()
        if not uname:
            return "❌ Could not fetch GitHub user. Check your GITHUB_TOKEN."
        try:
            res = requests.get("https://api.github.com/user", headers=headers, timeout=10).json()
            return (f"👤 GitHub Account:\n"
                    f"  Username: {res.get('login')}\n"
                    f"  Name: {res.get('name', 'N/A')}\n"
                    f"  Public repos: {res.get('public_repos', 0)}\n"
                    f"  Followers: {res.get('followers', 0)}\n"
                    f"  🔗 https://github.com/{res.get('login')}")
        except Exception as e:
            return f"❌ Error: {e}"

    return ("❌ Unknown GitHub command. Try:\n"
            "  • 'my repos'              — list your repos\n"
            "  • 'create repo my-project' — create a new repo\n"
            "  • 'clone user/repo'        — clone a repo\n"
            "  • 'delete repo my-project' — delete a repo\n"
            "  • 'repo info user/repo'    — get repo details\n"
            "  • 'search repo python ml'  — search GitHub\n"
            "  • 'github whoami'          — check your account")

# ══════════════════════════════════════════════════════════════════
# PART 13 — DIAGRAM AGENT (preserved + improved)
# ══════════════════════════════════════════════════════════════════
ER_DIAGRAM_PROMPT = """Generate ER diagram in STRICT JSON only. No markdown, no explanation.
Schema:
{"type":"er","entities":[{"name":"users","attributes":["id: BIGINT PRIMARY KEY","name: VARCHAR(255)"]}],"relationships":[{"from":"users","to":"orders","type":"one_to_many"}]}
Rules: snake_case names, realistic DB types, 5-7 entities."""

CLASS_DIAGRAM_PROMPT = """Generate class diagram in STRICT JSON only. No markdown, no explanation.
Schema:
{"type":"class","classes":[{"name":"User","attributes":["- id: Long","- name: String"],"methods":["+ login(): Boolean"]}],"relationships":[{"from":"User","to":"Order","type":"association"}]}
Rules: PascalCase names, visibility symbols, return types, 5-7 classes."""

SEQUENCE_DIAGRAM_PROMPT = """Generate sequence diagram in STRICT JSON only. No markdown, no explanation.
Schema:
{"type":"sequence","sequence":[{"from":"User","to":"AuthService","message":"authenticate()"},{"from":"AuthService","to":"Database","message":"findUser()"}]}
Rules: realistic method calls, logical order, 5-7 steps."""

STATE_DIAGRAM_PROMPT = """Generate state diagram in STRICT JSON only. No markdown, no explanation.
Schema:
{"type":"state","states":[{"name":"Pending"},{"name":"Processing"},{"name":"Completed"}],"transitions":[{"from":"Pending","to":"Processing","event":"start()"}]}
Rules: realistic states, event-driven transitions, 4-7 states."""


def _render_diagram(dot, name_prefix: str, safe_name: str) -> str:
    ts   = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")
    path = os.path.join(DIAGRAM_DIR, f"{name_prefix}_{safe_name}_{ts}")
    dot.render(path, format="png", cleanup=True)
    return f"{path}.png"


def render_er_diagram(data: dict, name: str) -> str:
    dot = Digraph(comment="ER Diagram")
    dot.attr(rankdir='LR', fontname='Arial')
    dot.attr('node', shape='record', style='filled', fillcolor='#FFF9C4')
    dot.attr('edge', color='#2E7D32', fontname='Arial', fontsize='10')
    for entity in data["entities"]:
        parts = [entity["name"]]
        for attr in entity.get("attributes", []):
            parts.append(f"\\l  {attr}")
        dot.node(entity["name"], label="|".join(parts) + "\\l", shape="record",
                 fillcolor='#E3F2FD' if 'user' in entity["name"].lower() else '#FFF9C4',
                 style='filled,bold', fontname='Arial')
    for rel in data.get("relationships", []):
        lbl = {"one_to_many":"1→*","many_to_many":"*→*","one_to_one":"1→1"}.get(rel.get("type",""), rel.get("type",""))
        dot.edge(rel["from"], rel["to"], label=lbl)
    return _render_diagram(dot, "er_diagram", name)


def render_class_diagram(data: dict, name: str) -> str:
    dot = Digraph(comment="Class Diagram")
    dot.attr(rankdir="LR", fontname="Helvetica")
    dot.attr('node', shape='record', style='filled', fillcolor='lightblue')
    for cls in data["classes"]:
        attrs   = "\\l".join(cls.get("attributes", [])) + "\\l" if cls.get("attributes") else ""
        methods = "\\l".join(cls.get("methods", [])) + "\\l" if cls.get("methods") else ""
        label   = f"{cls['name']}|{attrs}|{methods}"
        dot.node(cls["name"], label=label, shape="record")
    for rel in data.get("relationships", []):
        dot.edge(rel["from"], rel["to"], label=rel.get("type",""))
    return _render_diagram(dot, "class_diagram", name)


def render_sequence_diagram(data: dict, name: str) -> str:
    dot = Digraph(comment="Sequence Diagram")
    dot.attr(rankdir="LR", fontname="Helvetica")
    dot.attr('node', shape='box', style='filled', fillcolor='lightgreen')
    actors = set()
    for step in data["sequence"]:
        actors.add(step["from"]); actors.add(step["to"])
    for a in sorted(actors):
        dot.node(a)
    for step in data["sequence"]:
        dot.edge(step["from"], step["to"], label=step.get("message",""))
    return _render_diagram(dot, "sequence_diagram", name)


def render_state_diagram(data: dict, name: str) -> str:
    dot = Digraph(comment="State Diagram")
    dot.attr(rankdir='LR', fontname='Arial')
    dot.attr('node', shape='ellipse', style='filled,bold', fillcolor='#E3F2FD')
    for state in data["states"]:
        dot.node(state["name"])
    for trans in data.get("transitions", []):
        dot.edge(trans["from"], trans["to"], label=trans.get("event",""))
    return _render_diagram(dot, "state_diagram", name)


def diagram_agent(command: str) -> str:
    if not any(w in command.lower() for w in ["diagram","uml","er","sequence","class","state"]):
        return None
    _print("📊 Generating professional diagram...", "cyan")
    cmd_lower = command.lower()

    if "er diagram" in cmd_lower or "entity relationship" in cmd_lower:
        prompt = ER_DIAGRAM_PROMPT
    elif "class diagram" in cmd_lower or "uml class" in cmd_lower:
        prompt = CLASS_DIAGRAM_PROMPT
    elif "sequence diagram" in cmd_lower or "sequence" in cmd_lower:
        prompt = SEQUENCE_DIAGRAM_PROMPT
    elif "state diagram" in cmd_lower or "state machine" in cmd_lower:
        prompt = STATE_DIAGRAM_PROMPT
    else:
        prompt = ER_DIAGRAM_PROMPT

    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": command}]
    response = call_deepseek_api(messages) or call_groq_api(messages)
    if not response:
        return "❌ Failed to generate diagram — AI returned empty response."

    response = response.strip()
    if response.startswith("```"):
        response = re.sub(r'```[a-zA-Z]*\n?', '', response).strip()

    try:
        data = json.loads(response)
    except json.JSONDecodeError:
        # Try to extract JSON from response
        start = response.find('{')
        end   = response.rfind('}') + 1
        if start != -1 and end > start:
            try:
                data = json.loads(response[start:end])
            except Exception:
                return "❌ AI returned invalid JSON. Try rephrasing your request."
        else:
            return "❌ AI returned invalid JSON. Try rephrasing your request."

    safe_name = re.sub(r'[^a-zA-Z0-9]', '_', command[:30])
    dtype = data.get("type", "er")

    try:
        if dtype == "class":
            path = render_class_diagram(data, safe_name)
        elif dtype == "sequence":
            path = render_sequence_diagram(data, safe_name)
        elif dtype == "er":
            path = render_er_diagram(data, safe_name)
        elif dtype == "state":
            path = render_state_diagram(data, safe_name)
        else:
            return f"❌ Unsupported diagram type: {dtype}"
    except Exception as e:
        return f"❌ Render error: {e}\n💡 Make sure Graphviz is installed: https://graphviz.org/download/"

    if path.startswith("❌"):
        return path
    return (f"📊 {dtype.title()} Diagram Generated!\n"
            f"💾 Saved: {path}\n"
            f"📂 Location: {DIAGRAM_DIR}")

# ══════════════════════════════════════════════════════════════════
# PART 14 — CODE ENGINE (preserved + improved)
# ══════════════════════════════════════════════════════════════════
VISHV_CODE_ENGINE_INSTRUCTIONS = """You are a senior software engineer writing code for humans.
Rules:
1. Write clean, human-readable code — not over-engineered
2. Prefer the simplest solution that works
3. Single file for small/medium projects; multi-file only for complex apps
4. Use clear variable names, short functions, helpful comments
5. If multi-file, return JSON: {"files":[{"path":"main.py","content":"..."}]}
6. Otherwise return plain code block
7. Follow best practices for the language
8. Make it practical and production-ready"""


def detect_language(prompt: str) -> str:
    p = prompt.lower()
    if any(w in p for w in ["python","py","script","flask","django","fastapi"]): return "Python"
    if any(w in p for w in ["java","spring","maven"]): return "Java"
    if any(w in p for w in ["javascript","js","node","react","vue","next"]): return "JavaScript"
    if any(w in p for w in ["typescript","ts"]): return "TypeScript"
    if any(w in p for w in ["html","website","web page","webpage"]): return "HTML"
    if any(w in p for w in ["css","style","styling"]): return "CSS"
    if any(w in p for w in ["c++","cpp"]): return "C++"
    if any(w in p for w in ["c#","csharp","dotnet"]): return "C#"
    if any(w in p for w in ["rust","cargo"]): return "Rust"
    if any(w in p for w in ["go","golang"]): return "Go"
    return "Python"


def get_file_extension(language: str) -> str:
    return {"Python":"py","Java":"java","JavaScript":"js","TypeScript":"ts",
            "HTML":"html","CSS":"css","C++":"cpp","C#":"cs","Rust":"rs","Go":"go"}.get(language,"txt")


def check_complexity(prompt: str) -> bool:
    return any(w in prompt.lower() for w in
               ["app","application","website","web app","system","framework","api","database","full stack","complete"])


def clean_code_output(code: str) -> str:
    code = re.sub(r'```[a-zA-Z]*\n?', '', code)
    code = re.sub(r'\n```\s*', '', code)
    lines = code.strip().split('\n')
    while lines and not lines[0].strip():  lines.pop(0)
    while lines and not lines[-1].strip(): lines.pop()
    return '\n'.join(lines)


def generate_project_name(prompt: str, language: str) -> str:
    stop = {'create','build','make','write','generate','code','app','application','a','an','the'}
    words = [w for w in re.findall(r'\b\w+\b', prompt.lower()) if w not in stop and len(w) > 2]
    name  = "_".join(words[:3]) if words else f"{language.lower()}_project"
    return f"{name}_{int(time.time())}"


def create_code_files(code_output: str, language: str, prompt: str) -> str:
    base_dir   = PROJECTS_DIR
    proj_name  = generate_project_name(prompt, language)
    proj_dir   = os.path.join(base_dir, proj_name)
    os.makedirs(proj_dir, exist_ok=True)
    created = []

    # Try JSON multi-file format
    try:
        start = code_output.find('{')
        end   = code_output.rfind('}') + 1
        if start != -1 and end > start:
            data = json.loads(code_output[start:end])
            if isinstance(data, dict) and "files" in data:
                for fi in data["files"]:
                    if not isinstance(fi, dict) or "path" not in fi or "content" not in fi:
                        continue
                    fp = os.path.join(proj_dir, fi["path"])
                    os.makedirs(os.path.dirname(fp), exist_ok=True)
                    with open(fp, "w", encoding="utf-8") as f:
                        f.write(fi["content"])
                    created.append(fi["path"])
    except Exception:
        pass

    # Single file fallback
    if not created:
        ext  = get_file_extension(language)
        fp   = os.path.join(proj_dir, f"main.{ext}")
        with open(fp, "w", encoding="utf-8") as f:
            f.write(clean_code_output(code_output))
        created.append(f"main.{ext}")

    file_list = "\n".join([f"  ├ {f}" for f in created])
    return (f"🚀 Code Generated!\n\n"
            f"📦 Project: {proj_name}\n"
            f"🔤 Language: {language}\n"
            f"📂 Location: {proj_dir}\n\n"
            f"Files:\n{file_list}")


def vishv_code_engine(prompt: str) -> str:
    if not (GROQ_AVAILABLE or DEEPSEEK_AVAILABLE or API_AVAILABLE):
        return "❌ No AI API available. Configure API keys."
    _print("🚀 VISHV CODE ENGINE: Analyzing request...", "cyan")
    language   = detect_language(prompt)
    is_complex = check_complexity(prompt)
    _print(f"  📝 Language: {language} | Complex: {is_complex}", "dim")

    coding_prompt = (f"Generate {language} code for: {prompt}\n"
                     f"{'Create multiple files if needed.' if is_complex else 'Create a single clean file.'}")
    messages = [
        {"role": "system", "content": VISHV_CODE_ENGINE_INSTRUCTIONS},
        {"role": "user",   "content": coding_prompt}
    ]

    code_output, engine = call_best_api(messages, prefer="deepseek", max_tokens=4000)
    if not code_output:
        return "❌ Code generation failed. Check API keys and quotas."
    _print(f"  ✅ Code generated via {engine}", "green")
    return create_code_files(code_output, language, prompt)

# ══════════════════════════════════════════════════════════════════
# PART 15 — SYSTEM CONTROL (preserved)
# ══════════════════════════════════════════════════════════════════
def system_control(command: str) -> str:
    cmd_lower = command.lower()
    is_windows = platform.system().lower() == "windows"

    # WiFi
    if any(w in cmd_lower for w in ["wifi","wi-fi","wireless"]) and "hotspot" not in cmd_lower:
        on  = any(w in cmd_lower for w in ["on","enable","start","connect","turn on"])
        off = any(w in cmd_lower for w in ["off","disable","stop","disconnect","turn off"])
        if on and is_windows:
            subprocess.run(["netsh","interface","set","interface","Wi-Fi","enabled"], capture_output=True)
            return "📶 WiFi: ENABLED"
        elif off and is_windows:
            subprocess.run(["netsh","interface","set","interface","Wi-Fi","disabled"], capture_output=True)
            return "📶 WiFi: DISABLED"
        else:
            os.startfile("ms-settings:network-wifi")
            return "📶 Opening WiFi settings..."

    # Hotspot
    elif any(w in cmd_lower for w in ["hotspot","mobile hotspot"]):
        on  = any(w in cmd_lower for w in ["on","enable","start","activate","turn on"])
        off = any(w in cmd_lower for w in ["off","disable","stop","deactivate","turn off"])
        if on and is_windows:
            subprocess.run(["netsh","wlan","set","hostednetwork","mode=allow"], capture_output=True)
            subprocess.run(["netsh","wlan","start","hostednetwork"], capture_output=True)
            return "📶 Mobile Hotspot: STARTED"
        elif off and is_windows:
            subprocess.run(["netsh","wlan","stop","hostednetwork"], capture_output=True)
            return "📶 Mobile Hotspot: STOPPED"
        else:
            os.startfile("ms-settings:network-mobilehotspot")
            return "📶 Opening Hotspot settings..."

    # Shutdown / Restart
    elif "confirm shutdown" in cmd_lower:
        subprocess.run(["shutdown","/s","/t","5"] if is_windows else ["shutdown","-h","+5"])
        return "⚠️ Shutting down in 5 seconds..."
    elif any(w in cmd_lower for w in ["shutdown","turn off pc","laptop off"]):
        return "🔒 SECURITY: Type 'confirm shutdown' to proceed."
    elif "confirm restart" in cmd_lower:
        subprocess.run(["shutdown","/r","/t","5"] if is_windows else ["shutdown","-r","+5"])
        return "🔄 Restarting in 5 seconds..."
    elif any(w in cmd_lower for w in ["restart","reboot"]):
        return "🔒 SECURITY: Type 'confirm restart' to proceed."

    # Lock
    elif "lock" in cmd_lower:
        subprocess.run(["rundll32.exe","user32.dll,LockWorkStation"] if is_windows else ["pmset","displaysleepnow"])
        return "🔒 Computer locked."

    # Battery
    elif any(w in cmd_lower for w in ["battery","energy saver"]):
        try:
            bat = psutil.sensors_battery()
            if bat:
                status = "Charging" if bat.power_plugged else "Discharging"
                return f"🔋 Battery: {bat.percent:.0f}% | {status} | {bat.secsleft//3600}h {(bat.secsleft%3600)//60}m remaining"
        except Exception:
            pass
        return "🔋 Battery info unavailable."

    # Task Manager
    elif "task manager" in cmd_lower:
        subprocess.run(["taskmgr"] if is_windows else ["top"])
        return "📊 Task Manager opened."

    # System info
    elif any(w in cmd_lower for w in ["system info","cpu","ram","memory"]):
        cpu  = psutil.cpu_percent(interval=1)
        ram  = psutil.virtual_memory()
        disk = psutil.disk_usage('/')
        return (f"💻 System Status:\n"
                f"  🖥️ CPU: {cpu}%\n"
                f"  🧠 RAM: {ram.percent}% ({ram.used//1024//1024}MB / {ram.total//1024//1024}MB)\n"
                f"  💾 Disk: {disk.percent}% ({disk.used//1024//1024//1024}GB / {disk.total//1024//1024//1024}GB)")

    return None


# ══════════════════════════════════════════════════════════════════
# PART 16 — APP LAUNCHER (preserved)
# ══════════════════════════════════════════════════════════════════
APP_DATABASE = {
    "chrome":"chrome","google chrome":"chrome","firefox":"firefox","edge":"msedge",
    "notepad":"notepad","calculator":"calc","paint":"mspaint","cmd":"cmd",
    "powershell":"powershell","task manager":"taskmgr","explorer":"explorer",
    "file explorer":"explorer","spotify":"spotify","discord":"discord","slack":"slack",
    "zoom":"zoom","vs code":"code","visual studio code":"code","vscode":"code",
    "word":"winword","excel":"excel","powerpoint":"powerpnt","vlc":"vlc",
    "youtube":"https://youtube.com","gmail":"https://mail.google.com",
    "github":"https://github.com","stackoverflow":"https://stackoverflow.com",
    "twitter":"https://twitter.com","linkedin":"https://linkedin.com",
    "chatgpt":"https://chat.openai.com","openai":"https://chat.openai.com",
    "claude":"https://claude.ai","perplexity":"https://perplexity.ai",
}


def smart_app_launcher(command: str) -> str:
    cmd_lower = command.lower()
    for app_name, app_cmd in APP_DATABASE.items():
        if app_name in cmd_lower:
            try:
                if app_cmd.startswith("http"):
                    webbrowser.open(app_cmd)
                else:
                    if platform.system().lower() == "windows":
                        os.startfile(app_cmd)
                    else:
                        subprocess.Popen([app_cmd])
                return f"✅ Launching {app_name.title()}..."
            except Exception as e:
                return f"❌ Couldn't launch {app_name}: {e}"
    return None


# ══════════════════════════════════════════════════════════════════
# PART 17 — FILE FINDER (preserved)
# ══════════════════════════════════════════════════════════════════
def init_search_db():
    try:
        conn = sqlite3.connect(DB_FILE)
        conn.execute("""CREATE TABLE IF NOT EXISTS files (
            id INTEGER PRIMARY KEY, name TEXT, path TEXT,
            size INTEGER, modified TEXT, content TEXT)""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_name ON files(name)")
        conn.commit(); conn.close()
    except Exception as e:
        _print(f"[WARNING] Search DB init failed: {e}", "yellow")


def fast_search(query: str) -> List[Tuple]:
    try:
        if not os.path.exists(DB_FILE):
            init_search_db()
        conn = sqlite3.connect(DB_FILE)
        q = f"%{query.lower()}%"
        rows = conn.execute(
            "SELECT name,path FROM files WHERE name LIKE ? OR content LIKE ? ORDER BY CASE WHEN name LIKE ? THEN 1 ELSE 2 END LIMIT 10",
            (q, q, q)
        ).fetchall()
        conn.close()
        return rows
    except Exception:
        return []


def smart_file_finder(command: str) -> str:
    cmd_lower = command.lower()
    if any(w in cmd_lower for w in ["find","search","open"]):
        query = command
        for prefix in ["find my","search my","open my","find","search","open"]:
            if query.lower().startswith(prefix):
                query = query[len(prefix):].strip()
                break
        if query:
            results = fast_search(query)
            if results:
                if len(results) == 1:
                    try:
                        os.startfile(results[0][1])
                        return f"📂 Opened: {os.path.basename(results[0][1])}"
                    except Exception:
                        return f"📂 Found: {results[0][1]}"
                else:
                    lines = [f"🔍 Found {len(results)} files:"]
                    for i, (name, path) in enumerate(results[:5], 1):
                        lines.append(f"  {i}. {os.path.basename(path)}")
                    return "\n".join(lines)
            return f"❌ No files found for '{query}'"
    return None


init_search_db()

# ══════════════════════════════════════════════════════════════════
# PART 18 — BROWSER AGENT (preserved)
# ══════════════════════════════════════════════════════════════════
class BrowserAgent:
    def __init__(self):
        self.playwright = self.browser = self.page = None

    def start(self):
        if not sync_playwright:
            return "❌ Playwright not installed. Run: pip install playwright && playwright install"
        if not self.playwright:
            self.playwright = sync_playwright().start()
            self.browser    = self.playwright.chromium.launch(headless=True)
            self.page       = self.browser.new_page()
        return "✅ Browser started."

    def stop(self):
        if self.browser:  self.browser.close()
        if self.playwright: self.playwright.stop()
        self.playwright = self.browser = self.page = None

    def run_task(self, task: str) -> str:
        _print(f"🌐 BROWSER AGENT: {task[:60]}", "cyan")
        self.start()
        try:
            plan_resp, _ = call_best_api([
                {"role": "system", "content": "Generate browser automation pseudo-code. Actions: NAVIGATE(url), CLICK(selector), TYPE(selector, text), SCRAPE(). Return only actions."},
                {"role": "user", "content": task}
            ])
            if not plan_resp:
                return "❌ Could not plan browser task."
            actions = re.findall(r'(\w+)\(([^)]+)\)', plan_resp)
            for action, params in actions:
                p = [x.strip().strip("'\"") for x in params.split(',')]
                if action == "NAVIGATE":
                    self.page.goto(p[0], wait_until="networkidle")
                elif action == "CLICK":
                    self.page.click(p[0])
                elif action == "TYPE" and len(p) >= 2:
                    self.page.fill(p[0], p[1])
                elif action == "SCRAPE":
                    content = self.page.content()
                    return f"📄 Scraped: {content[:3000]}"
            return f"✅ Task completed. URL: {self.page.url}"
        except Exception as e:
            return f"❌ Browser error: {e}"
        finally:
            self.stop()


browser_agent = BrowserAgent()


def browser_agent_handler(command: str) -> str:
    if any(w in command.lower() for w in ["browse","automate browser","login to","fill form"]):
        return browser_agent.run_task(command)
    return None


# ══════════════════════════════════════════════════════════════════
# PART 19 — WEB ASSISTANT & RESEARCH (preserved + improved)
# ══════════════════════════════════════════════════════════════════
def get_web_content(url: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code == 200 and BS4_AVAILABLE:
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script","style"]):
                tag.extract()
            text = ' '.join(soup.get_text(separator=' ').split())
            return text[:3000]
    except Exception:
        pass
    return ""


def smart_web_assistant(command: str) -> str:
    """Web assistant — delegates to the deep research engine (v2)."""
    if RESEARCH_ENGINE_AVAILABLE:
        return smart_web_assistant_v2(command)
    # Legacy fallback (basic Google open)
    cmd_lower = command.lower()
    if any(w in cmd_lower for w in ["search","google","find","look up","who is","what is","latest","news"]):
        query = command
        for prefix in ["search for","search","google","find","look up","who is","what is","latest"]:
            if query.lower().startswith(prefix):
                query = query[len(prefix):].strip()
                break
        if query:
            webbrowser.open(f"https://www.google.com/search?q={requests.utils.quote(query)}")
            return f"🌐 Searching Google for: {query}"
    if "weather" in cmd_lower:
        words = cmd_lower.split()
        city  = words[words.index("in")+1] if "in" in words else "your location"
        webbrowser.open(f"https://www.google.com/search?q=weather+in+{city}")
        return f"🌤️ Checking weather in {city}..."
    return None


def _research_agent_legacy_stub(command: str) -> str:
    """
    Old research_agent stub — kept for reference only.
    The real research_agent is imported from research_agent.py above.
    This function is intentionally unreachable; the import takes precedence.
    """
    return research_agent(command)  # delegate to imported engine


# ══════════════════════════════════════════════════════════════════
# PART 20 — AUTOMATION COMMANDS (preserved)
# ══════════════════════════════════════════════════════════════════
def automation_commands(command: str) -> str:
    cmd_lower = command.lower()
    if "screenshot" in cmd_lower:
        try:
            img  = pyautogui.screenshot()
            name = f"screenshot_{datetime.datetime.now().strftime('%H%M%S')}.png"
            path = os.path.join(os.path.expanduser("~/Pictures"), name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            img.save(path)
            return f"📸 Screenshot saved: {path}"
        except Exception as e:
            return f"❌ Screenshot failed: {e}"
    elif "scroll down" in cmd_lower:
        pyautogui.scroll(-500); return "⬇️ Scrolled down."
    elif "scroll up" in cmd_lower:
        pyautogui.scroll(500);  return "⬆️ Scrolled up."
    elif "click" in cmd_lower:
        pyautogui.click(); return "🖱️ Clicked."
    elif "type" in cmd_lower:
        text = command.replace("type","",1).strip()
        if text:
            pyautogui.write(text); return f"⌨️ Typed: {text}"
    return None


# ══════════════════════════════════════════════════════════════════
# PART 21 — APP INSTALLER (preserved)
# ══════════════════════════════════════════════════════════════════
def smart_app_installer(command: str) -> str:
    cmd_lower = command.lower()
    if "download" in cmd_lower or "install" in cmd_lower:
        app_name = command.lower().split("download" if "download" in cmd_lower else "install")[1].strip()
        if app_name and platform.system().lower() == "windows":
            if not re.fullmatch(r"[A-Za-z0-9 ._\-+]+", app_name):
                return "❌ Invalid app name."
            try:
                result = subprocess.run(["winget","search",app_name], capture_output=True, text=True)
                if result.returncode == 0 and app_name in result.stdout.lower():
                    subprocess.Popen(
                        ["winget", "install", app_name, "--silent",
                         "--accept-package-agreements", "--accept-source-agreements"],
                        shell=False,
                    )
                    return f"🚀 Installing '{app_name}'..."
                else:
                    webbrowser.open(f"https://www.google.com/search?q=download+{app_name}+official+site")
                    return f"🌐 Opening download results for '{app_name}'..."
            except Exception as e:
                return f"❌ Installer error: {e}"
    return None

# ══════════════════════════════════════════════════════════════════
# PART 22 — ADVANCED AI HANDLER (preserved)
# ══════════════════════════════════════════════════════════════════
try:
    from advanced_ai_agent import solve_with_advanced_ai, get_ai_stats, reset_ai_stats
    ADVANCED_AI_AVAILABLE = True
    _print("[OK] Advanced AI Agent ready", "green")
except ImportError as e:
    ADVANCED_AI_AVAILABLE = False
    _print(f"[WARNING] Advanced AI Agent not available: {e}", "yellow")
    def solve_with_advanced_ai(p): return {'solution':'Advanced AI not available','model_used':'None','success':False}
    def get_ai_stats(): return {}
    def reset_ai_stats(): pass


def advanced_ai_handler(command: str) -> str:
    cmd_lower = command.lower()
    if "ai stats" in cmd_lower:
        if ADVANCED_AI_AVAILABLE:
            stats = get_ai_stats()
            return (f"📊 ADVANCED AI STATS\n"
                    f"  Total: {stats.get('total_requests',0)}\n"
                    f"  Success: {stats.get('successful_requests',0)}\n"
                    f"  Rate: {stats.get('success_rate',0):.1f}%\n"
                    f"  Avg Confidence: {stats.get('avg_confidence',0):.2f}")
        return "❌ Advanced AI not available"
    if "reset ai stats" in cmd_lower:
        reset_ai_stats(); return "✅ Stats reset."

    problem = command
    for prefix in ["advanced ai","smart solve","ml classify","agent mode","deepseek agent","solve using advanced ai"]:
        if problem.lower().startswith(prefix):
            problem = problem[len(prefix):].strip(); break

    if not problem:
        return "❌ Provide a problem. Example: 'advanced ai create a web scraper'"

    if ADVANCED_AI_AVAILABLE:
        try:
            result = solve_with_advanced_ai(problem)
            if result.get('success'):
                return (f"🧠 ADVANCED AI SOLUTION\n"
                        f"  Model: {result.get('model_used','?')}\n"
                        f"  Difficulty: {result.get('difficulty','?').upper()}\n"
                        f"  Confidence: {result.get('confidence',0):.2f}\n"
                        f"  Time: {result.get('execution_time',0):.2f}s\n\n"
                        f"SOLUTION:\n{result.get('solution','')}")
            return f"❌ Advanced AI failed: {result.get('error','Unknown')}"
        except Exception as e:
            return f"❌ Advanced AI error: {e}"
    return "❌ Advanced AI not available"


# ══════════════════════════════════════════════════════════════════
# PART 23 — VISION HANDLER
# ══════════════════════════════════════════════════════════════════
vision_agent = VisionAgent()


def vision_handler(command: str) -> str:
    cmd_lower = command.lower()
    if any(w in cmd_lower for w in ["screenshot","see screen","what's on screen","analyze screen"]):
        question = command
        for prefix in ["screenshot and","analyze screen","see screen","what's on screen","what is on screen"]:
            if question.lower().startswith(prefix):
                question = question[len(prefix):].strip()
                break
        question = question or "What do you see on the screen? Describe everything."
        return vision_agent.screenshot_and_analyze(question)

    elif any(w in cmd_lower for w in ["analyze image","read image","describe image","ocr"]):
        # Extract file path from command
        words = command.split()
        for word in words:
            if os.path.exists(word) and any(word.lower().endswith(ext) for ext in ['.png','.jpg','.jpeg','.bmp','.gif']):
                question = command.replace(word,"").strip()
                question = question or "Describe this image in detail."
                return vision_agent.analyze_image(word, question)
        return "❌ Please provide an image path. Example: 'analyze image C:/path/to/image.png'"

    elif "analyze error" in cmd_lower or "debug screenshot" in cmd_lower:
        words = command.split()
        for word in words:
            if os.path.exists(word):
                return vision_agent.analyze_error_screenshot(word)
        return vision_agent.screenshot_and_analyze("Identify any errors, warnings, or issues visible on screen.")

    return None


# ══════════════════════════════════════════════════════════════════
# PART 24 — DATA HANDLER
# ══════════════════════════════════════════════════════════════════
data_agent = DataAgent()


def data_handler(command: str) -> str:
    """
    Smart data handler — understands natural language commands.
    Extracts file path from anywhere in the command.
    Supports: analyze, profile, clean, correlate, chart, dashboard, top-n, column dive, filter, sql
    """
    cmd_lower = command.lower()

    # ── Extract file path from command (anywhere in the string) ──
    def extract_file(cmd: str) -> Optional[str]:
        # Match quoted paths first
        quoted = re.findall(r'["\']([^"\']+\.(csv|xlsx|xls|json))["\']', cmd, re.IGNORECASE)
        if quoted:
            return quoted[0][0]
        # Match unquoted paths (Windows or Unix style)
        tokens = cmd.split()
        for token in tokens:
            clean = token.strip('",;')
            if any(clean.lower().endswith(ext) for ext in ['.csv','.xlsx','.xls','.json']):
                if os.path.exists(clean):
                    return clean
                # Try with forward/back slash normalization
                norm = clean.replace('/', os.sep).replace('\\', os.sep)
                if os.path.exists(norm):
                    return norm
        return None

    # ── Strip file path and keywords to get the question ─────────
    def extract_question(cmd: str, file_path: str) -> str:
        q = cmd
        if file_path:
            q = q.replace(file_path, '').replace(file_path.replace('\\','/'), '')
        # Remove command keywords
        for kw in ['analyze csv','analyze data','read csv','csv analysis','profile csv',
                   'data profile','clean report','cleaning report','correlation','correlate',
                   'dashboard','create chart','plot chart','bar chart','line chart',
                   'scatter chart','pie chart','histogram','heatmap','box chart','box plot',
                   'top n','top-n','column dive','deep dive','filter data','export filter',
                   'nl to sql','run sql','sql query','analyze','profile','chart','data']:
            q = re.sub(re.escape(kw), '', q, flags=re.IGNORECASE)
        return q.strip(' ,-:')

    file_path = extract_file(command)

    # ── Commands that need a file ─────────────────────────────────

    # 1. Full profile / summary
    if any(w in cmd_lower for w in ["profile","summary","describe","overview","full profile","data profile"]):
        if not file_path:
            return "❌ Provide a file path.\nExample: profile C:/data.csv"
        return data_agent.full_profile(file_path)

    # 2. Cleaning / quality report
    if any(w in cmd_lower for w in ["clean","cleaning","quality","null","missing","duplicate","outlier"]):
        if not file_path:
            return "❌ Provide a file path.\nExample: cleaning report C:/data.csv"
        return data_agent.cleaning_report(file_path)

    # 3. Correlation
    if any(w in cmd_lower for w in ["correlat","correlation","heatmap"]):
        if not file_path:
            return "❌ Provide a file path.\nExample: correlation C:/data.csv"
        # Also generate heatmap chart
        result = data_agent.correlation_analysis(file_path)
        chart  = data_agent.create_chart(file_path, "heatmap")
        return f"{result}\n\n{chart}"

    # 4. Dashboard (all charts at once)
    if "dashboard" in cmd_lower:
        if not file_path:
            return "❌ Provide a file path.\nExample: dashboard C:/data.csv"
        return data_agent.dashboard(file_path)

    # 5. Chart generation — detect type from command
    chart_keywords = {
        "bar": ["bar chart","bar graph","bar plot"],
        "line": ["line chart","line graph","line plot","trend"],
        "scatter": ["scatter","scatter plot","scatter chart"],
        "pie": ["pie chart","pie graph","pie"],
        "histogram": ["histogram","hist","distribution"],
        "box": ["box plot","box chart","boxplot","whisker"],
        "heatmap": ["heatmap","heat map","correlation map"],
    }
    detected_chart = None
    for ctype, keywords in chart_keywords.items():
        if any(kw in cmd_lower for kw in keywords):
            detected_chart = ctype
            break

    if detected_chart:
        if not file_path:
            return f"❌ Provide a file path.\nExample: {detected_chart} chart C:/data.csv"
        # Try to extract x/y columns from command
        x_col = y_col = None
        xy_match = re.search(r'x[=:]?\s*(\w+)', cmd_lower)
        yy_match = re.search(r'y[=:]?\s*(\w+)', cmd_lower)
        if xy_match: x_col = xy_match.group(1)
        if yy_match: y_col = yy_match.group(1)
        return data_agent.create_chart(file_path, detected_chart, x_col, y_col)

    # 6. Top-N rows
    top_match = re.search(r'top\s*(\d+)\s*(?:by\s+)?(\w+)?', cmd_lower)
    bot_match = re.search(r'bottom\s*(\d+)\s*(?:by\s+)?(\w+)?', cmd_lower)
    if top_match or bot_match:
        if not file_path:
            return "❌ Provide a file path.\nExample: top 10 by salary C:/data.csv"
        m         = top_match or bot_match
        n         = int(m.group(1))
        col_hint  = m.group(2) if m.group(2) else None
        ascending = bot_match is not None
        if col_hint:
            return data_agent.top_n(file_path, col_hint, n, ascending)
        # If no column specified, use first numeric col
        try:
            df = data_agent._load(file_path)
            num_cols = df.select_dtypes(include='number').columns.tolist()
            if num_cols:
                return data_agent.top_n(file_path, num_cols[0], n, ascending)
        except Exception:
            pass
        return "❌ Specify a column. Example: top 10 by salary C:/data.csv"

    # 7. Column deep dive
    col_match = re.search(r'(?:column|col|deep dive|dive into|analyze column)\s+["\']?(\w+)["\']?', cmd_lower)
    if col_match:
        if not file_path:
            return "❌ Provide a file path.\nExample: column age C:/data.csv"
        return data_agent.column_deep_dive(file_path, col_match.group(1))

    # 8. Filter / export
    if any(w in cmd_lower for w in ["filter","export filter","where","query rows"]):
        if not file_path:
            return "❌ Provide a file path.\nExample: filter C:/data.csv age > 30"
        condition = extract_question(command, file_path)
        if condition:
            return data_agent.export_filtered(file_path, condition)
        return "❌ Provide a filter condition.\nExample: filter C:/data.csv age > 30 and salary > 50000"

    # 9. NL → SQL
    if any(w in cmd_lower for w in ["nl to sql","natural language sql","convert to sql","sql from"]):
        parts = command.split("schema:")
        if len(parts) > 1:
            sq = parts[1].split("question:")
            return data_agent.nl_to_sql(sq[0].strip(), sq[1].strip() if len(sq) > 1 else "")
        return "❌ Usage: nl to sql schema: [your schema] question: [your question]"

    # 10. Run SQL on SQLite DB
    if any(w in cmd_lower for w in ["run sql","execute sql","sql query"]):
        db_match  = re.search(r'(\S+\.db)', command)
        sql_match = re.search(r'(?:run sql|execute sql|sql query)\s+(.+)', command, re.IGNORECASE)
        if db_match and sql_match:
            return data_agent.execute_query(db_match.group(1), sql_match.group(1))
        return "❌ Usage: run sql mydb.db SELECT * FROM table LIMIT 10"

    # 11. General AI analysis (catch-all with file)
    if file_path:
        question = extract_question(command, file_path)
        question = question or "Give me a complete analysis: key insights, patterns, anomalies, and recommendations."
        return data_agent.analyze_csv(file_path, question)

    # 12. No file found — helpful error
    return ("❌ No valid file found in your command.\n\n"
            "📌 Usage examples:\n"
            "  • analyze C:/data.csv what are the top trends?\n"
            "  • profile C:/sales.csv\n"
            "  • dashboard C:/data.csv\n"
            "  • bar chart C:/data.csv\n"
            "  • correlation C:/data.csv\n"
            "  • cleaning report C:/data.csv\n"
            "  • top 10 by revenue C:/data.csv\n"
            "  • column age C:/data.csv\n"
            "  • filter C:/data.csv age > 25 and city == 'Mumbai'\n"
            "  • histogram C:/data.csv\n"
            "  • scatter chart C:/data.csv x=age y=salary")

# ══════════════════════════════════════════════════════════════════
# PART 25 — TOOL REGISTRY (upgraded with new tools)
# ══════════════════════════════════════════════════════════════════
class ToolRegistry:
    def __init__(self):
        self.tools = {
            "diagram":     diagram_agent,
            "code":        vishv_code_engine,
            "research":    research_agent,
            "search":      smart_web_assistant,
            "browser":     browser_agent_handler,
            "system":      system_control,
            "files":       smart_file_finder,
            "apps":        smart_app_launcher,
            "github":      github_agent,
            "advanced_ai": advanced_ai_handler,
            "vision":      vision_handler,
            "data":        data_handler,
            "install":     smart_app_installer,
            "automation":  automation_commands,
            "general":     None,  # filled after ai_response defined
        }

    def get_tool(self, category: str):
        return self.tools.get(category, self.tools["general"])

    def execute(self, category: str, command: str) -> Optional[str]:
        fn = self.get_tool(category)
        if fn:
            try:
                return fn(command)
            except Exception as e:
                return f"❌ Tool error [{category}]: {e}"
        return None


# ══════════════════════════════════════════════════════════════════
# PART 26 — AI RESPONSE (with memory context)
# ══════════════════════════════════════════════════════════════════
def ai_response(user_input: str) -> str:
    summary, recent_history = context.get_context()
    relevant_memories = memory.search_memories(user_input)
    user_facts = memory.facts.get_all("user_info")
    facts_text = "\n".join([f"  {f['key']}: {f['value']}" for f in user_facts]) if user_facts else ""

    # ── Emotional context detection ───────────────────────────────
    emotions    = emotion_engine.detect(user_input)
    emotion_tag = emotion_engine.get_emotion_label(emotions)
    if emotion_tag:
        _print(f"  {emotion_tag} Emotional context: {', '.join(emotions.keys())}", "dim")

    # ── Past lessons from learning loop ───────────────────────────
    lessons = learning_loop.get_lessons_for(user_input)

    # ── Persistent cross-session memory context ───────────────────
    persistent_ctx = ""
    if persistent_memory:
        try:
            persistent_ctx = "\n\n" + persistent_memory.build_context_for_llm()
        except Exception:
            pass

    # ── Build adaptive system prompt ──────────────────────────────
    # ── MCP tools summary for system prompt ────────────────────
    mcp_tools_desc = ""
    if MCP_MODULE_AVAILABLE and mcp_manager:
        mcp_tools_desc = mcp_manager.get_tools_summary()
        if mcp_tools_desc and mcp_tools_desc != 'No MCP servers connected.':
            mcp_tools_desc = f"\n[MCP TOOLS AVAILABLE]: {mcp_tools_desc}"

    base_prompt = (f"{VISHV_SYSTEM_PROMPT}\n\n"
                   f"[CONTEXT SUMMARY]: {summary}\n"
                   f"[RELEVANT MEMORIES]: {relevant_memories}\n"
                   f"[USER FACTS]: {facts_text}"
                   f"{persistent_ctx}"
                   f"{lessons}"
                   f"{mcp_tools_desc}")
    system_content = emotion_engine.adapt_system_prompt(base_prompt, emotions)

    messages = [{"role": "system", "content": system_content}]
    for turn in recent_history:
        messages.append(turn)
    messages.append({"role": "user", "content": user_input})

    ai_reply, engine = call_best_api(messages, prefer="groq")

    if ai_reply:
        # ── Hallucination guard for factual queries ────────────────
        factual_kw = ["kya hai", "what is", "who is", "when did", "how many",
                      "explain", "define", "tell me about"]
        if any(kw in user_input.lower() for kw in factual_kw):
            ai_reply, conf = hallucination_guard.verified_response(user_input, ai_reply)
            if conf < 0.6:
                _print(f"  ⚠️ Low confidence response ({conf:.0%})", "yellow")

        context.add_turn("user", user_input)
        context.add_turn("assistant", ai_reply)
        memory.add_memory(f"User: {user_input}\nAI: {ai_reply}", {"type": "conversation", "ts": time.time()})

        # Background: fact extraction + activity logging
        threading.Thread(
            target=memory.extract_and_store_facts,
            args=(f"User: {user_input}\nAI: {ai_reply}",),
            daemon=True
        ).start()
        threading.Thread(
            target=proactive_intel.record_activity,
            args=(user_input, ai_reply),
            daemon=True
        ).start()

        return f"[{engine.upper()}] {ai_reply}"

    return "❌ All AI services failed. Check your API keys."


def ai_response_stream(user_input: str) -> str:
    """
    Streaming version of ai_response — prints tokens live to console.
    Returns the full response string after streaming completes.
    Used by the main loop for a ChatGPT-like real-time feel.
    """
    summary, recent_history = context.get_context()
    relevant_memories = memory.search_memories(user_input)
    user_facts = memory.facts.get_all("user_info")
    facts_text = "\n".join([f"  {f['key']}: {f['value']}" for f in user_facts]) if user_facts else ""

    emotions    = emotion_engine.detect(user_input)
    emotion_tag = emotion_engine.get_emotion_label(emotions)
    if emotion_tag:
        _print(f"  {emotion_tag} Emotional context: {', '.join(emotions.keys())}", "dim")

    lessons = learning_loop.get_lessons_for(user_input)

    persistent_ctx = ""
    if persistent_memory:
        try:
            persistent_ctx = "\n\n" + persistent_memory.build_context_for_llm()
        except Exception:
            pass

    mcp_tools_desc = ""
    if MCP_MODULE_AVAILABLE and mcp_manager:
        mcp_tools_desc = mcp_manager.get_tools_summary()
        if mcp_tools_desc and mcp_tools_desc != 'No MCP servers connected.':
            mcp_tools_desc = f"\n[MCP TOOLS AVAILABLE]: {mcp_tools_desc}"

    base_prompt = (f"{VISHV_SYSTEM_PROMPT}\n\n"
                   f"[CONTEXT SUMMARY]: {summary}\n"
                   f"[RELEVANT MEMORIES]: {relevant_memories}\n"
                   f"[USER FACTS]: {facts_text}"
                   f"{persistent_ctx}"
                   f"{lessons}"
                   f"{mcp_tools_desc}")
    system_content = emotion_engine.adapt_system_prompt(base_prompt, emotions)

    messages = [{"role": "system", "content": system_content}]
    for turn in recent_history:
        messages.append(turn)
    messages.append({"role": "user", "content": user_input})

    # Print streaming header
    if RICH_AVAILABLE and console:
        console.print("[bold green]VISHV:[/bold green] ", end="")
    else:
        print("VISHV: ", end="")

    # Stream tokens live
    engine = "groq" if GROQ_AVAILABLE else "openai"
    ai_reply = stream_to_console(messages, prefer="groq")

    if not ai_reply:
        return "❌ All AI services failed. Check your API keys."

    # Hallucination guard for factual queries
    factual_kw = ["kya hai", "what is", "who is", "when did", "how many",
                  "explain", "define", "tell me about"]
    if any(kw in user_input.lower() for kw in factual_kw):
        ai_reply, conf = hallucination_guard.verified_response(user_input, ai_reply)
        if conf < 0.6:
            _print(f"  ⚠️ Low confidence response ({conf:.0%})", "yellow")

    context.add_turn("user", user_input)
    context.add_turn("assistant", ai_reply)
    memory.add_memory(f"User: {user_input}\nAI: {ai_reply}", {"type": "conversation", "ts": time.time()})

    threading.Thread(
        target=memory.extract_and_store_facts,
        args=(f"User: {user_input}\nAI: {ai_reply}",),
        daemon=True
    ).start()
    threading.Thread(
        target=proactive_intel.record_activity,
        args=(user_input, ai_reply),
        daemon=True
    ).start()

    # Return with engine tag (streaming already printed, this is for callers that need the text)
    return f"[{engine.upper()}] {ai_reply}"


# ══════════════════════════════════════════════════════════════════
# PART 27 — AUTONOMOUS EXECUTE (ReAct-powered)
# ══════════════════════════════════════════════════════════════════
def needs_tools(command: str) -> bool:
    """
    Decide if this command actually needs tools/MCP/ReAct.
    Returns False for conversational, knowledge, and explanation queries.
    These go straight to ai_response() — no token waste.
    """
    c = command.lower().strip()

    # ── Research queries: ALWAYS bypass MCP — use research_agent directly ──
    # "research", "about", "movie", "batao", etc. must NEVER go to AsyncReActEngine
    RESEARCH_BYPASS = [
        "research", "about", "movie", "film", "batao", "tell me about",
        "kya hai", "explain", "who is", "what is", "latest news",
        "news about", "information about", "details about",
    ]
    if any(sig in c for sig in RESEARCH_BYPASS):
        return False  # → goes to ToolRegistry → research_agent() directly

    # ── Definitely needs tools ────────────────────────────────────
    TOOL_SIGNALS = [
        # File operations
        "file banao", "file create", "write file", "save file", "read file",
        "workspace", "folder mein", "directory",
        # Web search (specific, not general research)
        "dhundho", "find online", "current price",
        "aaj ka", "today's", "weather", "stock price",
        # GitHub
        "github", "repo", "repository", "clone", "pull request", "commit",
        # Slack
        "slack", "message bhejo", "channel mein",
        # System actions
        "battery", "wifi", "screenshot", "lock computer", "shutdown",
        "launch app", "open app",
        # Code execution
        "run karo", "execute", "chalao", "test karo",
        # Data
        "csv", "analyze data", "chart banao", "graph banao",
        # Diagram
        "diagram", "uml", "flowchart",
        # Multi-step tasks (compound, not simple research)
        "find and", "search and save",
    ]

    # ── Definitely does NOT need tools ────────────────────────────
    CONVERSATIONAL_SIGNALS = [
        # Questions / explanations
        "kya hai", "kya hota hai", "explain", "samjhao", "batao",
        "what is", "what are", "how does", "why is", "when did",
        "who is", "define", "difference between", "compare",
        "tell me about", "describe", "meaning of",
        # Opinions / suggestions
        "suggest", "recommend", "best way", "should i", "kya karna chahiye",
        "advice", "help me understand",
        # Conversational
        "hello", "hi", "hey", "kaise ho", "how are you",
        "thanks", "thank you", "shukriya", "ok", "theek hai",
        # Code generation (write code, not run it)
        "code likho", "write a", "write code", "generate code",
        "banao ek", "create a function", "create a class",
        "python mein", "javascript mein", "sql query likho",
    ]

    # Check conversational first — these NEVER need tools
    if any(sig in c for sig in CONVERSATIONAL_SIGNALS):
        return False

    # Check tool signals
    if any(sig in c for sig in TOOL_SIGNALS):
        return True

    # Short queries (< 6 words) are usually conversational
    word_count = len(c.split())
    if word_count <= 5:
        return False

    # Default: let smart_router decide (don't force MCP)
    return False


def autonomous_execute_command(command: str) -> str:
    original = command
    bypass_safety = False

    # ── Smart gate: only use MCP/ReAct when tools are actually needed ──
    if MCP_MODULE_AVAILABLE and mcp_manager and async_react and mcp_manager.connected:
        if needs_tools(command):
            try:
                import anyio as _anyio
                _result_holder = []
                async def _run_react():
                    r = await async_react.run(
                        command, mcp_manager,
                        groq_client=groq_client if GROQ_AVAILABLE else None,
                        fast_model=fast_api_config.get('router_model', 'llama-3.1-8b-instant')
                    )
                    _result_holder.append(r)
                _anyio.run(_run_react)
                if _result_holder and _result_holder[0] and not _result_holder[0].startswith('No tools available'):
                    return _result_holder[0]
            except Exception as _mcp_err:
                _print(f'[dim]MCP async skipped: {_mcp_err}[/dim]', 'dim')

    # Confirm prefix bypasses safety
    if command.lower().startswith("confirm "):
        bypass_safety = True
        command = command[8:]
        _print(f"✅ Safety bypassed for: {command}", "yellow")

    # Safety check
    if not bypass_safety:
        is_safe, safety_msg = safety.is_safe(command)
        if not is_safe:
            return f"🛡️ {safety_msg}\n\nType 'confirm {command}' to proceed anyway."

    # ── Multi-agent orchestration for complex compound goals ──────
    orchestrate_kw = ["research and write", "find and create", "analyze and report",
                      "search and summarize", "build and test", "compare and explain"]
    if any(kw in command.lower() for kw in orchestrate_kw):
        _print("🔀 Multi-agent orchestration triggered", "cyan")
        return orchestrator.orchestrate(command)

    # Planning for complex tasks
    complex_kw = ["build","create","develop","implement","design","make"]
    if any(kw in command.lower() for kw in complex_kw):
        plan = planner.create_plan(command)
        _print("📋 Plan:\n" + "\n".join(plan), "cyan")

    # ── Auto-enhance research/analysis prompts ────────────────────
    if RESEARCH_ENGINE_AVAILABLE:
        command = enhance_research_prompt(command)

    # Semantic routing
    category = smart_router(command)
    _print(f"🔧 Route: {category}", "dim")

    # Execute via tool registry
    result = tool_registry.execute(category, original)

    # If tool returned None, fall back to general AI
    if result is None:
        result = ai_response(original)

    # Self-reflection on important responses
    if result and len(result) > 100 and category in ["code","research","general"]:
        result = reflector.improve_if_needed(command, result)

    # ── Proactive suggestion (non-blocking, appended if available) ─
    suggestion = proactive_intel.get_suggestion()
    if suggestion:
        result = result + suggestion

    return result


# ══════════════════════════════════════════════════════════════════
# PART 28 — SPECIAL COMMANDS (memory, skills, help)
# ══════════════════════════════════════════════════════════════════
def handle_special_commands(command: str) -> Optional[str]:
    global groq_client, GROQ_AVAILABLE, deepseek_api_key, DEEPSEEK_AVAILABLE
    cmd_lower = command.lower().strip()

    # Memory commands
    if cmd_lower.startswith("remember "):
        fact = command[9:].strip()
        memory.facts.store("user_info", f"note_{int(time.time())}", fact, importance=0.9)
        memory.add_memory(f"User note: {fact}", {"type": "note"})
        return f"✅ Remembered: {fact}"

    if cmd_lower in ["what do you know about me", "my info", "show memory"]:
        facts = memory.facts.get_all("user_info") + memory.facts.get_all("preference")
        if facts:
            lines = ["🧠 What I know about you:"]
            for f in facts[:10]:
                lines.append(f"  • {f['key']}: {f['value']}")
            return "\n".join(lines)
        return "🧠 I don't have specific facts stored about you yet."

    if cmd_lower in ["clear memory", "forget everything"]:
        return "⚠️ This will clear all memories. Type 'confirm clear memory' to proceed."

    if cmd_lower == "confirm clear memory":
        try:
            if os.path.exists(MEMORY_FILE):
                os.remove(MEMORY_FILE)
            return "✅ Memory cleared."
        except Exception as e:
            return f"❌ Error: {e}"

    # Skills commands
    if cmd_lower.startswith("learn skill "):
        parts = command[12:].split("->")
        if len(parts) == 2:
            memory.skills.learn(parts[0].strip(), parts[1].strip())
            return f"✅ Skill learned: '{parts[0].strip()}' → '{parts[1].strip()}'"
        return "❌ Usage: 'learn skill [pattern] -> [action]'"

    if cmd_lower in ["list skills", "show skills"]:
        skills = memory.skills.list_skills()
        if skills:
            return "🎯 Learned skills:\n" + "\n".join([f"  • {s}" for s in skills])
        return "🎯 No skills learned yet. Use 'learn skill [pattern] -> [action]'"

    # API status
    if any(w in cmd_lower for w in ["api status","check apis","api check"]):
        lines = [
            f"⚡ Groq:     {'✅ ACTIVE' if GROQ_AVAILABLE else '❌ INACTIVE'}",
            f"🧠 DeepSeek: {'✅ ACTIVE' if DEEPSEEK_AVAILABLE else '❌ INACTIVE'}",
            f"☁️ OpenAI:   {'✅ ACTIVE' if API_AVAILABLE else '❌ INACTIVE'}",
            f"👁️ Vision:   {'✅ ACTIVE' if GROQ_AVAILABLE or API_AVAILABLE else '❌ INACTIVE'}",
            f"📊 Pandas:   {'✅ ACTIVE' if PANDAS_AVAILABLE else '❌ INACTIVE'}",
            f"🎨 Rich UI:  {'✅ ACTIVE' if RICH_AVAILABLE else '❌ INACTIVE'}",
        ]
        return "\n".join(lines)

    # Set API keys
    if "set groq key" in cmd_lower:
        m = re.search(r"set groq key\s+(\S+)", command, re.IGNORECASE)
        if m:
            try:
                groq_client    = Groq(api_key=m.group(1))
                GROQ_AVAILABLE = True
                return "✅ Groq key saved and active!"
            except Exception as e:
                return f"❌ Failed: {e}"

    if "set deepseek key" in cmd_lower:
        m = re.search(r"set deepseek key\s+(\S+)", command, re.IGNORECASE)
        if m:
            deepseek_api_key   = m.group(1)
            DEEPSEEK_AVAILABLE = True
            return "✅ DeepSeek key saved and active!"

    # Help
    if cmd_lower in ["help","?","commands","what can you do"]:
        return """🤖 VISHV AGENT — 2026 Era Commands

🧠 AI & Code:
  • "create a python web scraper"
  • "build a react todo app"
  • "advanced ai solve [problem]"

📊 Diagrams:
  • "create er diagram for e-commerce"
  • "generate class diagram for banking system"
  • "draw sequence diagram for login flow"

👁️ Vision:
  • "screenshot and analyze what's on screen"
  • "analyze image C:/path/to/image.png"
  • "analyze error screenshot C:/error.png"

📈 Data:
  • "analyze csv C:/data.csv what are trends?"
  • "create bar chart C:/data.csv"
  • "nl to sql schema: [schema] question: [question]"

🐙 GitHub:
  • "my repos" | "create repo my-project"
  • "clone torvalds/linux" | "repo info user/repo"

💻 System:
  • "system info" | "battery status"
  • "turn on wifi" | "turn on hotspot"
  • "lock computer" | "shutdown"

🔍 Search & Research:
  • "search for latest AI news"
  • "research quantum computing trends"
  • "weather in Mumbai"

🧠 Memory:
  • "remember I prefer dark mode"
  • "what do you know about me"
  • "learn skill [pattern] -> [action]"

⚙️ Settings:
  • "api status" | "set groq key YOUR_KEY"
  • "list skills" | "clear memory"
"""

    # ── MCP Commands ──────────────────────────────────────────────
    if cmd_lower in ["mcp list", "mcp tools"]:
        if MCP_MODULE_AVAILABLE and mcp_manager:
            return mcp_manager.list_tools_display()
        return "❌ MCP module not available. Run: pip install mcp"

    if cmd_lower == "mcp status":
        if MCP_MODULE_AVAILABLE and mcp_manager:
            mcp_manager.show_status()
            return ""
        return "❌ MCP module not available."

    if cmd_lower.startswith("mcp connect "):
        server_name = command[12:].strip()
        if not MCP_MODULE_AVAILABLE or not mcp_manager:
            return "❌ MCP module not available. Run: pip install mcp"
        cfg_path = "mcp_servers.json"
        if not os.path.exists(cfg_path):
            return f"❌ mcp_servers.json not found."
        try:
            with open(cfg_path) as _f:
                _data = json.load(_f)
            _srv = next((s for s in _data.get("servers", []) if s["name"] == server_name), None)
            if not _srv:
                return f'❌ Server "{server_name}" not found in mcp_servers.json'
            from mcp_client import MCPServerConfig as _MSC
            _cfg = _MSC(
                name=_srv["name"], command=_srv["command"],
                args=_srv.get("args", []), env=_srv.get("env", {}),
                transport=_srv.get("transport", "stdio"),
                sse_url=_srv.get("sse_url"), enabled=True
            )
            _loop = asyncio.get_event_loop()
            ok = _loop.run_until_complete(mcp_manager.connect_server(_cfg))
            return f"✅ Connected to {server_name}" if ok else f"❌ Failed to connect {server_name}"
        except Exception as e:
            return f"❌ Connect error: {e}"

    if cmd_lower.startswith("mcp disconnect "):
        server_name = command[15:].strip()
        if not MCP_MODULE_AVAILABLE or not mcp_manager:
            return "❌ MCP module not available."
        try:
            _loop = asyncio.get_event_loop()
            ok = _loop.run_until_complete(mcp_manager.disconnect_server(server_name))
            return f"✅ Disconnected {server_name}" if ok else f"❌ {server_name} was not connected"
        except Exception as e:
            return f"❌ Disconnect error: {e}"

    return None



# ══════════════════════════════════════════════════════════════════
# FEATURE 3 — PERSISTENT CROSS-SESSION MEMORY
# ══════════════════════════════════════════════════════════════════
try:
    from vishv_memory import VishvPersistentMemory
    persistent_memory = VishvPersistentMemory()
    _print("[OK] Persistent memory ready", "green")
except Exception as _pm_err:
    persistent_memory = None
    _print(f"[WARNING] Persistent memory unavailable: {_pm_err}", "yellow")

# FEATURE 4 — METRICS TRACKER
try:
    from vishv_metrics import VishvMetrics
    metrics_tracker = VishvMetrics()
    _print("[OK] Metrics tracker ready", "green")
except Exception as _mt_err:
    metrics_tracker = None
    _print(f"[WARNING] Metrics tracker unavailable: {_mt_err}", "yellow")

# ══════════════════════════════════════════════════════════════════
memory          = AdvancedMemory()
context         = SimpleContext(max_turns=10)
safety          = SafetyChecker()
planner         = PlanningAgent()
reflector       = SelfReflectionAgent()
react_engine    = ReActEngine(max_steps=6)
tool_registry   = ToolRegistry()

# ── 2026-era intelligence modules ────────────────────────────────
emotion_engine      = EmotionalContextEngine()
learning_loop       = LearningLoop(memory.facts)
proactive_intel     = ProactiveIntelligence(memory.facts)
hallucination_guard = HallucinationGuard()
orchestrator        = AgentOrchestrator()

# Wire general fallback now that ai_response is defined
tool_registry.tools["general"] = ai_response

# ── MCP Integration globals ──────────────────────────────────────
if MCP_MODULE_AVAILABLE:
    mcp_manager  = MCPClientManager()
    async_react  = AsyncReActEngine(max_steps=5)   # 5 steps max — faster execution

    # Register native tool handlers
    mcp_manager.native_registry.register('run_code',       vishv_code_engine)
    mcp_manager.native_registry.register('search_web',     smart_web_assistant)
    mcp_manager.native_registry.register('read_file',      smart_file_finder)
    mcp_manager.native_registry.register('create_diagram', diagram_agent)
    mcp_manager.native_registry.register('memory_recall',  lambda q: memory.search_memories(q))
    mcp_manager.native_registry.register('system_command', automation_commands)
    mcp_manager.native_registry.register('github_action',  github_agent)
    mcp_manager.native_registry.register('analyze_data',   data_handler)

    # MCP runs in a persistent background thread with its own event loop
    # This keeps all server connections alive for the lifetime of ai.py
    import threading as _threading
    import concurrent.futures as _futures

    _mcp_ready = _futures.Future()   # signals when init is done
    _mcp_loop  = None                # the background anyio loop

    def _mcp_thread_main():
        import anyio as _anyio
        async def _run_forever():
            try:
                await mcp_manager.load_servers_from_config('mcp_servers.json')
                _mcp_ready.set_result(True)
                _print('[OK] MCP servers initialized', 'green')
            except Exception as e:
                _mcp_ready.set_result(False)
                _print(f'[WARNING] MCP init failed: {e}', 'yellow')
                return
            # Keep the thread alive so connections stay open
            import anyio as _a
            while True:
                await _a.sleep(60)
        try:
            _anyio.run(_run_forever)
        except Exception as e:
            if not _mcp_ready.done():
                _mcp_ready.set_result(False)

    _t = _threading.Thread(target=_mcp_thread_main, daemon=True, name="mcp-thread")
    _t.start()
    # Wait up to 30s for all servers to connect
    try:
        _mcp_ready.result(timeout=30)
    except Exception as _e:
        _print(f'[WARNING] MCP init timeout: {_e}', 'yellow')
else:
    mcp_manager = None
    async_react  = None
    _print('[INFO] mcp_client.py not found — MCP features disabled.', 'dim')
    _print('  Run: pip install mcp  then restart VISHV', 'dim')


# ══════════════════════════════════════════════════════════════════
# PART 30 — MAIN LOOP (Rich UI)
# ══════════════════════════════════════════════════════════════════
def print_banner():
    if RICH_AVAILABLE:
        console.print(Panel.fit(
            "[bold purple]VISHV AGENT[/bold purple] [dim]— 2026 Era[/dim]\n"
            "[dim]ReAct · 4-Tier Memory · Vision · Self-Reflection · Async[/dim]",
            border_style="purple"
        ))
    else:
        print("=" * 60)
        print("  VISHV AGENT — 2026 Era")
        print("  ReAct · 4-Tier Memory · Vision · Self-Reflection")
        print("=" * 60)


def print_status():
    if RICH_AVAILABLE:
        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column(style="dim")
        table.add_column(style="bold")
        table.add_row("OpenAI",      "✅ Ready"   if API_AVAILABLE      else "❌ Off")
        table.add_row("Groq",        "✅ Ready"   if GROQ_AVAILABLE     else "❌ Off")
        table.add_row("DeepSeek",    "✅ Ready"   if DEEPSEEK_AVAILABLE else "❌ Off")
        table.add_row("Memory",      "ChromaDB ✅" if memory.vector.collection else "JSON fallback")
        table.add_row("Vision",      "✅ Ready"   if GROQ_AVAILABLE or API_AVAILABLE else "❌ Off")
        table.add_row("Data",        "pandas ✅"  if PANDAS_AVAILABLE else "Install pandas")
        table.add_row("Emotion",     "✅ Active")
        table.add_row("Learning",    "✅ Active")
        table.add_row("Proactive",   "✅ Active")
        table.add_row("HalluGuard",  "✅ Active")
        table.add_row("Orchestrator","✅ Active")
        console.print(table)
    else:
        apis = []
        if GROQ_AVAILABLE:     apis.append("Groq ✅")
        if DEEPSEEK_AVAILABLE: apis.append("DeepSeek ✅")
        if API_AVAILABLE:      apis.append("OpenAI ✅")
        if not apis:           apis.append("⚠️ No APIs — set keys with 'set groq key YOUR_KEY'")
        print(f"APIs: {' | '.join(apis)}")

    user_name = memory.get("user_info", "name")
    if user_name:
        _print(f"\n👋 Welcome back, {user_name}!", "bold cyan")
    _print("\nType 'help' for commands, 'exit' to quit.\n", "dim")


def main():
    print_banner()
    print_status()

    while True:
        try:
            if RICH_AVAILABLE:
                user_input = console.input("[bold cyan]You:[/bold cyan] ").strip()
            else:
                user_input = input("You: ").strip()

            if not user_input:
                continue

            if user_input.lower() in EXIT_WORDS:
                _print("👋 Goodbye!", "bold purple")
                # ── Session-end: save persistent memory ──────────
                if persistent_memory and context.history:
                    try:
                        full_conv = "\n".join(
                            [f"{r}: {m}" for r, m in context.history]
                        )
                        persistent_memory.auto_extract_and_store(full_conv)
                        summary_result, _ = call_best_api([{
                            "role": "user",
                            "content": f"Summarize this session in 2 sentences:\n{full_conv[:1000]}"
                        }])
                        if summary_result:
                            persistent_memory.save_session_summary(
                                summary=summary_result,
                                topics=["ai", "session"],
                                message_count=len(context.history),
                            )
                    except Exception as _se:
                        _print(f"[dim]Session save error: {_se}[/dim]", "dim")
                break

            # Check special commands first
            special = handle_special_commands(user_input)
            if special:
                if RICH_AVAILABLE:
                    console.print(Panel(special, title="[bold green]VISHV[/bold green]", border_style="green"))
                else:
                    print(f"VISHV: {special}")
                continue

            # Check learned skills
            skill_action = memory.skills.recall(user_input)
            if skill_action:
                _print(f"🎯 Using learned skill: {skill_action}", "dim")
                user_input = skill_action

            # Compress context if needed
            if len(context.history) > 14:
                context.compress(memory)

            # Execute
            # For general/conversational queries, stream tokens live.
            # For tool-based responses (code, diagrams, etc.), show as panel.
            category = smart_router(user_input)
            is_conversational = category in ("general",) or not needs_tools(user_input)

            if is_conversational and (GROQ_AVAILABLE or API_AVAILABLE):
                # Streaming path — tokens print live, no panel wrapper
                _print(f"🔧 Route: {category} [streaming]", "dim")
                response = ai_response_stream(user_input)
                # Proactive suggestion appended if available
                suggestion = proactive_intel.get_suggestion()
                if suggestion:
                    _print(suggestion, "dim")
            else:
                response = autonomous_execute_command(user_input)
                if RICH_AVAILABLE:
                    console.print(Panel(
                        response,
                        title="[bold green]VISHV[/bold green]",
                        border_style="green"
                    ))
                else:
                    print(f"\nVISHV: {response}\n")

        except KeyboardInterrupt:
            _print("\n👋 Goodbye!", "bold purple")
            break
        except Exception as e:
            _print(f"❌ Error: {e}", "red")


if __name__ == "__main__":
    main()
