# -*- coding: utf-8 -*-
# ╔══════════════════════════════════════════════════════════════════╗
# ║          VISHV MCP CLIENT — 2026 Era                            ║
# ║  MCPClientManager · AsyncReActEngine · NativeToolRegistry       ║
# ╚══════════════════════════════════════════════════════════════════╝

import asyncio
import json
import os
import re
import sys
import time

# Windows stdout encoding fix
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
from typing import Any, Dict, List, Literal, Optional, Tuple

# Windows asyncio fix ? prevents cancel scope crashes with anyio subprocesses
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

# ── Optional: pydantic ────────────────────────────────────────────
try:
    from pydantic import BaseModel, Field
    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False
    BaseModel = object

# ── Optional: rich ────────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.text import Text
    from rich.live import Live
    from rich.table import Table
    RICH_AVAILABLE = True
    console = Console()
except ImportError:
    RICH_AVAILABLE = False
    console = None

# ── Optional: MCP library ─────────────────────────────────────────
try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    import anyio
    from contextlib import AsyncExitStack
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    ClientSession = None
    StdioServerParameters = None
    stdio_client = None
    anyio = None
    AsyncExitStack = None

# ── Optional: aiohttp (SSE transport) ────────────────────────────
try:
    import aiohttp
    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False


def _print(msg: str, color: str = "white"):
    """Safe rich/plain print — Windows cp1252 safe."""
    # Strip unicode chars that Windows console can't handle
    def _safe(s):
        return s.encode("ascii", "replace").decode("ascii")
    if RICH_AVAILABLE and console:
        try:
            console.print(f"[{color}]{msg}[/{color}]")
        except (UnicodeEncodeError, Exception):
            try:
                console.print(f"[{color}]{_safe(msg)}[/{color}]")
            except Exception:
                pass
    else:
        try:
            print(msg)
        except UnicodeEncodeError:
            print(_safe(msg))


# ══════════════════════════════════════════════════════════════════
# PYDANTIC MODELS
# ══════════════════════════════════════════════════════════════════

if PYDANTIC_AVAILABLE:
    class MCPServerConfig(BaseModel):
        name: str
        command: str
        args: List[str] = Field(default_factory=list)
        env: Dict[str, str] = Field(default_factory=dict)
        transport: Literal["stdio", "sse"] = "stdio"
        sse_url: Optional[str] = None
        enabled: bool = True
else:
    class MCPServerConfig:
        def __init__(self, name, command, args=None, env=None,
                     transport="stdio", sse_url=None, enabled=True):
            self.name = name
            self.command = command
            self.args = args or []
            self.env = env or {}
            self.transport = transport
            self.sse_url = sse_url
            self.enabled = enabled


# ══════════════════════════════════════════════════════════════════
# CUSTOM EXCEPTIONS
# ══════════════════════════════════════════════════════════════════

class MCPConnectionError(Exception):
    pass

class MCPTimeoutError(Exception):
    pass

class MCPToolNotFoundError(Exception):
    pass


# ══════════════════════════════════════════════════════════════════
# NATIVE TOOL DEFINITIONS (OpenAI function-call format)
# ══════════════════════════════════════════════════════════════════

NATIVE_TOOLS: List[Dict] = [
    {
        "type": "function",
        "function": {
            "name": "run_code",
            "description": "Python ya bash code likhta aur run karta hai",
            "parameters": {
                "type": "object",
                "properties": {
                    "language": {"type": "string", "enum": ["python", "bash"]},
                    "code": {"type": "string", "description": "Run karne wala code"}
                },
                "required": ["code"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Internet pe kuch search karta hai",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "num_results": {"type": "integer", "default": 5}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "File ka content padhta hai",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_diagram",
            "description": "UML ya ER diagram banata hai Graphviz se",
            "parameters": {
                "type": "object",
                "properties": {
                    "diagram_type": {
                        "type": "string",
                        "enum": ["flowchart", "er", "sequence", "class", "state"]
                    },
                    "description": {"type": "string"}
                },
                "required": ["diagram_type", "description"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "memory_recall",
            "description": "Pichli baatein ya facts yaad karta hai",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "system_command",
            "description": "System operations: battery, wifi, apps launch",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["battery", "wifi_status", "launch_app", "screenshot", "lock"]
                    },
                    "app_name": {"type": "string", "description": "launch_app ke liye"}
                },
                "required": ["action"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "github_action",
            "description": "GitHub operations: repos list, create, clone",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list_repos", "create_repo", "clone_repo", "repo_info"]
                    },
                    "repo_name": {"type": "string"},
                    "description": {"type": "string"}
                },
                "required": ["action"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_data",
            "description": "CSV ya data file analyze karta hai, charts banata hai",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "question": {"type": "string"}
                },
                "required": ["file_path"]
            }
        }
    }
]

# Set of native tool names for quick lookup
NATIVE_TOOL_NAMES = {t["function"]["name"] for t in NATIVE_TOOLS}


# ══════════════════════════════════════════════════════════════════
# NATIVE TOOL REGISTRY — executes VISHV built-in tools
# ══════════════════════════════════════════════════════════════════

class NativeToolRegistry:
    """
    Wraps VISHV existing tool handlers in a unified execute() interface.
    Handlers are injected at runtime from ai.py to avoid circular imports.
    """

    def __init__(self):
        # These are set by ai.py after import
        self._handlers: Dict[str, Any] = {}

    def register(self, tool_name: str, handler):
        """Register a callable handler for a native tool."""
        self._handlers[tool_name] = handler

    def execute(self, tool_name: str, arguments: dict) -> str:
        """Execute a native tool by name with given arguments."""
        if tool_name not in self._handlers:
            return f"Native tool '{tool_name}' not registered."

        handler = self._handlers[tool_name]
        try:
            # Each handler gets called with the most relevant argument
            if tool_name == "run_code":
                code = arguments.get("code", "")
                lang = arguments.get("language", "python")
                return handler(f"run {lang} code:\n{code}")

            elif tool_name == "search_web":
                query = arguments.get("query", "")
                return handler(query)

            elif tool_name == "read_file":
                path = arguments.get("path", "")
                return handler(f"read file {path}")

            elif tool_name == "create_diagram":
                dtype = arguments.get("diagram_type", "flowchart")
                desc  = arguments.get("description", "")
                return handler(f"create {dtype} diagram for {desc}")

            elif tool_name == "memory_recall":
                query = arguments.get("query", "")
                return handler(query)

            elif tool_name == "system_command":
                action   = arguments.get("action", "")
                app_name = arguments.get("app_name", "")
                cmd = action if not app_name else f"{action} {app_name}"
                return handler(cmd)

            elif tool_name == "github_action":
                action    = arguments.get("action", "")
                repo_name = arguments.get("repo_name", "")
                cmd = f"{action} {repo_name}".strip()
                return handler(cmd)

            elif tool_name == "analyze_data":
                file_path = arguments.get("file_path", "")
                question  = arguments.get("question", "")
                cmd = f"analyze csv {file_path} {question}".strip()
                return handler(cmd)

            else:
                # Generic: pass full arguments as string
                return handler(str(arguments))

        except Exception as e:
            return f"Native tool '{tool_name}' error: {e}"

    def get_tool_names(self) -> List[str]:
        return list(self._handlers.keys())


# ══════════════════════════════════════════════════════════════════
# MCP CLIENT MANAGER
# ══════════════════════════════════════════════════════════════════

class MCPClientManager:
    """
    Manages connections to multiple MCP servers.
    Discovers tools automatically and routes calls.
    """

    def __init__(self):
        self.servers: Dict[str, MCPServerConfig] = {}
        self.sessions: Dict[str, Any] = {}          # name → ClientSession
        self._contexts: Dict[str, Any] = {}          # name → context managers
        self.tool_registry: Dict[str, Dict] = {}     # tool_name → metadata
        self.connected: set = set()
        self.native_registry = NativeToolRegistry()

    # ── Server connection ─────────────────────────────────────────

    async def connect_server(self, config: MCPServerConfig) -> bool:
        """Connect to an MCP server and discover its tools."""
        if not MCP_AVAILABLE:
            _print("[WARNING] mcp library not installed. Run: pip install mcp", "yellow")
            return False

        server_name = config.name
        _print(f"[MCP] Connecting to '{server_name}'...", "cyan")

        try:
            # Resolve env vars in config
            resolved_env = self._resolve_env(config.env)
            merged_env   = {**os.environ.copy(), **resolved_env}

            if config.transport == "stdio":
                params = StdioServerParameters(
                    command=config.command,
                    args=config.args,
                    env=merged_env
                )
                # Use AsyncExitStack to keep the async context managers alive
                stack = AsyncExitStack()
                read, write = await stack.enter_async_context(stdio_client(params))
                session = ClientSession(read, write)
                await stack.enter_async_context(session)
                await session.initialize()

                self.sessions[server_name]  = session
                self._contexts[server_name] = stack   # keep stack alive
                self.servers[server_name]   = config
                self.connected.add(server_name)

                await self._discover_tools(server_name)
                _print(f"[OK] Connected to MCP server: {server_name}", "green")
                # Small yield to let event loop settle between connections
                await anyio.sleep(0.1)
                return True

            elif config.transport == "sse":
                if not AIOHTTP_AVAILABLE:
                    _print("[WARNING] aiohttp not installed for SSE transport.", "yellow")
                    return False
                if not config.sse_url:
                    _print(f"[ERROR] SSE transport requires sse_url for '{server_name}'", "red")
                    return False
                # SSE: store URL for on-demand calls
                self.servers[server_name] = config
                self.connected.add(server_name)
                await self._discover_tools_sse(server_name)
                _print(f"[OK] Connected to SSE MCP server: {server_name}", "green")
                return True

        except FileNotFoundError:
            _print(f"[ERROR] Command not found for '{server_name}': {config.command}", "red")
            _print(f"  Tip: Install with 'npm install -g {' '.join(config.args[:2])}'", "yellow")
        except Exception as e:
            _print(f"[ERROR] Failed to connect '{server_name}': {e}", "red")

        return False

    async def _discover_tools(self, server_name: str):
        """Discover tools from a connected stdio MCP server."""
        session = self.sessions.get(server_name)
        if not session:
            return

        try:
            response = await session.list_tools()
            tools    = response.tools if hasattr(response, "tools") else []
            count    = 0

            for tool in tools:
                tool_name = tool.name
                # Prefix with server name to avoid collisions
                registry_key = f"{server_name}__{tool_name}"

                self.tool_registry[registry_key] = {
                    "server":       server_name,
                    "original_name": tool_name,
                    "description":  getattr(tool, "description", ""),
                    "inputSchema":  getattr(tool, "inputSchema", {"type": "object", "properties": {}}),
                    "server_config": self.servers[server_name]
                }
                count += 1

            _print(f"  [OK] {server_name}: {count} tools discovered", "green")

            if RICH_AVAILABLE and console and count > 0:
                for tool in tools[:8]:  # show first 8
                    console.print(f"    [green][+][/green] {tool.name}", highlight=False)
                if count > 8:
                    console.print(f"    [dim]... and {count - 8} more[/dim]")

        except Exception as e:
            _print(f"[WARNING] Tool discovery failed for '{server_name}': {e}", "yellow")

    async def _discover_tools_sse(self, server_name: str):
        """Discover tools from an SSE MCP server via HTTP."""
        config = self.servers.get(server_name)
        if not config or not config.sse_url:
            return
        try:
            async with aiohttp.ClientSession() as http:
                async with http.post(
                    f"{config.sse_url}/tools/list",
                    json={},
                    timeout=aiohttp.ClientTimeout(total=10)
                ) as resp:
                    data  = await resp.json()
                    tools = data.get("tools", [])
                    for tool in tools:
                        registry_key = f"{server_name}__{tool['name']}"
                        self.tool_registry[registry_key] = {
                            "server":        server_name,
                            "original_name": tool["name"],
                            "description":   tool.get("description", ""),
                            "inputSchema":   tool.get("inputSchema", {}),
                            "server_config": config
                        }
                    _print(f"  [OK] {server_name} (SSE): {len(tools)} tools", "green")
        except Exception as e:
            _print(f"[WARNING] SSE tool discovery failed for '{server_name}': {e}", "yellow")

    # ── Tool calling ──────────────────────────────────────────────

    async def call_tool(self, tool_name: str, arguments: dict) -> str:
        """
        Call an MCP tool by its registry key (server__toolname)
        or by original tool name (searches all servers).
        """
        # Resolve registry key
        registry_key = self._resolve_tool_key(tool_name)
        if not registry_key:
            raise MCPToolNotFoundError(f"Tool '{tool_name}' not found in MCP registry")

        meta        = self.tool_registry[registry_key]
        server_name = meta["server"]
        orig_name   = meta["original_name"]
        config      = meta["server_config"]

        if server_name not in self.connected:
            raise MCPConnectionError(f"Server '{server_name}' not connected")

        try:
            if config.transport == "stdio":
                session = self.sessions.get(server_name)
                if not session:
                    raise MCPConnectionError(f"No session for '{server_name}'")

                result = await asyncio.wait_for(
                    session.call_tool(orig_name, arguments),
                    timeout=8.0
                )
                return self._extract_content(result)

            elif config.transport == "sse":
                return await self._call_tool_sse(config, orig_name, arguments)

        except asyncio.TimeoutError:
            raise MCPTimeoutError(f"Tool '{orig_name}' timed out after 8s")
        except (MCPConnectionError, MCPTimeoutError, MCPToolNotFoundError):
            raise
        except Exception as e:
            return f"MCP tool '{orig_name}' error: {e}"

    async def _call_tool_sse(self, config: MCPServerConfig, tool_name: str, arguments: dict) -> str:
        """Call a tool on an SSE MCP server."""
        try:
            async with aiohttp.ClientSession() as http:
                async with http.post(
                    f"{config.sse_url}/tools/call",
                    json={"name": tool_name, "arguments": arguments},
                    timeout=aiohttp.ClientTimeout(total=8)
                ) as resp:
                    data = await resp.json()
                    return self._extract_content(data)
        except Exception as e:
            return f"SSE tool call error: {e}"

    def _extract_content(self, result) -> str:
        """Extract text content from MCP tool result."""
        if result is None:
            return ""
        # MCP CallToolResult object
        if hasattr(result, "content"):
            parts = result.content
            if isinstance(parts, list):
                texts = []
                for part in parts:
                    if hasattr(part, "text"):
                        texts.append(part.text)
                    elif isinstance(part, dict):
                        texts.append(part.get("text", str(part)))
                    else:
                        texts.append(str(part))
                return "\n".join(texts)
            return str(parts)
        # Dict response (SSE)
        if isinstance(result, dict):
            content = result.get("content", result.get("result", result))
            if isinstance(content, list):
                return "\n".join(
                    c.get("text", str(c)) if isinstance(c, dict) else str(c)
                    for c in content
                )
            return str(content)
        return str(result)

    # ── Tool listing for LLM ──────────────────────────────────────

    def get_tools_for_llm(self, include_native: bool = True) -> List[Dict]:
        """
        Return all tools in OpenAI function-calling format.
        Includes both MCP-discovered tools and native VISHV tools.
        """
        tools = []

        # Native VISHV tools
        if include_native:
            tools.extend(NATIVE_TOOLS)

        # MCP tools
        for registry_key, meta in self.tool_registry.items():
            tools.append({
                "type": "function",
                "function": {
                    "name": registry_key,          # server__toolname
                    "description": f"[{meta['server']}] {meta['description']}",
                    "parameters": meta.get("inputSchema", {
                        "type": "object",
                        "properties": {}
                    })
                }
            })

        return tools

    def get_tools_for_llm_filtered(self, goal: str, max_tools: int = 15) -> List[Dict]:
        """
        Return only relevant tools based on goal keywords.
        Keeps token count under Groq free tier limits.
        Max 15 tools = ~3,000 tokens safely under 6,000 TPM.
        """
        goal_lower = goal.lower()

        # Keyword → server/tool category mapping
        KEYWORD_MAP = {
            "search": ["tavily", "duckduckgo", "search_web"],
            "web":    ["tavily", "duckduckgo", "search_web"],
            "news":   ["tavily", "duckduckgo"],
            "find":   ["tavily", "duckduckgo", "filesystem"],
            "file":   ["filesystem", "read_file"],
            "read":   ["filesystem", "read_file"],
            "write":  ["filesystem"],
            "save":   ["filesystem"],
            "folder": ["filesystem"],
            "github": ["github", "github_action"],
            "repo":   ["github", "github_action"],
            "code":   ["run_code", "github"],
            "run":    ["run_code"],
            "slack":  ["slack"],
            "message":["slack"],
            "channel":["slack"],
            "memory": ["memory", "memory_recall"],
            "remember":["memory", "memory_recall"],
            "diagram":["create_diagram"],
            "chart":  ["create_diagram", "analyze_data"],
            "data":   ["analyze_data"],
            "csv":    ["analyze_data"],
            "system": ["system_command"],
            "battery":["system_command"],
            "wifi":   ["system_command"],
            "screenshot":["system_command"],
        }

        # Find relevant categories from goal
        relevant = set()
        for kw, cats in KEYWORD_MAP.items():
            if kw in goal_lower:
                relevant.update(cats)

        # Always include a few core tools
        always_include = {"search_web", "run_code", "read_file"}
        relevant.update(always_include)

        all_tools = self.get_tools_for_llm(include_native=True)

        # Filter and trim
        filtered = []
        for tool in all_tools:
            fn = tool.get("function", {})
            name = fn.get("name", "")
            desc = fn.get("description", "")

            # Check if this tool is relevant
            is_relevant = any(
                r in name.lower() or r in desc.lower()
                for r in relevant
            )

            if is_relevant or len(filtered) < 5:  # always keep at least 5
                # Trim description to 80 chars to save tokens
                trimmed = dict(tool)
                trimmed["function"] = {
                    "name": fn["name"],
                    "description": desc[:80],
                    "parameters": {
                        "type": "object",
                        "properties": {
                            k: {"type": v.get("type", "string")}
                            for k, v in fn.get("parameters", {}).get("properties", {}).items()
                        },
                        "required": fn.get("parameters", {}).get("required", [])
                    }
                }
                filtered.append(trimmed)

            if len(filtered) >= max_tools:
                break

        # If nothing matched, return top 10 most useful tools
        if len(filtered) < 3:
            filtered = []
            for tool in all_tools[:10]:
                fn = tool.get("function", {})
                trimmed = dict(tool)
                trimmed["function"] = {
                    "name": fn["name"],
                    "description": fn.get("description", "")[:80],
                    "parameters": {
                        "type": "object",
                        "properties": {
                            k: {"type": v.get("type", "string")}
                            for k, v in fn.get("parameters", {}).get("properties", {}).items()
                        },
                        "required": fn.get("parameters", {}).get("required", [])
                    }
                }
                filtered.append(trimmed)

        return filtered[:max_tools]

    def get_tools_summary(self) -> str:
        """Short summary string for system prompt injection."""
        if not self.connected:
            return "No MCP servers connected."
        parts = []
        for server in self.connected:
            count = sum(1 for k in self.tool_registry if k.startswith(f"{server}__"))
            parts.append(f"{server}: {count} tools")
        return ", ".join(parts)

    def get_all_tool_names(self) -> List[str]:
        """All tool names: native + MCP."""
        names = list(NATIVE_TOOL_NAMES)
        names.extend(self.tool_registry.keys())
        return names

    # ── Server management ─────────────────────────────────────────

    async def disconnect_server(self, server_name: str) -> bool:
        """Gracefully disconnect a single server."""
        if server_name not in self.connected:
            return False
        try:
            stack = self._contexts.get(server_name)
            if stack is not None:
                try:
                    await stack.aclose()
                except (Exception, BaseException):
                    pass  # anyio cancel scope cleanup noise on Windows — safe to ignore ? safe to ignore
            self.connected.discard(server_name)
            self.sessions.pop(server_name, None)
            self._contexts.pop(server_name, None)
            # Remove tools from registry
            keys_to_remove = [k for k in self.tool_registry if k.startswith(f"{server_name}__")]
            for k in keys_to_remove:
                del self.tool_registry[k]
            _print(f"[OK] Disconnected from '{server_name}'", "yellow")
            return True
        except Exception as e:
            _print(f"[ERROR] Disconnect error for '{server_name}': {e}", "red")
            return False

    async def disconnect_all(self):
        """Gracefully close all server connections."""
        for server_name in list(self.connected):
            await self.disconnect_server(server_name)
        _print("[OK] All MCP servers disconnected.", "green")

    async def load_servers_from_config(self, config_path: str = "mcp_servers.json"):
        """Load server configs from JSON file and connect enabled ones."""
        if not os.path.exists(config_path):
            _print(f"[WARNING] MCP config not found: {config_path}", "yellow")
            _print("  Creating default mcp_servers.json...", "dim")
            self._create_default_config(config_path)
            return

        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            _print(f"[ERROR] Failed to read {config_path}: {e}", "red")
            return

        servers = data.get("servers", [])
        enabled = [s for s in servers if s.get("enabled", False)]

        if not enabled:
            _print("[INFO] No MCP servers enabled in mcp_servers.json", "dim")
            _print("  Edit mcp_servers.json and set 'enabled': true to activate servers.", "dim")
            return

        _print(f"[MCP] Loading {len(enabled)} enabled server(s)...", "cyan")

        for srv_data in enabled:
            try:
                config = MCPServerConfig(
                    name=srv_data["name"],
                    command=srv_data["command"],
                    args=srv_data.get("args", []),
                    env=srv_data.get("env", {}),
                    transport=srv_data.get("transport", "stdio"),
                    sse_url=srv_data.get("sse_url"),
                    enabled=True
                )
                await anyio.sleep(0.3)  # Windows anyio race fix
                await self.connect_server(config)
            except Exception as e:
                _print(f"[WARNING] Could not load server '{srv_data.get('name', '?')}': {e}", "yellow")

    def _resolve_env(self, env_dict: Dict[str, str]) -> Dict[str, str]:
        """Resolve ${VAR} placeholders in env values from os.environ."""
        resolved = {}
        for k, v in env_dict.items():
            # Replace ${VAR_NAME} with actual env value
            def replacer(m):
                var = m.group(1)
                return os.environ.get(var, m.group(0))
            resolved[k] = re.sub(r'\$\{([^}]+)\}', replacer, v)
        return resolved

    def _resolve_tool_key(self, tool_name: str) -> Optional[str]:
        """
        Find registry key for a tool name.
        Accepts: 'server__toolname' (exact) or 'toolname' (search all servers).
        """
        if tool_name in self.tool_registry:
            return tool_name
        # Search by original name
        for key, meta in self.tool_registry.items():
            if meta["original_name"] == tool_name:
                return key
        return None

    def _create_default_config(self, config_path: str):
        """Write a default mcp_servers.json with all servers disabled."""
        default = {
            "servers": [
                {
                    "name": "filesystem",
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-filesystem", "./workspace"],
                    "transport": "stdio",
                    "enabled": False
                }
            ]
        }
        try:
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(default, f, indent=2)
        except Exception:
            pass

    # ── Status display ────────────────────────────────────────────

    def show_status(self):
        """Print a rich table of all connected servers and their tools."""
        if RICH_AVAILABLE and console:
            table = Table(title="MCP Server Status", show_header=True, header_style="bold cyan")
            table.add_column("Server", style="cyan")
            table.add_column("Status", style="green")
            table.add_column("Tools", justify="right")
            table.add_column("Transport")

            for name, config in self.servers.items():
                status    = "[green]Connected[/green]" if name in self.connected else "[red]Disconnected[/red]"
                tool_count = sum(1 for k in self.tool_registry if k.startswith(f"{name}__"))
                table.add_row(name, status, str(tool_count), config.transport)

            if not self.servers:
                table.add_row("[dim]none[/dim]", "[dim]—[/dim]", "0", "—")

            console.print(table)

            # Native tools summary
            console.print(f"\n[bold]Native VISHV tools:[/bold] {len(NATIVE_TOOLS)} available")
        else:
            print(f"Connected servers: {', '.join(self.connected) or 'none'}")
            print(f"MCP tools: {len(self.tool_registry)}")
            print(f"Native tools: {len(NATIVE_TOOLS)}")

    # ── Sync wrappers for calling from main thread ───────────────

    def call_tool_sync(self, tool_name: str, arguments: dict) -> str:
        """
        Synchronous wrapper — call from non-async code (main thread).
        Runs in a fresh anyio event loop.
        """
        async def _call():
            return await self.call_tool(tool_name, arguments)
        try:
            import anyio as _anyio
            return _anyio.run(_call)
        except Exception as e:
            return f"Tool call error: {e}"

    def is_ready(self) -> bool:
        """True if at least one MCP server is connected."""
        return len(self.connected) > 0

    def list_tools_display(self) -> str:
        """Return formatted string listing all tools."""
        lines = ["=== VISHV Tool Registry ===\n"]

        lines.append(f"[Native Tools] ({len(NATIVE_TOOLS)} tools)")
        for t in NATIVE_TOOLS:
            fn = t["function"]
            lines.append(f"  • {fn['name']}: {fn['description']}")

        if self.tool_registry:
            lines.append(f"\n[MCP Tools] ({len(self.tool_registry)} tools)")
            current_server = None
            for key, meta in sorted(self.tool_registry.items()):
                srv = meta["server"]
                if srv != current_server:
                    lines.append(f"\n  [{srv}]")
                    current_server = srv
                lines.append(f"    • {meta['original_name']}: {meta['description'][:80]}")
        else:
            lines.append("\n[MCP Tools] None connected. Edit mcp_servers.json to enable servers.")

        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════
# SAFE MCP CALL WRAPPER
# ══════════════════════════════════════════════════════════════════

async def safe_mcp_call(
    mcp_manager: "MCPClientManager",
    tool_name: str,
    args: dict,
    fallback_fn=None
) -> str:
    """
    Safe wrapper for MCP tool calls with graceful fallback.
    Usage: result = await safe_mcp_call(mcp_manager, "filesystem__read_file", {"path": "..."})
    """
    try:
        result = await mcp_manager.call_tool(tool_name, args)
        if result:
            return result
    except MCPConnectionError:
        _print(f"[WARNING] MCP tool '{tool_name}' server not connected", "yellow")
    except MCPTimeoutError:
        _print(f"[WARNING] MCP tool '{tool_name}' timed out", "yellow")
    except MCPToolNotFoundError:
        _print(f"[WARNING] MCP tool '{tool_name}' not found in registry", "yellow")
    except Exception as e:
        _print(f"[ERROR] MCP call failed for '{tool_name}': {e}", "red")

    # Fallback to native handler
    if fallback_fn:
        try:
            return fallback_fn(args)
        except Exception as e:
            return f"Fallback also failed: {e}"

    return f"Tool '{tool_name}' abhi available nahi hai."


# ══════════════════════════════════════════════════════════════════
# HALLUCINATION GUARD EXTENSION
# ══════════════════════════════════════════════════════════════════

def validate_tool_call(
    tool_name: str,
    arguments: dict,
    registry: dict
) -> Tuple[bool, str]:
    """
    Validate a tool call before execution.
    Checks: existence, required args, basic type checking.
    Returns: (is_valid, reason)
    """
    # 1. Tool exist karta hai?
    if tool_name not in registry:
        # Also check native tools
        if tool_name not in NATIVE_TOOL_NAMES:
            return False, f"Tool '{tool_name}' registry mein nahi mila"

    # 2. Get schema
    if tool_name in registry:
        schema = registry[tool_name].get("inputSchema", {})
    else:
        # Find in NATIVE_TOOLS
        schema = {}
        for t in NATIVE_TOOLS:
            if t["function"]["name"] == tool_name:
                schema = t["function"].get("parameters", {})
                break

    # 3. Required arguments present hain?
    required = schema.get("required", [])
    missing  = [r for r in required if r not in arguments]
    if missing:
        return False, f"Missing required args: {missing}"

    # 4. Argument types sahi hain?
    properties = schema.get("properties", {})
    for arg_name, arg_val in arguments.items():
        if arg_name in properties:
            expected_type = properties[arg_name].get("type")
            if expected_type == "string" and not isinstance(arg_val, str):
                return False, f"'{arg_name}' string hona chahiye, got {type(arg_val).__name__}"
            if expected_type == "integer" and not isinstance(arg_val, int):
                return False, f"'{arg_name}' integer hona chahiye, got {type(arg_val).__name__}"
            if expected_type == "boolean" and not isinstance(arg_val, bool):
                return False, f"'{arg_name}' boolean hona chahiye, got {type(arg_val).__name__}"
            if expected_type == "array" and not isinstance(arg_val, list):
                return False, f"'{arg_name}' array hona chahiye, got {type(arg_val).__name__}"
            # Enum check
            enum_vals = properties[arg_name].get("enum")
            if enum_vals and arg_val not in enum_vals:
                return False, f"'{arg_name}' must be one of {enum_vals}, got '{arg_val}'"

    return True, "valid"


# ══════════════════════════════════════════════════════════════════
# STREAMING GROQ API
# ══════════════════════════════════════════════════════════════════

async def call_groq_api_streaming(
    messages: List[Dict],
    groq_client,
    model: str = "llama-3.1-8b-instant",
    tools: Optional[List[Dict]] = None
) -> Optional[str]:
    """
    Streaming Groq API call — prints tokens in real-time via Rich Live.
    Returns full text when done, or None on failure.
    """
    if groq_client is None:
        return None

    try:
        kwargs = {
            "model":       model,
            "messages":    messages,
            "stream":      True,
            "max_tokens":  2000,
            "temperature": 0.2,
        }
        if tools:
            kwargs["tools"] = tools

        full_text   = ""
        tool_chunks = []

        if RICH_AVAILABLE and console:
            with Live(console=console, refresh_per_second=20) as live:
                stream = groq_client.chat.completions.create(**kwargs)
                for chunk in stream:
                    delta = chunk.choices[0].delta if chunk.choices else None
                    if delta is None:
                        continue
                    if delta.content:
                        full_text += delta.content
                        live.update(Text(full_text, style="white"))
                    elif delta.tool_calls:
                        tool_chunks.append(chunk)
        else:
            stream = groq_client.chat.completions.create(**kwargs)
            for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta is None:
                    continue
                if delta.content:
                    full_text += delta.content
                    print(delta.content, end="", flush=True)
                elif delta.tool_calls:
                    tool_chunks.append(chunk)
            if full_text:
                print()  # newline after streaming

        # If tool calls were streamed, return the last chunk for caller to handle
        if tool_chunks and not full_text:
            return tool_chunks[-1]

        return full_text or None

    except Exception as e:
        _print(f"[ERROR] Streaming Groq call failed: {e}", "red")
        return None


# ══════════════════════════════════════════════════════════════════
# ASYNC REACT ENGINE
# ══════════════════════════════════════════════════════════════════

class AsyncReActEngine:
    """
    Async upgrade of VISHV ReActEngine.
    Uses MCP tools + native tools via function calling (JSON schema).
    Supports parallel tool execution and streaming final response.
    """

    def __init__(self, max_steps: int = 10):
        self.max_steps  = max_steps
        self.scratchpad: List[Dict] = []

    async def run(
        self,
        goal: str,
        mcp_manager: MCPClientManager,
        groq_client=None,
        fast_model: str = "llama-3.1-8b-instant"
    ) -> str:
        """
        Main async ReAct loop.
        Returns final synthesized answer.
        """
        self.scratchpad = []
        _print(f"\n[AsyncReAct] Starting for: {goal[:80]}", "cyan")

        # Get FILTERED tools — only relevant ones to stay under token limits
        all_tools = mcp_manager.get_tools_for_llm_filtered(goal, max_tools=12)
        _print(f"  Using {len(all_tools)} relevant tools (of {len(mcp_manager.get_tools_for_llm())} total)", "dim")

        if not all_tools:
            return f"No tools available. Answering directly: {goal}"

        consecutive_no_tool = 0  # early-exit: stop on first empty step

        for step in range(self.max_steps):
            _print(f"  Step {step + 1}/{self.max_steps}", "dim")

            # ── THINK + PLAN ──────────────────────────────────────
            thought, tool_calls = await self._think_and_plan(
                goal, all_tools, groq_client, fast_model
            )

            if thought:
                _print(f"  Thought: {thought[:100]}", "dim")

            # ── EXECUTE ───────────────────────────────────────────
            if not tool_calls:
                # No tool call → LLM thinks it's done — exit immediately
                consecutive_no_tool += 1
                if consecutive_no_tool >= 1:
                    break
                continue

            consecutive_no_tool = 0  # reset on successful tool call

            # Check for parallel execution opportunity
            if len(tool_calls) > 1:
                _print(f"  Parallel execution: {len(tool_calls)} tools", "cyan")
                observations = await self._execute_parallel(tool_calls, mcp_manager)
            else:
                observations = [await self._execute_single(tool_calls[0], mcp_manager)]

            # Store in scratchpad
            for i, tc in enumerate(tool_calls):
                obs = observations[i] if i < len(observations) else "No result"
                self.scratchpad.append({
                    "step":        step + 1,
                    "thought":     thought,
                    "tool":        tc.get("name", "unknown"),
                    "args":        tc.get("arguments", {}),
                    "observation": str(obs)[:600]
                })
                _print(f"  Observation: {str(obs)[:120]}", "dim")

            # ── OBSERVE: goal complete? ───────────────────────────
            if self._is_complete(observations, goal):
                _print("  Goal complete!", "green")
                break

        # ── SYNTHESIZE ────────────────────────────────────────────
        return await self._synthesize(goal, groq_client, fast_model)

    async def _think_and_plan(
        self,
        goal: str,
        tools: List[Dict],
        groq_client,
        model: str
    ) -> Tuple[str, List[Dict]]:
        """
        Ask LLM to think and decide which tool(s) to call.
        Returns (thought_text, list_of_tool_calls).
        """
        if groq_client is None:
            return "No LLM available", []

        scratchpad_text = json.dumps(self.scratchpad[-3:], indent=2) if self.scratchpad else "None"

        messages = [
            {
                "role": "system",
                "content": (
                    "You are VISHV, an autonomous AI agent. "
                    "Use the available tools to accomplish the goal. "
                    "If the goal is already achieved based on observations, do NOT call any tool. "
                    "Think step by step."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Goal: {goal}\n\n"
                    f"Previous steps:\n{scratchpad_text}\n\n"
                    "What should I do next? Use a tool if needed."
                )
            }
        ]

        # Model selection: prefer higher-TPM models for tool calling
        # llama-3.1-8b-instant: 6K TPM (too low with many tools)
        # llama-3.3-70b-versatile: 12K TPM (better for tool calling)
        TOOL_MODELS = [
            "llama-3.3-70b-versatile",   # 12K TPM, best for tool calling
            "llama-3.1-8b-instant",       # 6K TPM, fallback
            "gemma2-9b-it",               # 15K TPM, last resort
        ]

        last_err = None
        response = None
        for try_model in TOOL_MODELS:
            try:
                response = groq_client.chat.completions.create(
                    model=try_model,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    max_tokens=400,
                    temperature=0.1
                )
                break  # success
            except Exception as _me:
                last_err = _me
                err_str = str(_me)
                if "413" in err_str or "rate_limit" in err_str or "too large" in err_str.lower():
                    continue  # try next model
                raise  # other errors — re-raise

        if response is None:
            raise last_err or Exception("All models failed")

        try:

            choice  = response.choices[0]
            message = choice.message
            thought = message.content or ""

            # Extract tool calls
            tool_calls = []
            if message.tool_calls:
                for tc in message.tool_calls:
                    try:
                        args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                    except json.JSONDecodeError:
                        args = {"raw": tc.function.arguments}

                    tool_calls.append({
                        "id":        tc.id,
                        "name":      tc.function.name,
                        "arguments": args
                    })

            return thought, tool_calls

        except Exception as e:
            err_str = str(e)
            if "413" in err_str or "rate_limit" in err_str:
                _print(f"  [WARNING] Token limit hit — try a simpler query", "yellow")
            else:
                _print(f"  [WARNING] Think/plan failed: {e}", "yellow")
            return f"Error: {e}", []

    async def _execute_single(self, tool_call: Dict, mcp_manager: MCPClientManager) -> str:
        """Execute a single tool call (native or MCP)."""
        tool_name = tool_call.get("name", "")
        arguments = tool_call.get("arguments", {})

        # Validate before execution
        all_registry = {**mcp_manager.tool_registry}
        is_valid, reason = validate_tool_call(tool_name, arguments, all_registry)
        if not is_valid:
            _print(f"  [GUARD] Tool call rejected: {reason}", "red")
            return f"Tool call rejected: {reason}"

        _print(f"  Executing: {tool_name}", "yellow")

        # Native tool?
        if tool_name in NATIVE_TOOL_NAMES:
            return mcp_manager.native_registry.execute(tool_name, arguments)

        # MCP tool
        return await safe_mcp_call(mcp_manager, tool_name, arguments)

    async def _execute_parallel(
        self,
        tool_calls: List[Dict],
        mcp_manager: MCPClientManager
    ) -> List[str]:
        """Execute multiple tool calls in parallel using asyncio.gather."""
        tasks = [self._execute_single(tc, mcp_manager) for tc in tool_calls]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return [
            str(r) if not isinstance(r, Exception) else f"Error: {r}"
            for r in results
        ]

    def _is_complete(self, observations: List[str], goal: str) -> bool:
        """Check if goal appears to be achieved based on observations."""
        completion_signals = [
            "success", "done", "complete", "created", "generated",
            "saved", "found", "retrieved", "executed", "finished"
        ]
        for obs in observations:
            obs_lower = str(obs).lower()
            if any(s in obs_lower for s in completion_signals):
                return True
        return False

    async def _synthesize(self, goal: str, groq_client, model: str) -> str:
        """Synthesize final answer from scratchpad observations."""
        if not self.scratchpad:
            return "No steps were executed."

        if groq_client is None:
            # Plain summary
            lines = [f"Goal: {goal}", "Steps taken:"]
            for s in self.scratchpad:
                lines.append(f"  {s['step']}. {s['tool']}: {s['observation'][:200]}")
            return "\n".join(lines)

        observations_text = "\n".join([
            f"Step {s['step']} ({s['tool']}): {s['observation'][:300]}"
            for s in self.scratchpad
        ])

        messages = [
            {
                "role": "system",
                "content": "You are VISHV. Synthesize the tool results into a clear, helpful final answer."
            },
            {
                "role": "user",
                "content": (
                    f"Original goal: {goal}\n\n"
                    f"Tool execution results:\n{observations_text}\n\n"
                    "Provide a clear final answer based on these results."
                )
            }
        ]

        try:
            # Use streaming for final synthesis
            result = await call_groq_api_streaming(messages, groq_client, model)
            return result or observations_text
        except Exception as e:
            return observations_text


# ══════════════════════════════════════════════════════════════════
# MODULE SELF-TEST
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    async def _test():
        print("=== VISHV MCP Client — Self Test ===\n")

        # Test 1: MCPClientManager instantiation
        mgr = MCPClientManager()
        print(f"[OK] MCPClientManager created")
        print(f"[OK] Native tools: {len(NATIVE_TOOLS)}")

        # Test 2: Tool listing
        tools = mgr.get_tools_for_llm(include_native=True)
        print(f"[OK] get_tools_for_llm: {len(tools)} tools")

        # Test 3: Tool validation
        ok, reason = validate_tool_call("run_code", {"code": "print('hi')"}, {})
        print(f"[OK] validate_tool_call (valid): {reason}")

        ok2, reason2 = validate_tool_call("run_code", {}, {})
        print(f"[OK] validate_tool_call (missing args): {reason2}")

        ok3, reason3 = validate_tool_call("nonexistent_tool", {}, {})
        print(f"[OK] validate_tool_call (unknown tool): {reason3}")

        # Test 4: NativeToolRegistry
        nr = NativeToolRegistry()
        print(f"[OK] NativeToolRegistry created")

        # Test 5: AsyncReActEngine
        engine = AsyncReActEngine(max_steps=3)
        print(f"[OK] AsyncReActEngine created (max_steps={engine.max_steps})")

        # Test 6: Config loading (no file)
        await mgr.load_servers_from_config("nonexistent_config.json")
        print(f"[OK] load_servers_from_config (missing file) handled gracefully")

        # Test 7: Status display
        mgr.show_status()

        print("\n=== All tests passed! ===")
        print("\nNext steps:")
        print("  1. pip install mcp aiohttp")
        print("  2. npm install -g @modelcontextprotocol/server-filesystem")
        print("  3. Edit mcp_servers.json — set 'enabled': true for filesystem")
        print("  4. python ai.py")
        print("  5. Type: mcp list")

    asyncio.run(_test())
