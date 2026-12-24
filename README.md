# VISHV AI Agent (2026)

Autonomous multi-agent AI system with Deep Research (Exa AI, Tavily, DuckDuckGo + local ChromaDB RAG), MCP tool integration, FastAPI SSE server, persistent memory, and Rich TUI metrics dashboard.

## Project Structure

- `ai.py` — Main interactive CLI agent (ReAct loop, routing, vision, diagrams, system control)
- `vishv_api.py` — Security-hardened FastAPI server (API-key auth, rate limiting, CORS, SSE streaming)
- `research_agent.py` — Deep Research Engine v6 (Exa AI + Tavily + DuckDuckGo + ChromaDB + SentenceTransformers)
- `advanced_ai_agent.py` — DeepSeek-centric coding agent with smart routing & verification
- `mcp_client.py` — Model Context Protocol (MCP) client manager & async ReAct engine
- `tool_agent.py` / `tools_schema.py` / `tools_executor.py` — Structured tool-calling loop with RestrictedPython sandbox
- `vishv_memory.py` — Cross-session persistent memory (SQLite + optional ChromaDB)
- `vishv_metrics.py` — Token/cost/tool-call tracking (SQLite)
- `dashboard.py` — Live Rich TUI metrics dashboard

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt -r requirements_mcp.txt -r requirements_security.txt
   ```
2. Create a local `.env` file with your provider API keys and `VISHV_API_KEY`.

## Usage

- **Interactive CLI Agent:**
  ```bash
  python ai.py
  ```
- **FastAPI Server (localhost port 8000):**
  ```bash
  uvicorn vishv_api:app --reload --host 127.0.0.1 --port 8000
  ```
  - Health check (public): `GET http://127.0.0.1:8000/health`
  - Protected endpoints require the `X-API-Key` header matching `VISHV_API_KEY` in `.env`.
- **Live Metrics Dashboard:**
  ```bash
  python dashboard.py
  ```

## Security

Never commit `.env`, API keys, tokens, `*.db`, `*.sqlite*`, or credential files. See `.gitignore` for the full list of excluded patterns.
