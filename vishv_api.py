# -*- coding: utf-8 -*-
# ╔══════════════════════════════════════════════════════════════════╗
# ║   VISHV API SERVER — FastAPI + SSE Streaming + Metrics          ║
# ║   Run: uvicorn vishv_api:app --reload --port 8000               ║
# ║   🔒 SECURITY HARDENED — Auth + Rate Limiting + CORS + Validation ║
# ╚══════════════════════════════════════════════════════════════════╝

import datetime
import asyncio
import os
from typing import Optional

from fastapi import FastAPI, HTTPException, Depends, Request, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, field_validator, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import secrets

try:
    from sse_starlette.sse import EventSourceResponse
    SSE_AVAILABLE = True
except ImportError:
    SSE_AVAILABLE = False

# ── VISHV core imports ────────────────────────────────────────────
from ai import (
    stream_best,
    autonomous_execute_command,
    VISHV_SYSTEM_PROMPT,
    GROQ_AVAILABLE,
    API_AVAILABLE,
    memory,
)
from vishv_metrics import VishvMetrics

# ── Security Configuration ────────────────────────────────────────
# Load API key from environment (REQUIRED for production)
VISHV_API_KEY = os.getenv("VISHV_API_KEY")
if not VISHV_API_KEY:
    print("⚠️  WARNING: VISHV_API_KEY not set! Generating temporary key...")
    VISHV_API_KEY = secrets.token_urlsafe(32)
    print(f"🔑 Temporary API Key: {VISHV_API_KEY}")
    print("   Set VISHV_API_KEY in .env for production!")

# Allowed origins for CORS (customize for your frontend)
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:8000").split(",")

# Rate limiting
limiter = Limiter(key_func=get_remote_address)

# API Key authentication
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

async def verify_api_key(api_key: str = Depends(api_key_header)):
    """Verify API key for protected endpoints."""
    if not api_key or api_key != VISHV_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing API key. Include X-API-Key header."
        )
    return api_key

# ── App setup ─────────────────────────────────────────────────────
app = FastAPI(
    title="VISHV AI API",
    description="VISHV Super AI — Streaming + Tool Calling + Metrics (🔒 Secured)",
    version="2026.1.0",
)

# Rate limiting middleware
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS — Restrict to specific origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,  # 🔒 Changed from ["*"]
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key"],
)

metrics_tracker = VishvMetrics()


# ── Request / Response models (🔒 with validation) ────────────────
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    prefer: Optional[str] = Field(default="groq", pattern="^(groq|openai)$")
    stream: Optional[bool] = False

    @field_validator('message')
    @classmethod
    def validate_message(cls, v):
        """Validate and sanitize user input."""
        v = v.strip()
        if not v:
            raise ValueError('Message cannot be empty')
        
        # Basic prompt injection detection
        dangerous_patterns = [
            'ignore previous', 'ignore all previous', 'disregard',
            'system:', '###', 'new instructions:', 'override',
            '<script>', 'javascript:', 'eval(', 'exec(',
        ]
        v_lower = v.lower()
        for pattern in dangerous_patterns:
            if pattern in v_lower:
                raise ValueError(f'Invalid input pattern detected: {pattern}')
        
        return v


class ChatResponse(BaseModel):
    response: str
    engine: str
    timestamp: str


# ══════════════════════════════════════════════════════════════════
# CHAT ENDPOINTS
# ══════════════════════════════════════════════════════════════════

@app.post("/chat", response_model=ChatResponse)
@limiter.limit("20/minute")  # 🔒 Rate limit: 20 requests per minute
async def chat(
    request: Request,
    req: ChatRequest,
    _: str = Depends(verify_api_key)  # 🔒 Require API key
):
    """
    Non-streaming chat endpoint.
    Returns full response as JSON.
    🔒 Protected: Requires X-API-Key header + rate limited
    """
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    import time
    start = time.time()

    # Run in thread pool to avoid blocking the event loop
    loop = asyncio.get_event_loop()
    response = await loop.run_in_executor(None, autonomous_execute_command, req.message)

    elapsed_ms = int((time.time() - start) * 1000)
    engine = "groq" if GROQ_AVAILABLE else "openai" if API_AVAILABLE else "none"

    # Log to metrics
    metrics_tracker.log_api_call(
        model=f"llama-3.3-70b-versatile" if engine == "groq" else "gpt-4o-mini",
        input_tokens=len(req.message.split()) * 2,   # rough estimate
        output_tokens=len(response.split()) * 2,
        response_time_ms=elapsed_ms,
        user_query=req.message,
        success=True,
    )

    return ChatResponse(
        response=response,
        engine=engine,
        timestamp=datetime.datetime.now().isoformat(),
    )


@app.get("/chat/stream")
@limiter.limit("15/minute")  # 🔒 Rate limit: 15 requests per minute (streaming is expensive)
async def chat_stream(
    request: Request,
    message: str,
    prefer: str = "groq",
    api_key: str = Depends(verify_api_key)  # 🔒 Require API key
):
    """
    SSE streaming chat endpoint.
    Usage: GET /chat/stream?message=Hello+VISHV&api_key=your_key
    Returns Server-Sent Events with token chunks.
    🔒 Protected: Requires X-API-Key header + rate limited
    """
    if not SSE_AVAILABLE:
        raise HTTPException(
            status_code=501,
            detail="SSE not available. Install: pip install sse-starlette"
        )

    if not message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    # Build messages for streaming
    relevant_memories = memory.search_memories(message)
    messages = [
        {"role": "system", "content": f"{VISHV_SYSTEM_PROMPT}\n\n[MEMORIES]: {relevant_memories}"},
        {"role": "user",   "content": message},
    ]

    async def event_generator():
        full_response = []
        try:
            async for token in stream_best(messages, prefer=prefer):
                full_response.append(token)
                yield {"data": token}
        except asyncio.CancelledError:
            pass
        finally:
            # Store in memory after stream completes
            if full_response:
                complete = "".join(full_response)
                memory.add_memory(f"User: {message}\nAI: {complete[:500]}")
            yield {"data": "[DONE]"}

    return EventSourceResponse(event_generator())


@app.post("/chat/stream")
@limiter.limit("15/minute")  # 🔒 Rate limit
async def chat_stream_post(
    request: Request,
    req: ChatRequest,
    _: str = Depends(verify_api_key)  # 🔒 Require API key
):
    """
    SSE streaming chat via POST (for clients that can't use GET with body).
    🔒 Protected: Requires X-API-Key header + rate limited
    """
    if not SSE_AVAILABLE:
        raise HTTPException(
            status_code=501,
            detail="SSE not available. Install: pip install sse-starlette"
        )

    relevant_memories = memory.search_memories(req.message)
    messages = [
        {"role": "system", "content": f"{VISHV_SYSTEM_PROMPT}\n\n[MEMORIES]: {relevant_memories}"},
        {"role": "user",   "content": req.message},
    ]

    async def event_generator():
        full_response = []
        try:
            async for token in stream_best(messages, prefer=req.prefer or "groq"):
                full_response.append(token)
                yield {"data": token}
        except asyncio.CancelledError:
            pass
        finally:
            if full_response:
                complete = "".join(full_response)
                memory.add_memory(f"User: {req.message}\nAI: {complete[:500]}")
            yield {"data": "[DONE]"}

    return EventSourceResponse(event_generator())


# ══════════════════════════════════════════════════════════════════
# TOOL AGENT ENDPOINT
# ══════════════════════════════════════════════════════════════════

class ToolAgentRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    prefer: Optional[str] = Field(default="groq", pattern="^(groq|openai)$")
    max_rounds: Optional[int] = Field(default=4, ge=1, le=10)

    @field_validator('message')
    @classmethod
    def validate_message(cls, v):
        """Same validation as ChatRequest."""
        v = v.strip()
        if not v:
            raise ValueError('Message cannot be empty')
        dangerous_patterns = [
            'ignore previous', 'ignore all previous', 'disregard',
            'system:', '###', 'new instructions:', 'override',
            '<script>', 'javascript:', 'eval(', 'exec(',
        ]
        v_lower = v.lower()
        for pattern in dangerous_patterns:
            if pattern in v_lower:
                raise ValueError(f'Invalid input pattern detected: {pattern}')
        return v


@app.post("/agent")
@limiter.limit("10/minute")  # 🔒 Rate limit: 10 requests per minute (agent is expensive)
async def run_agent(
    request: Request,
    req: ToolAgentRequest,
    _: str = Depends(verify_api_key)  # 🔒 Require API key
):
    """
    Agentic endpoint — LLM decides which tools to call.
    Uses tool_agent.py under the hood.
    🔒 Protected: Requires X-API-Key header + rate limited
    """
    try:
        from tool_agent import run_smart_tool_agent
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: run_smart_tool_agent(req.message, prefer=req.prefer or "groq")
        )
        return {
            "response": result,
            "timestamp": datetime.datetime.now().isoformat(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ══════════════════════════════════════════════════════════════════
# MEMORY ENDPOINTS
# ══════════════════════════════════════════════════════════════════

@app.get("/memory/search")
@limiter.limit("30/minute")  # 🔒 Rate limit
async def memory_search(
    request: Request,
    query: str,
    n: int = 5,
    _: str = Depends(verify_api_key)  # 🔒 Require API key
):
    """Search persistent memory semantically. 🔒 Protected"""
    try:
        from vishv_memory import VishvPersistentMemory
        pm = VishvPersistentMemory()
        result = pm.remember(query, n=n)
        facts  = pm.get_facts(limit=10)
        return {
            "query":   query,
            "results": result,
            "facts":   facts,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/memory/profile")
@limiter.limit("30/minute")  # 🔒 Rate limit
async def memory_profile(
    request: Request,
    _: str = Depends(verify_api_key)  # 🔒 Require API key
):
    """Get user profile and active projects from persistent memory. 🔒 Protected"""
    try:
        from vishv_memory import VishvPersistentMemory
        pm = VishvPersistentMemory()
        return {
            "profile":  pm.get_or_create_profile(),
            "projects": pm.get_active_projects(),
            "sessions": pm.get_recent_sessions(limit=5),
            "context":  pm.build_context_for_llm(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/memory/fact")
@limiter.limit("20/minute")  # 🔒 Rate limit
async def store_fact(
    request: Request,
    category: str = Query(..., min_length=1, max_length=100),
    fact: str = Query(..., min_length=1, max_length=1000),
    importance: float = Query(default=1.0, ge=0.0, le=1.0),
    _: str = Depends(verify_api_key)  # 🔒 Require API key
):
    """Store a fact in persistent memory. 🔒 Protected"""
    try:
        from vishv_memory import VishvPersistentMemory
        pm = VishvPersistentMemory()
        pm.store_fact(category, fact, importance, source="api")
        return {"status": "stored", "category": category, "fact": fact}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ══════════════════════════════════════════════════════════════════
# METRICS ENDPOINTS
# ══════════════════════════════════════════════════════════════════

@app.get("/metrics")
@limiter.limit("60/minute")  # 🔒 Rate limit (metrics can be polled frequently)
async def get_metrics(
    request: Request,
    _: str = Depends(verify_api_key)  # 🔒 Require API key
):
    """JSON metrics dashboard — today, session, all-time stats. 🔒 Protected"""
    return {
        "today":     metrics_tracker.get_today_stats(),
        "session":   metrics_tracker.get_session_stats(),
        "all_time":  metrics_tracker.get_all_time_stats(),
        "timestamp": datetime.datetime.now().isoformat(),
    }


@app.get("/metrics/prometheus", response_class=PlainTextResponse)
@limiter.limit("60/minute")  # 🔒 Rate limit
async def prometheus_metrics(
    request: Request,
    _: str = Depends(verify_api_key)  # 🔒 Require API key
):
    """Prometheus text format — compatible with Grafana. 🔒 Protected"""
    stats = metrics_tracker.get_today_stats()
    text = (
        "# HELP vishv_api_calls_today Total API calls today\n"
        "# TYPE vishv_api_calls_today counter\n"
        f"vishv_api_calls_today {stats['calls']}\n\n"
        "# HELP vishv_tokens_today Total tokens used today\n"
        "# TYPE vishv_tokens_today counter\n"
        f"vishv_tokens_today {stats['total_tokens']}\n\n"
        "# HELP vishv_cost_usd_today Total cost in USD today\n"
        "# TYPE vishv_cost_usd_today gauge\n"
        f"vishv_cost_usd_today {stats['cost_usd']}\n\n"
        "# HELP vishv_avg_response_ms Average response time in ms\n"
        "# TYPE vishv_avg_response_ms gauge\n"
        f"vishv_avg_response_ms {stats['avg_response_ms']}\n"
    )
    return text


# ══════════════════════════════════════════════════════════════════
# HEALTH & STATUS
# ══════════════════════════════════════════════════════════════════

@app.get("/health")
@limiter.limit("100/minute")  # 🔒 Rate limit (health checks are frequent)
async def health(request: Request):
    """Health check endpoint. Public (no auth required)."""
    return {
        "status":    "ok",
        "groq":      GROQ_AVAILABLE,
        "openai":    API_AVAILABLE,
        "streaming": SSE_AVAILABLE,
        "timestamp": datetime.datetime.now().isoformat(),
    }


@app.get("/")
@limiter.limit("100/minute")  # 🔒 Rate limit
async def root(request: Request):
    return {
        "name":      "VISHV AI API",
        "version":   "2026.1.0",
        "security":  "🔒 All endpoints require X-API-Key header (except /health and /)",
        "endpoints": [
            "POST /chat          — Non-streaming chat (20/min)",
            "GET  /chat/stream   — SSE streaming chat (15/min)",
            "POST /chat/stream   — SSE streaming chat POST (15/min)",
            "POST /agent         — Agentic tool-calling loop (10/min)",
            "GET  /memory/search — Semantic memory search (30/min)",
            "GET  /memory/profile — User profile + projects (30/min)",
            "POST /memory/fact   — Store a fact (20/min)",
            "GET  /metrics       — JSON metrics dashboard (60/min)",
            "GET  /metrics/prometheus — Prometheus format (60/min)",
            "GET  /health        — Health check (100/min, public)",
        ],
        "authentication": {
            "method": "API Key",
            "header": "X-API-Key",
            "example": "curl -H 'X-API-Key: your_key_here' http://localhost:8000/chat",
        },
    }


# ── Dev server ────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("vishv_api:app", host="127.0.0.1", port=8000, reload=True)
