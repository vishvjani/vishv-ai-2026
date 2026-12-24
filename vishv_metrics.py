# -*- coding: utf-8 -*-
# ╔══════════════════════════════════════════════════════════════════╗
# ║   VISHV METRICS — Token / Cost / Tool Call Tracking             ║
# ╚══════════════════════════════════════════════════════════════════╝

import sqlite3
import json
import datetime
import os
from typing import Dict, List, Optional

METRICS_DB = os.path.join(os.path.expanduser("~"), ".vishv_metrics.db")

# Cost per 1000 tokens (update as prices change)
MODEL_COSTS: Dict[str, Dict[str, float]] = {
    "gpt-4o":                    {"input": 0.005,   "output": 0.015},
    "gpt-4o-mini":               {"input": 0.00015, "output": 0.0006},
    "gpt-4-turbo":               {"input": 0.01,    "output": 0.03},
    "llama-3.3-70b-versatile":   {"input": 0.00059, "output": 0.00079},
    "llama-3.1-8b-instant":      {"input": 0.00005, "output": 0.00008},
    "deepseek-coder":            {"input": 0.0001,  "output": 0.0002},
    "deepseek-r1":               {"input": 0.0005,  "output": 0.002},
}


class VishvMetrics:
    """Tracks API calls, token usage, costs, and tool executions."""

    def __init__(self):
        self.db_path = METRICS_DB
        self._init_db()
        self._session_start = datetime.datetime.now()
        self._session_tokens: Dict[str, int] = {"input": 0, "output": 0}
        self._session_cost: float = 0.0
        self._session_calls: int = 0
        self._tool_calls_this_session: List[dict] = []

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS api_calls (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp        TEXT,
                model            TEXT,
                input_tokens     INTEGER,
                output_tokens    INTEGER,
                cost_usd         REAL,
                response_time_ms INTEGER,
                user_query       TEXT,
                success          INTEGER,
                error            TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS tool_executions (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp        TEXT,
                tool_name        TEXT,
                args_preview     TEXT,
                result_preview   TEXT,
                execution_time_ms INTEGER,
                success          INTEGER
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS quality_scores (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                query     TEXT,
                score     REAL,
                critique  TEXT
            )
        """)
        conn.commit()
        conn.close()

    # ── Cost calculation ──────────────────────────────────────────
    def _calculate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        costs = MODEL_COSTS.get(model, {"input": 0.001, "output": 0.002})
        return (input_tokens * costs["input"] + output_tokens * costs["output"]) / 1000

    # ── Logging ───────────────────────────────────────────────────
    def log_api_call(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        response_time_ms: int,
        user_query: str = "",
        success: bool = True,
        error: str = "",
    ):
        """Log every API call with automatic cost calculation."""
        cost = self._calculate_cost(model, input_tokens, output_tokens)
        self._session_tokens["input"] += input_tokens
        self._session_tokens["output"] += output_tokens
        self._session_cost += cost
        self._session_calls += 1

        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute(
            """INSERT INTO api_calls
               (timestamp, model, input_tokens, output_tokens, cost_usd,
                response_time_ms, user_query, success, error)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                datetime.datetime.now().isoformat(),
                model, input_tokens, output_tokens, cost,
                response_time_ms, user_query[:200], int(success), error,
            ),
        )
        conn.commit()
        conn.close()

    def log_tool_call(
        self,
        tool_name: str,
        args: dict,
        result: str,
        execution_time_ms: int,
        success: bool = True,
    ):
        """Log a tool execution."""
        self._tool_calls_this_session.append(
            {"tool": tool_name, "time_ms": execution_time_ms, "success": success}
        )
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute(
            """INSERT INTO tool_executions
               (timestamp, tool_name, args_preview, result_preview, execution_time_ms, success)
               VALUES (?,?,?,?,?,?)""",
            (
                datetime.datetime.now().isoformat(),
                tool_name,
                json.dumps(args)[:200],
                result[:200],
                execution_time_ms,
                int(success),
            ),
        )
        conn.commit()
        conn.close()

    # ── Stats queries ─────────────────────────────────────────────
    def get_today_stats(self) -> dict:
        today = datetime.date.today().isoformat()
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute(
            """SELECT COUNT(*), SUM(input_tokens), SUM(output_tokens),
                      SUM(cost_usd), AVG(response_time_ms)
               FROM api_calls WHERE date(timestamp)=?""",
            (today,),
        )
        row = c.fetchone()
        c.execute(
            "SELECT tool_name, COUNT(*) FROM tool_executions WHERE date(timestamp)=? GROUP BY tool_name",
            (today,),
        )
        tools = dict(c.fetchall())
        conn.close()
        return {
            "calls":           row[0] or 0,
            "input_tokens":    int(row[1] or 0),
            "output_tokens":   int(row[2] or 0),
            "total_tokens":    int((row[1] or 0) + (row[2] or 0)),
            "cost_usd":        round(row[3] or 0, 4),
            "avg_response_ms": round(row[4] or 0),
            "tool_calls":      tools,
        }

    def get_session_stats(self) -> dict:
        elapsed = (datetime.datetime.now() - self._session_start).seconds
        return {
            "session_calls":       self._session_calls,
            "session_tokens":      self._session_tokens,
            "session_cost_usd":    round(self._session_cost, 4),
            "session_duration_min": round(elapsed / 60, 1),
            "tool_calls":          self._tool_calls_this_session,
        }

    def get_all_time_stats(self) -> dict:
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute(
            "SELECT COUNT(*), SUM(cost_usd), SUM(input_tokens+output_tokens) FROM api_calls"
        )
        row = c.fetchone()
        conn.close()
        return {
            "total_calls":    row[0] or 0,
            "total_cost_usd": round(row[1] or 0, 4),
            "total_tokens":   int(row[2] or 0),
        }
