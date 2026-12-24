# -*- coding: utf-8 -*-
# ╔══════════════════════════════════════════════════════════════════╗
# ║   VISHV PERSISTENT MEMORY — Cross-Session SQLite + ChromaDB     ║
# ║   Stores: profile · facts · projects · sessions · behaviors     ║
# ║   🔒 SECURITY: All SQL queries use parameterized statements      ║
# ╚══════════════════════════════════════════════════════════════════╝

import sqlite3
import json
import datetime
import os
from typing import List, Dict, Optional

try:
    import chromadb
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

MEMORY_DB_PATH = os.path.join(os.path.expanduser("~"), ".vishv_memory.db")
CHROMA_PATH    = os.path.join(os.path.expanduser("~"), ".vishv_chroma")


class VishvPersistentMemory:
    """
    Long-term memory that survives across sessions.
    - SQLite for structured data (profile, facts, projects, sessions)
    - ChromaDB for semantic search over memories (optional)
    """

    def __init__(self, user_id: str = "default"):
        self.user_id = user_id
        self.db_path = MEMORY_DB_PATH
        self._init_sqlite()
        self._init_chroma()

    # ── Init ──────────────────────────────────────────────────────
    def _init_sqlite(self):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()

        c.execute("""
            CREATE TABLE IF NOT EXISTS user_profile (
                user_id        TEXT PRIMARY KEY,
                name           TEXT,
                language       TEXT DEFAULT 'hinglish',
                expertise_level TEXT DEFAULT 'intermediate',
                preferences    JSON,
                created_at     TEXT,
                updated_at     TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS projects (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     TEXT,
                name        TEXT,
                description TEXT,
                status      TEXT DEFAULT 'active',
                context     JSON,
                created_at  TEXT,
                updated_at  TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS user_facts (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id    TEXT,
                category   TEXT,
                fact       TEXT,
                importance REAL DEFAULT 1.0,
                source     TEXT,
                created_at TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id       TEXT,
                session_date  TEXT,
                summary       TEXT,
                topics        JSON,
                message_count INTEGER,
                created_at    TEXT
            )
        """)
        c.execute("""
            CREATE TABLE IF NOT EXISTS learned_behaviors (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                pattern    TEXT,
                correction TEXT,
                times_seen INTEGER DEFAULT 1,
                created_at TEXT
            )
        """)
        conn.commit()
        conn.close()

    def _init_chroma(self):
        self.chroma_client = None
        self.collection = None
        if not CHROMA_AVAILABLE:
            return
        try:
            self.chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
            self.collection = self.chroma_client.get_or_create_collection(
                name=f"vishv_memory_{self.user_id}",
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as e:
            print(f"[Memory] ChromaDB init failed: {e}")

    # ── User Profile ──────────────────────────────────────────────
    def _profile_exists(self) -> bool:
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("SELECT 1 FROM user_profile WHERE user_id=?", (self.user_id,))
        exists = c.fetchone() is not None
        conn.close()
        return exists

    def get_or_create_profile(self) -> dict:
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("SELECT * FROM user_profile WHERE user_id=?", (self.user_id,))
        row = c.fetchone()
        conn.close()
        if row:
            return {
                "user_id": row[0], "name": row[1], "language": row[2],
                "expertise_level": row[3],
                "preferences": json.loads(row[4] or "{}"),
            }
        self.update_profile(name="Friend", language="hinglish")
        return self.get_or_create_profile()

    def update_profile(self, **kwargs):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        now = datetime.datetime.now().isoformat()
        profile = self.get_or_create_profile() if self._profile_exists() else {}
        profile.update(kwargs)
        c.execute(
            """INSERT OR REPLACE INTO user_profile
               (user_id, name, language, expertise_level, preferences, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                self.user_id,
                profile.get("name", "Friend"),
                profile.get("language", "hinglish"),
                profile.get("expertise_level", "intermediate"),
                json.dumps(profile.get("preferences", {})),
                profile.get("created_at", now),
                now,
            ),
        )
        conn.commit()
        conn.close()

    # ── Facts ─────────────────────────────────────────────────────
    def store_fact(
        self,
        category: str,
        fact: str,
        importance: float = 1.0,
        source: str = "conversation",
    ):
        """🔒 SQL Injection Safe: Uses parameterized queries + input validation"""
        # 🔒 Input validation
        if not category or len(category) > 100:
            raise ValueError("Category must be 1-100 characters")
        if not fact or len(fact) > 1000:
            raise ValueError("Fact must be 1-1000 characters")
        if not 0.0 <= importance <= 1.0:
            raise ValueError("Importance must be between 0.0 and 1.0")
        
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        # 🔒 SAFE: Parameterized query (no string interpolation)
        c.execute(
            """INSERT INTO user_facts (user_id, category, fact, importance, source, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (self.user_id, category, fact, importance, source,
             datetime.datetime.now().isoformat()),
        )
        conn.commit()
        conn.close()

        # Also index in ChromaDB for semantic search
        if self.collection:
            try:
                self.collection.add(
                    documents=[fact],
                    metadatas=[{"category": category, "user_id": self.user_id, "type": "fact"}],
                    ids=[f"fact_{self.user_id}_{abs(hash(fact))}"],
                )
            except Exception:
                pass

    def get_facts(self, category: Optional[str] = None, limit: int = 20) -> List[dict]:
        """🔒 SQL Injection Safe: Uses parameterized queries"""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        
        # 🔒 Validate limit to prevent abuse
        limit = max(1, min(limit, 100))  # Clamp between 1-100
        
        if category:
            # 🔒 SAFE: Parameterized query (no string interpolation)
            c.execute(
                "SELECT category, fact, importance FROM user_facts "
                "WHERE user_id=? AND category=? ORDER BY importance DESC LIMIT ?",
                (self.user_id, category, limit),
            )
        else:
            # 🔒 SAFE: Parameterized query
            c.execute(
                "SELECT category, fact, importance FROM user_facts "
                "WHERE user_id=? ORDER BY importance DESC LIMIT ?",
                (self.user_id, limit),
            )
        rows = c.fetchall()
        conn.close()
        return [{"category": r[0], "fact": r[1], "importance": r[2]} for r in rows]

    # ── Projects ──────────────────────────────────────────────────
    def add_project(self, name: str, description: str, context: Optional[dict] = None):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        now = datetime.datetime.now().isoformat()
        c.execute(
            """INSERT INTO projects (user_id, name, description, context, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (self.user_id, name, description, json.dumps(context or {}), now, now),
        )
        conn.commit()
        conn.close()

    def get_active_projects(self) -> List[dict]:
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute(
            "SELECT name, description, context, updated_at FROM projects "
            "WHERE user_id=? AND status='active'",
            (self.user_id,),
        )
        rows = c.fetchall()
        conn.close()
        return [
            {
                "name": r[0], "description": r[1],
                "context": json.loads(r[2] or "{}"), "last_active": r[3],
            }
            for r in rows
        ]

    # ── Semantic Search ───────────────────────────────────────────
    def remember(self, query: str, n: int = 5) -> str:
        """
        Search all memories semantically (ChromaDB) or by keyword (SQLite fallback).
        🔒 Input validation to prevent abuse
        """
        # 🔒 Validate inputs
        if not query or len(query) > 500:
            return "Query must be 1-500 characters"
        n = max(1, min(n, 20))  # Clamp between 1-20
        
        if not self.collection:
            facts = self.get_facts(limit=20)
            relevant = [
                f["fact"] for f in facts
                if any(w in f["fact"].lower() for w in query.lower().split())
            ]
            return "\n".join(relevant[:5]) if relevant else "No relevant memories found."
        try:
            count = self.collection.count()
            if count == 0:
                return "No memories stored yet."
            results = self.collection.query(
                query_texts=[query],
                n_results=min(n, count),
                where={"user_id": self.user_id},
            )
            docs = results.get("documents", [[]])[0]
            return "\n".join(docs) if docs else "No relevant memories found."
        except Exception:
            return "Memory search unavailable."

    # ── Session Summaries ─────────────────────────────────────────
    def save_session_summary(self, summary: str, topics: List[str], message_count: int):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute(
            """INSERT INTO sessions (user_id, session_date, summary, topics, message_count, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                self.user_id,
                datetime.date.today().isoformat(),
                summary,
                json.dumps(topics),
                message_count,
                datetime.datetime.now().isoformat(),
            ),
        )
        conn.commit()
        conn.close()

    def get_recent_sessions(self, limit: int = 5) -> List[dict]:
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute(
            "SELECT session_date, summary, topics FROM sessions "
            "WHERE user_id=? ORDER BY created_at DESC LIMIT ?",
            (self.user_id, limit),
        )
        rows = c.fetchall()
        conn.close()
        return [
            {"date": r[0], "summary": r[1], "topics": json.loads(r[2] or "[]")}
            for r in rows
        ]

    # ── LLM Context Builder ───────────────────────────────────────
    def build_context_for_llm(self) -> str:
        """Generate a memory context block to inject into the system prompt."""
        profile  = self.get_or_create_profile()
        facts    = self.get_facts(limit=10)
        projects = self.get_active_projects()
        sessions = self.get_recent_sessions(limit=3)

        lines = [f"## VISHV Memory: About {profile.get('name', 'this user')}"]

        if facts:
            lines.append("\n### Known Facts:")
            for f in facts[:8]:
                lines.append(f"- [{f['category']}] {f['fact']}")

        if projects:
            lines.append("\n### Active Projects:")
            for p in projects[:3]:
                lines.append(f"- {p['name']}: {p['description']}")

        if sessions:
            lines.append("\n### Recent Sessions:")
            for s in sessions[:2]:
                lines.append(f"- {s['date']}: {s['summary'][:100]}")

        return "\n".join(lines)

    # ── Auto-extract facts from conversation ──────────────────────
    def auto_extract_and_store(self, conversation_text: str):
        """
        Use the LLM to extract personal facts from a conversation and store them.
        Call this at the end of each session.
        """
        from ai import call_best_api  # local import to avoid circular dependency

        prompt = (
            "Extract personal facts about the user from this conversation.\n"
            "Return ONLY a JSON array of objects with keys: category, fact, importance (0.0-1.0)\n"
            "Categories: name, skill, project, preference, location, goal, achievement\n\n"
            f"Conversation:\n{conversation_text[:2000]}\n\n"
            'Return format: [{"category": "name", "fact": "User\'s name is Vishv", "importance": 0.9}]\n'
            "Only return the JSON array, nothing else."
        )
        try:
            raw = call_best_api([{"role": "user", "content": prompt}])
            # call_best_api returns (result, engine) tuple
            result = raw[0] if isinstance(raw, tuple) else raw
            if not result:
                return
            result = result.strip()
            if result.startswith("```"):
                result = result.split("```")[1].replace("json", "").strip()
            # Extract JSON array from response
            start = result.find('[')
            end   = result.rfind(']') + 1
            if start != -1 and end > start:
                result = result[start:end]
            facts = json.loads(result)
            for f in facts:
                self.store_fact(f["category"], f["fact"], f.get("importance", 0.5))
            print(f"[Memory] Stored {len(facts)} new facts from session")
        except Exception as e:
            print(f"[Memory] Auto-extract failed: {e}")
