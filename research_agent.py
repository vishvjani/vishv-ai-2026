# -*- coding: utf-8 -*-
# ╔══════════════════════════════════════════════════════════════════════╗
# ║   VISHV DEEP RESEARCH ENGINE — EXA ULTRA EDITION 2026 v6            ║
# ║  Pipeline: Understand → Plan → Search → Extract → Chunk →           ║
# ║            Filter → Embed → Fuse → MMR → Rerank → Synthesize        ║
# ║  Sources: Exa AI (primary) · Tavily · DuckDuckGo · trafilatura      ║
# ║  RAG: ChromaDB (in-memory) + sentence-transformers embeddings        ║
# ║  LLM: Exa AI /answer endpoint — grounded, cited, real-time          ║
# ║  v6 Changes:                                                         ║
# ║    • Groq REMOVED completely — Exa AI is now primary LLM            ║
# ║    • Exa /answer — grounded synthesis with auto-citations           ║
# ║    • Exa neural search — semantic search for higher accuracy         ║
# ║    • 3-engine parallel search — Exa + Tavily + DDG simultaneously   ║
# ║    • Exa highlights — pre-extracted relevant snippets from pages     ║
# ║    • Intent detection via Exa /answer (no Groq needed)              ║
# ║    • Query planning via Exa /answer                                  ║
# ║    • Reranking via Exa /answer                                       ║
# ╚══════════════════════════════════════════════════════════════════════╝

import os
import re
import json
import time
import hashlib
import uuid
import concurrent.futures
from datetime import datetime
from typing import List, Optional, Dict, Any, Tuple

import numpy as np

CURRENT_YEAR = datetime.now().year
CURRENT_DATE = datetime.now().strftime("%B %Y")

# Load .env when run/imported standalone
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:
    pass

# ── Exa AI (primary LLM + neural search) ─────────────────────────────────
try:
    from exa_py import Exa
    _exa_key = os.getenv("EXA_API_KEY")
    _exa_client = Exa(api_key=_exa_key) if _exa_key else None
    EXA_OK = bool(_exa_key)
except Exception:
    _exa_client = None
    EXA_OK = False

# ── Tavily ────────────────────────────────────────────────────────
try:
    from tavily import TavilyClient
    _tavily_key = os.getenv("TAVILY_API_KEY")
    _tavily_client = TavilyClient(api_key=_tavily_key) if _tavily_key else None
    TAVILY_OK = bool(_tavily_key)
except Exception:
    _tavily_client = None
    TAVILY_OK = False

# ── DuckDuckGo ────────────────────────────────────────────────────
try:
    from ddgs import DDGS
    DDGS_OK = True
except ImportError:
    try:
        from duckduckgo_search import DDGS
        DDGS_OK = True
    except Exception:
        DDGS_OK = False

# ── trafilatura ───────────────────────────────────────────────────
try:
    import trafilatura
    TRAFILATURA_OK = True
except Exception:
    TRAFILATURA_OK = False

# ── requests fallback ─────────────────────────────────────────────
try:
    import requests as _requests
    REQUESTS_OK = True
except Exception:
    REQUESTS_OK = False

# ── Rich (optional) ───────────────────────────────────────────────
try:
    from rich.console import Console as _Console
    _console = _Console()
    def _print(msg, style=""):
        _console.print(msg, style=style)
except ImportError:
    def _print(msg, style=""):
        print(msg)

# ── ChromaDB (vector store for RAG) ──────────────────────────────────────
try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_OK = True
except Exception:
    chromadb = None
    CHROMA_OK = False

# ── SentenceTransformers (local embeddings — fast, free) ──────────────────
try:
    from sentence_transformers import SentenceTransformer
    _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    EMBEDDER_OK = True
except Exception:
    _embedder = None
    EMBEDDER_OK = False

# ─────────────────────────────────────────────────────────────────────────
# RAG CONFIG
# ─────────────────────────────────────────────────────────────────────────
CHUNK_SIZE           = 400
CHUNK_OVERLAP        = 100
TOP_K_RETRIEVE       = 20
TOP_K_PER_SUBQUERY   = 10
MAX_SOURCES_EXTRACT  = 20
MAX_SEARCH_RESULTS   = 8
RERANK_CANDIDATES    = 30
MIN_DIVERSITY_SOURCES = 5
MAX_CONTENT_CHARS    = 12000
PARALLEL_EXTRACT     = True


# ══════════════════════════════════════════════════════════════════
# EXA AI LLM HELPERS — /answer endpoint as primary LLM
# ══════════════════════════════════════════════════════════════════

def _exa_answer(query: str, text: bool = True, system_prompt: str = "") -> Dict[str, Any]:
    """
    Call Exa /answer endpoint — grounded LLM answer with citations.
    Returns {"answer": str, "citations": list}
    """
    if not EXA_OK or _exa_client is None:
        raise RuntimeError("Exa AI not available. Check EXA_API_KEY in .env")
    try:
        # Prepend system context to query if provided
        full_query = f"{system_prompt}\n\n{query}" if system_prompt else query
        result = _exa_client.answer(full_query, text=text)
        answer_text = getattr(result, "answer", "") or ""
        citations = getattr(result, "citations", []) or []
        return {"answer": answer_text, "citations": citations}
    except Exception as e:
        raise RuntimeError(f"Exa /answer error: {e}")


def _exa_answer_safe(query: str, fallback: str = "", system_prompt: str = "") -> str:
    """
    Safe wrapper for _exa_answer — returns fallback string on error.
    """
    try:
        result = _exa_answer(query, text=True, system_prompt=system_prompt)
        return result.get("answer", fallback)
    except Exception as e:
        _print(f"  [dim]Exa answer error: {e}[/dim]", "dim")
        return fallback


def _exa_answer_with_citations(query: str, system_prompt: str = "") -> Tuple[str, List[Dict]]:
    """
    Returns (answer_text, citations_list).
    Citations are dicts with title, url, publishedDate.
    """
    try:
        result = _exa_answer(query, text=True, system_prompt=system_prompt)
        answer = result.get("answer", "")
        raw_citations = result.get("citations", [])
        citations = []
        for c in raw_citations:
            if hasattr(c, "url"):
                citations.append({
                    "title": getattr(c, "title", "") or "",
                    "url": getattr(c, "url", "") or "",
                    "published_date": getattr(c, "publishedDate", "") or "",
                })
            elif isinstance(c, dict):
                citations.append({
                    "title": c.get("title", ""),
                    "url": c.get("url", ""),
                    "published_date": c.get("publishedDate", ""),
                })
        return answer, citations
    except Exception as e:
        _print(f"  [dim]Exa answer+citations error: {e}[/dim]", "dim")
        return "", []


# ══════════════════════════════════════════════════════════════════
# 0. INTENT DETECTOR — Exa /answer based intent detection
# ══════════════════════════════════════════════════════════════════
def detect_query_intent(query: str) -> Dict[str, Any]:
    """
    Detect the user's intent using Exa /answer.
    Returns: {type, focus, time_sensitive, answer_format}
    """
    if not EXA_OK:
        return {"type": "general", "focus": query, "time_sensitive": True, "format": "report"}

    prompt = f"""Analyze this research query and return a JSON object describing what the user wants.

Query: {query}

Return JSON with these fields:
- "type": one of ["factual", "comparison", "howto", "latest_news", "analysis", "definition", "list", "general"]
- "focus": the core topic in 5 words or less
- "time_sensitive": true if user wants latest/current/{CURRENT_YEAR} info or topic is fast-moving (AI, crypto, politics, sports, startups, tech)
- "wants_numbers": true if user wants stats, prices, data
- "wants_steps": true if user wants instructions or steps
- "language_hint": "hinglish" if query has Hindi/Urdu words, else "english"

Return ONLY valid JSON, no explanation."""

    try:
        raw = _exa_answer_safe(prompt, fallback="{}")
        start = raw.find("{")
        end   = raw.rfind("}") + 1
        if start != -1 and end > start:
            intent = json.loads(raw[start:end])
            _print(f"  🎯 Intent: {intent.get('type')} | time_sensitive={intent.get('time_sensitive')}", "dim")
            return intent
    except Exception:
        pass
    return {"type": "general", "focus": query, "time_sensitive": True, "format": "report"}


# ══════════════════════════════════════════════════════════════════
# 0b. ML DYNAMIC TOP-K
# ══════════════════════════════════════════════════════════════════
def ml_decide_top_k(query: str, intent: dict, total_chunks: int) -> int:
    """ML heuristic to decide retrieval depth based on query complexity."""
    base_k = {
        "factual":     5,
        "definition":  8,
        "howto":       12,
        "comparison":  16,
        "list":        14,
        "analysis":    20,
        "latest_news": 25,
        "general":     15,
    }.get(intent.get("type", "general"), 15)

    if intent.get("time_sensitive"):
        base_k = max(base_k, 20)

    word_count = len(query.split())
    if word_count > 20:
        base_k = min(base_k + 5, 25)

    return min(base_k, max(total_chunks, 5))


# ══════════════════════════════════════════════════════════════════
# 0c. CHUNK QUALITY FILTER
# ══════════════════════════════════════════════════════════════════
def filter_quality_chunks(chunks: List[str]) -> List[str]:
    """Remove low-quality chunks: nav menus, cookie notices, short fragments."""
    boilerplate_signals = [
        "cookie", "privacy policy", "terms of service",
        "subscribe to our", "click here", "javascript",
        "accept all cookies", "©", "all rights reserved",
        "sign up for", "newsletter", "advertisement",
    ]
    quality = []
    for chunk in chunks:
        lower = chunk.lower()
        if len(chunk.split()) < 30:
            continue
        boilerplate_hits = sum(1 for s in boilerplate_signals if s in lower)
        if boilerplate_hits >= 2:
            continue
        quality.append(chunk)
    return quality if quality else chunks


# ══════════════════════════════════════════════════════════════════
# 0d. MMR RERANKER — Maximal Marginal Relevance deduplication
# ══════════════════════════════════════════════════════════════════
def mmr_rerank(query: str, chunks: List[Dict], top_k: int,
               lambda_param: float = 0.7) -> List[Dict]:
    """MMR — balances relevance + diversity. Falls back to score order if embedder unavailable."""
    if not EMBEDDER_OK or not chunks or len(chunks) <= top_k:
        return chunks[:top_k]

    try:
        query_emb   = _embedder.encode([query])[0]
        chunk_texts = [c["text"] for c in chunks]
        chunk_embs  = _embedder.encode(chunk_texts, show_progress_bar=False)

        selected_indices: List[int] = []
        remaining = list(range(len(chunks)))

        while len(selected_indices) < top_k and remaining:
            best_idx   = None
            best_score = -1.0

            for idx in remaining:
                norm_q = np.linalg.norm(query_emb)
                norm_c = np.linalg.norm(chunk_embs[idx])
                rel = float(np.dot(query_emb, chunk_embs[idx]) / (norm_q * norm_c + 1e-9))

                if selected_indices:
                    sim_scores = [
                        float(
                            np.dot(chunk_embs[idx], chunk_embs[s]) /
                            (np.linalg.norm(chunk_embs[idx]) * np.linalg.norm(chunk_embs[s]) + 1e-9)
                        )
                        for s in selected_indices
                    ]
                    redundancy = max(sim_scores)
                else:
                    redundancy = 0.0

                score = lambda_param * rel - (1 - lambda_param) * redundancy
                if score > best_score:
                    best_score = score
                    best_idx   = idx

            if best_idx is not None:
                selected_indices.append(best_idx)
                remaining.remove(best_idx)

        result = [chunks[i] for i in selected_indices]
        _print(f"  🔁 MMR dedup: {len(chunks)} → {len(result)} diverse chunks (λ={lambda_param})", "dim")
        return result

    except Exception as e:
        _print(f"  [dim]MMR error (falling back to score order): {e}[/dim]", "dim")
        return chunks[:top_k]


# ══════════════════════════════════════════════════════════════════
# 1. QUERY PLANNER — Exa /answer based sub-query generation
# ══════════════════════════════════════════════════════════════════
def plan_research_queries(topic: str, intent: Optional[Dict] = None) -> List[str]:
    """
    Use Exa /answer to generate 5-7 focused, diverse sub-queries.
    Intent-aware: adjusts angles based on what user actually wants.
    """
    if not EXA_OK:
        return [topic, f"{topic} {CURRENT_YEAR}", f"{topic} latest"]

    intent = intent or {}
    intent_type = intent.get("type", "general")

    if intent_type == "comparison":
        angles = "- Direct comparison with pros/cons\n- Feature-by-feature breakdown\n- Use cases for each\n- Expert recommendations\n- Latest benchmarks/reviews"
    elif intent_type == "howto":
        angles = "- Step-by-step guide\n- Prerequisites and requirements\n- Common mistakes to avoid\n- Best practices\n- Tools/resources needed"
    elif intent_type == "latest_news":
        angles = f"- Latest news {CURRENT_YEAR}\n- Recent developments\n- Current status\n- Future outlook\n- Expert opinions"
    elif intent_type == "factual":
        angles = "- Core facts and definition\n- Key statistics and numbers\n- Historical context\n- Current state\n- Authoritative sources"
    elif intent_type == "list":
        angles = "- Comprehensive list with details\n- Rankings and ratings\n- Pros/cons of each item\n- Expert picks\n- Latest additions"
    else:
        angles = f"- Core overview and definition\n- Latest updates {CURRENT_YEAR}\n- Key statistics and data\n- Comparisons and alternatives\n- Real-world examples\n- Expert analysis"

    prompt = f"""You are an expert research strategist. Today is {CURRENT_DATE}.

Break this topic into 5-7 highly focused, diverse search queries for maximum web coverage.

Topic: {topic}

Research angles to cover:
{angles}

RULES:
- Each query must be specific and searchable
- Include "{CURRENT_YEAR}" in at least 2 queries for fresh results
- Queries should be in English (translate if needed)
- Make queries that will find REAL, SPECIFIC information
- Avoid vague queries

Return ONLY a JSON array of query strings. No explanation.
["query 1", "query 2", ...]"""

    try:
        raw = _exa_answer_safe(prompt, fallback="[]")
        start = raw.find("[")
        end   = raw.rfind("]") + 1
        if start != -1 and end > start:
            queries = json.loads(raw[start:end])
            if isinstance(queries, list) and queries:
                if topic not in queries:
                    queries.insert(0, topic)
                has_year = any(str(CURRENT_YEAR) in q for q in queries)
                if not has_year:
                    queries.append(f"{topic} {CURRENT_YEAR} latest")
                _print(f"  📋 Planned {len(queries)} sub-queries", "dim")
                return queries[:7]
    except Exception as e:
        _print(f"  [dim]Query planner error: {e}[/dim]", "dim")

    return [
        topic,
        f"{topic} {CURRENT_YEAR}",
        f"{topic} latest news",
        f"{topic} complete guide",
        f"best {topic} explained",
    ]


# ══════════════════════════════════════════════════════════════════
# 2. SEARCH — Exa AI (primary) + Tavily + DuckDuckGo (parallel)
# ══════════════════════════════════════════════════════════════════
def search_exa(query: str, max_results: int = 8, news_mode: bool = False) -> List[dict]:
    """
    Exa AI neural search — semantic similarity based, highest accuracy.
    news_mode=True → category='news' + date filter for fresh results.
    Highlights feature extracts the most relevant sentences from each page.
    """
    if not EXA_OK or _exa_client is None:
        return []
    try:
        contents_opts: Dict[str, Any] = {
            "highlights": {
                "num_sentences":      4,
                "highlights_per_url": 2,
            },
            "text": {"max_characters": 3000},
        }

        search_kwargs: Dict[str, Any] = {
            "num_results": max_results,
            "type":        "neural",
            "contents":    contents_opts,
        }

        if news_mode:
            from datetime import timedelta
            cutoff = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
            search_kwargs["category"]             = "news"
            search_kwargs["start_published_date"] = cutoff
            search_kwargs["type"]                 = "keyword"

        response = _exa_client.search(query, **search_kwargs)

        results = []
        for r in response.results:
            url  = getattr(r, "url", "") or ""
            if not url:
                continue

            title      = getattr(r, "title", "") or url
            pub_date   = getattr(r, "published_date", "") or ""
            score      = getattr(r, "score", 0.7) or 0.7

            highlights_obj = getattr(r, "highlights", None)
            text_obj       = getattr(r, "text", None)

            if isinstance(highlights_obj, list):
                highlights = highlights_obj
            elif hasattr(highlights_obj, "highlights"):
                highlights = highlights_obj.highlights or []
            else:
                highlights = []

            raw_text = ""
            if isinstance(text_obj, str):
                raw_text = text_obj
            elif hasattr(text_obj, "text"):
                raw_text = text_obj.text or ""

            if highlights:
                content = " ".join(str(h) for h in highlights)
                if raw_text:
                    content = content + "\n\n" + raw_text[:2000]
            else:
                content = raw_text[:MAX_CONTENT_CHARS]

            results.append({
                "title":          title,
                "url":            url,
                "content":        content,
                "score":          float(score),
                "source":         "exa_news" if news_mode else "exa",
                "published_date": pub_date[:10] if pub_date else "",
            })

        mode_label = "📰 Exa NEWS" if news_mode else "🔮 Exa AI"
        _print(f"  {mode_label}: {len(results)} neural results for '{query[:50]}'", "dim")
        return results

    except Exception as e:
        _print(f"  [dim]Exa search error: {e}[/dim]", "dim")
        return []


def search_tavily(query: str, max_results: int = 8, news_mode: bool = False) -> List[dict]:
    """Tavily search with optional news mode."""
    if not TAVILY_OK:
        return []
    try:
        search_kwargs: Dict[str, Any] = {
            "query":               query,
            "search_depth":        "advanced",
            "max_results":         max_results,
            "include_raw_content": True,
            "days":                365,
        }
        if news_mode:
            search_kwargs["topic"] = "news"
            search_kwargs["days"]  = 7

        response = _tavily_client.search(**search_kwargs)
        results = []
        for r in response.get("results", []):
            content = r.get("raw_content") or r.get("content", "")
            results.append({
                "title":          r.get("title", ""),
                "url":            r.get("url", ""),
                "content":        content,
                "score":          r.get("score", 0.5),
                "source":         "tavily_news" if news_mode else "tavily",
                "published_date": r.get("published_date", ""),
            })
        mode_label = "📰 Tavily NEWS" if news_mode else "🔎 Tavily"
        _print(f"  {mode_label}: {len(results)} results for '{query[:50]}'", "dim")
        return results
    except Exception as e:
        _print(f"  [dim]Tavily error: {e}[/dim]", "dim")
        if news_mode:
            return search_tavily(query, max_results, news_mode=False)
        return []


def search_duckduckgo(query: str, max_results: int = 8, news_mode: bool = False) -> List[dict]:
    """DDG search with optional news mode."""
    if not DDGS_OK:
        return []
    try:
        results = []
        with DDGS() as ddgs:
            if news_mode:
                news_items = ddgs.news(query, max_results=max_results)
                for r in news_items:
                    results.append({
                        "title":          r.get("title", ""),
                        "url":            r.get("url", ""),
                        "content":        r.get("body", "") or r.get("excerpt", ""),
                        "score":          0.6,
                        "source":         "ddg_news",
                        "published_date": r.get("date", ""),
                    })
                _print(f"  📰 DDG NEWS: {len(results)} results for '{query[:50]}'", "dim")
            else:
                for r in ddgs.text(query, max_results=max_results):
                    results.append({
                        "title":          r.get("title", ""),
                        "url":            r.get("href", ""),
                        "content":        r.get("body", ""),
                        "score":          0.4,
                        "source":         "duckduckgo",
                        "published_date": "",
                    })
                _print(f"  🦆 DuckDuckGo: {len(results)} results for '{query[:50]}'", "dim")
        return results
    except Exception as e:
        _print(f"  [dim]DDG error: {e}[/dim]", "dim")
        if news_mode:
            return search_duckduckgo(query, max_results, news_mode=False)
        return []


def _smart_search(query: str, max_results: int = MAX_SEARCH_RESULTS,
                  news_mode: bool = False) -> List[dict]:
    """
    Run Exa AI + Tavily + DuckDuckGo in parallel, merge results, deduplicate by URL.
    - Exa AI: neural/semantic search — highest accuracy, pre-extracted highlights (PRIMARY)
    - Tavily: keyword search, advanced depth, raw content
    - DuckDuckGo: free fallback, broad coverage
    Exa results get a score boost (0.1) due to higher semantic accuracy.
    """
    all_results = []
    seen_urls = set()

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        exa_future    = executor.submit(search_exa, query, max_results, news_mode)
        tavily_future = executor.submit(search_tavily, query, max_results, news_mode)
        ddg_future    = executor.submit(search_duckduckgo, query, max_results, news_mode)

        exa_results    = exa_future.result()
        tavily_results = tavily_future.result()
        ddg_results    = ddg_future.result()

    # Boost Exa scores — neural search is more semantically accurate
    for r in exa_results:
        r["score"] = min(1.0, r.get("score", 0.7) + 0.1)

    # Merge order: Exa first (highest accuracy), then Tavily (deep content), then DDG (coverage)
    for r in exa_results + tavily_results + ddg_results:
        url = r.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            all_results.append(r)
        elif url and url in seen_urls:
            # Enrich existing Exa result with Tavily raw content if longer
            for existing in all_results:
                if existing.get("url") == url:
                    existing_len = len(existing.get("content", ""))
                    new_len = len(r.get("content", ""))
                    if new_len > existing_len + 200:
                        existing["content"] = existing.get("content", "") + "\n\n" + r.get("content", "")[:2000]
                    break

    if not all_results:
        all_results = search_duckduckgo(query, max_results, news_mode)

    if news_mode and all_results:
        def _date_key(r):
            d = r.get("published_date", "")
            return d if d else "0000"
        all_results.sort(key=_date_key, reverse=True)

    return all_results


# ══════════════════════════════════════════════════════════════════
# 3. WEB CONTENT EXTRACTOR — trafilatura + requests fallback
# ══════════════════════════════════════════════════════════════════
def extract_web_content(url: str, timeout: int = 12) -> Optional[str]:
    """Extract clean article text from a URL. Returns up to MAX_CONTENT_CHARS."""
    if not url:
        return None
    try:
        if TRAFILATURA_OK:
            downloaded = trafilatura.fetch_url(url)
            if downloaded:
                text = trafilatura.extract(
                    downloaded,
                    include_comments=False,
                    include_tables=True,
                    no_fallback=False,
                    favor_precision=False,
                )
                if text and len(text) > 150:
                    return text[:MAX_CONTENT_CHARS]

        if REQUESTS_OK:
            resp = _requests.get(
                url, timeout=timeout,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                }
            )
            if resp.status_code == 200:
                text = re.sub(r"<[^>]+>", " ", resp.text)
                text = re.sub(r"\s+", " ", text).strip()
                return text[:MAX_CONTENT_CHARS] if len(text) > 150 else None
    except Exception as e:
        _print(f"  [dim]Extract error ({url[:40]}): {e}[/dim]", "dim")
    return None


def extract_web_content_parallel(results: List[dict], max_sources: int = MAX_SOURCES_EXTRACT) -> List[dict]:
    """Extract full content from multiple URLs in parallel."""
    to_extract = []
    skip = []

    for r in results[:max_sources]:
        existing = r.get("content", "")
        if not existing or len(existing) < 400:
            to_extract.append(r)
        else:
            skip.append(r)

    if not to_extract:
        return results

    _print(f"  📄 Parallel extracting {len(to_extract)} URLs...", "dim")

    def _extract_one(r):
        text = extract_web_content(r.get("url", ""))
        if text:
            r["content"] = text
        return r

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        extracted = list(executor.map(_extract_one, to_extract))

    extracted_count = sum(1 for r in extracted if len(r.get("content", "")) > 400)
    _print(f"  📄 Extracted full content from {extracted_count}/{len(to_extract)} sources", "dim")

    return extracted + skip + results[max_sources:]


# ══════════════════════════════════════════════════════════════════
# 4. CHUNKER — sentence-aware overlapping chunks
# ══════════════════════════════════════════════════════════════════
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks, respecting sentence boundaries."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    if not sentences:
        return []

    chunks = []
    current_words = []
    current_count = 0

    for sentence in sentences:
        s_words = sentence.split()
        s_count = len(s_words)

        if current_count + s_count > chunk_size and current_words:
            chunk = " ".join(current_words)
            if len(chunk.strip()) > 80:
                chunks.append(chunk)
            overlap_words = current_words[-overlap:] if len(current_words) > overlap else current_words[:]
            current_words = overlap_words + s_words
            current_count = len(current_words)
        else:
            current_words.extend(s_words)
            current_count += s_count

    if current_words:
        chunk = " ".join(current_words)
        if len(chunk.strip()) > 80:
            chunks.append(chunk)

    return chunks


# ══════════════════════════════════════════════════════════════════
# 5. RAG VECTOR STORE — ChromaDB in-memory with local embeddings
# ══════════════════════════════════════════════════════════════════
class RAGStore:
    """
    In-memory RAG store using ChromaDB + sentence-transformers.
    Each research session gets a fresh isolated collection.
    Falls back to simple keyword matching if Chroma/Embedder unavailable.
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.collection_name = f"research_{session_id[:16]}"
        self.chroma_client = None
        self.collection = None
        self.fallback_docs: List[Dict] = []

        if CHROMA_OK:
            try:
                self.chroma_client = chromadb.Client(Settings(anonymized_telemetry=False))
                embed_fn = _LocalEmbeddingFunction() if EMBEDDER_OK else None
                self.collection = self.chroma_client.create_collection(
                    name=self.collection_name,
                    embedding_function=embed_fn,
                    metadata={"hnsw:space": "cosine"},
                )
                _print("  🗄️  RAG store: ChromaDB (in-memory) initialized", "dim")
            except Exception as e:
                _print(f"  [dim]ChromaDB init failed, using fallback: {e}[/dim]", "dim")
                self.collection = None
        else:
            _print("  [dim]ChromaDB not found — using keyword fallback RAG[/dim]", "dim")

    def add_chunks(self, chunks: List[str], metadata_list: List[Dict]) -> int:
        if not chunks:
            return 0
        added = 0
        if self.collection is not None:
            ids       = [str(uuid.uuid4()) for _ in chunks]
            metadatas = metadata_list if len(metadata_list) == len(chunks) else [{}] * len(chunks)
            try:
                self.collection.add(documents=chunks, ids=ids, metadatas=metadatas)
                added = len(chunks)
            except Exception as e:
                _print(f"  [dim]Chroma add error: {e}[/dim]", "dim")
                for chunk, meta in zip(chunks, metadatas):
                    self.fallback_docs.append({"text": chunk, "meta": meta})
                added = len(chunks)
        else:
            for chunk, meta in zip(chunks, metadata_list):
                self.fallback_docs.append({"text": chunk, "meta": meta})
            added = len(chunks)
        return added

    def retrieve(self, query: str, top_k: int = TOP_K_RETRIEVE) -> List[Dict]:
        if self.collection is not None:
            try:
                n = min(top_k, self.collection.count())
                if n == 0:
                    return []
                results = self.collection.query(
                    query_texts=[query],
                    n_results=n,
                    include=["documents", "metadatas", "distances"],
                )
                docs  = results.get("documents", [[]])[0]
                metas = results.get("metadatas", [[]])[0]
                dists = results.get("distances", [[]])[0]
                return [
                    {"text": d, "meta": m, "score": 1 - dist}
                    for d, m, dist in zip(docs, metas, dists)
                ]
            except Exception as e:
                _print(f"  [dim]Chroma query error: {e}[/dim]", "dim")
        return _keyword_retrieve(query, self.fallback_docs, top_k)

    def retrieve_multi(self, queries: List[str], top_k_each: int = TOP_K_PER_SUBQUERY) -> List[Dict]:
        seen_hashes: Dict[str, Dict] = {}
        for q in queries:
            hits = self.retrieve(q, top_k=top_k_each)
            for hit in hits:
                h = hashlib.md5(hit["text"].encode()).hexdigest()
                if h not in seen_hashes:
                    seen_hashes[h] = hit
                else:
                    if hit["score"] > seen_hashes[h]["score"]:
                        seen_hashes[h] = hit
        merged = list(seen_hashes.values())
        merged.sort(key=lambda x: x["score"], reverse=True)
        _print(f"  🔀 Multi-query fusion: {len(merged)} unique chunks from {len(queries)} queries", "dim")
        return merged

    def count(self) -> int:
        if self.collection is not None:
            try:
                return self.collection.count()
            except Exception:
                pass
        return len(self.fallback_docs)


class _LocalEmbeddingFunction:
    """Wraps sentence-transformers for ChromaDB."""
    def __call__(self, input: List[str]) -> List[List[float]]:
        if _embedder is None:
            raise RuntimeError("Embedder not available")
        return _embedder.encode(input, show_progress_bar=False).tolist()


def _keyword_retrieve(query: str, docs: List[Dict], top_k: int) -> List[Dict]:
    """Simple keyword-overlap retrieval as RAG fallback."""
    query_words = set(query.lower().split())
    scored = []
    for doc in docs:
        text_words = set(doc["text"].lower().split())
        overlap = len(query_words & text_words)
        score = overlap / (len(query_words) + 1)
        scored.append({"text": doc["text"], "meta": doc.get("meta", {}), "score": score})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


# ══════════════════════════════════════════════════════════════════
# 5b. LLM RERANKER — Exa /answer based reranking
# ══════════════════════════════════════════════════════════════════
def llm_rerank(query: str, candidates: List[Dict], top_k: int = TOP_K_RETRIEVE) -> List[Dict]:
    """
    Use Exa /answer to rerank candidate chunks by true relevance.
    Falls back to score-based ordering if Exa unavailable.
    """
    if not EXA_OK or len(candidates) <= top_k:
        return candidates[:top_k]

    previews = []
    for i, c in enumerate(candidates[:RERANK_CANDIDATES]):
        preview = c["text"][:200].replace("\n", " ")
        previews.append(f"{i}: {preview}")

    previews_text = "\n".join(previews)

    prompt = f"""You are a relevance judge. Given a research query and a list of text chunks,
return the indices of the TOP {top_k} most relevant chunks in order of relevance (most relevant first).

Query: {query}

Chunks:
{previews_text}

Return ONLY a JSON array of integer indices, e.g. [3, 0, 7, 1, 5, 2, 8, 4, 6, 9]
No explanation. Just the JSON array of {top_k} indices:"""

    try:
        raw = _exa_answer_safe(prompt, fallback="[]")
        start = raw.find("[")
        end   = raw.rfind("]") + 1
        if start != -1 and end > start:
            indices = json.loads(raw[start:end])
            if isinstance(indices, list):
                reranked = []
                seen = set()
                for idx in indices:
                    if isinstance(idx, int) and 0 <= idx < len(candidates) and idx not in seen:
                        reranked.append(candidates[idx])
                        seen.add(idx)
                for i, c in enumerate(candidates):
                    if len(reranked) >= top_k:
                        break
                    if i not in seen:
                        reranked.append(c)
                _print(f"  🎯 LLM reranker: selected top {len(reranked)} from {len(candidates)} candidates", "dim")
                return reranked[:top_k]
    except Exception as e:
        _print(f"  [dim]Reranker error: {e}[/dim]", "dim")

    return candidates[:top_k]


# ══════════════════════════════════════════════════════════════════
# 5c. SOURCE DIVERSITY FILTER
# ══════════════════════════════════════════════════════════════════
def enforce_source_diversity(chunks: List[Dict], min_sources: int = MIN_DIVERSITY_SOURCES) -> List[Dict]:
    """Ensure the final chunk list comes from at least min_sources different URLs."""
    if not chunks:
        return chunks

    source_counts: Dict[str, int] = {}
    diverse: List[Dict] = []
    overflow: List[Dict] = []

    for chunk in chunks:
        url = chunk.get("meta", {}).get("url", "unknown")
        count = source_counts.get(url, 0)
        if count < 3:
            diverse.append(chunk)
            source_counts[url] = count + 1
        else:
            overflow.append(chunk)

    unique_sources = len(source_counts)
    if unique_sources < min_sources and overflow:
        for chunk in overflow:
            url = chunk.get("meta", {}).get("url", "unknown")
            if url not in source_counts:
                diverse.append(chunk)
                source_counts[url] = 1
            if len(source_counts) >= min_sources:
                break

    _print(f"  🌍 Source diversity: {len(source_counts)} unique sources in final set", "dim")
    return diverse


# ══════════════════════════════════════════════════════════════════
# 6. SYNTHESIZER — Exa /answer grounded synthesis with citations
# ══════════════════════════════════════════════════════════════════
def synthesize_with_rag(
    topic: str,
    retrieved_chunks: List[Dict],
    intent: Optional[Dict] = None,
    search_snippets: Optional[List[Dict]] = None,
) -> str:
    """
    Synthesize research using Exa /answer — grounded, cited, real-time.
    Exa /answer automatically searches the web and generates a cited answer.
    Retrieved chunks are used to build a rich, specific prompt.
    """
    intent = intent or {}
    intent_type = intent.get("type", "general")
    wants_steps = intent.get("wants_steps", False)
    wants_numbers = intent.get("wants_numbers", False)
    time_sensitive = intent.get("time_sensitive", False)

    # Build context from chunks for the prompt
    context_parts = []
    seen_sources: Dict[str, int] = {}
    source_counter = 1

    for i, chunk in enumerate(retrieved_chunks):
        meta  = chunk.get("meta", {})
        url   = meta.get("url", "")
        title = meta.get("title", "Unknown Source")
        score = chunk.get("score", 0)
        text  = chunk.get("text", "")
        pub_date = meta.get("published_date", "")
        date_label = f" | 📅 {pub_date}" if pub_date else ""

        if url and url not in seen_sources:
            seen_sources[url] = source_counter
            source_counter += 1
        src_num = seen_sources.get(url, "?")

        context_parts.append(
            f"[Chunk {i+1} | Source {src_num}: {title[:60]}{date_label} | relevance: {score:.3f}]\n{text}"
        )

    # Add raw search snippets as additional context
    if search_snippets:
        for i, r in enumerate(search_snippets[:8]):
            url = r.get("url", "")
            if url and url not in seen_sources:
                seen_sources[url] = source_counter
                source_counter += 1
            src_num = seen_sources.get(url, "?")
            context_parts.append(
                f"[Snippet {i+1} | Source {src_num}: {r.get('title','')[:50]}]\n{r.get('content','')[:500]}"
            )

    context = "\n\n---\n\n".join(context_parts[:20])  # limit context size

    # Build format instructions based on intent
    if intent_type == "howto" or wants_steps:
        format_instruction = """Write a clear step-by-step guide:
## 🎯 Direct Answer
## 📋 Step-by-Step Guide
## ⚠️ Important Notes
## 📚 Sources"""
    elif intent_type == "comparison":
        format_instruction = """Write a clear comparison:
## 🎯 Quick Answer
## ⚖️ Side-by-Side Comparison
## 📊 Detailed Breakdown
## 🏆 Recommendation
## 📚 Sources"""
    elif intent_type == "latest_news":
        format_instruction = f"""Write a current news summary for {CURRENT_DATE}:
## 🔴 Breaking / Latest
## 📌 Key Developments
## 🔮 What's Next
## 📚 Sources"""
    elif intent_type == "list":
        format_instruction = """Write a comprehensive list:
## 🎯 Quick Answer
## 📋 Complete List
## 💡 Key Insights
## 📚 Sources"""
    else:
        format_instruction = f"""Write a comprehensive research report:
## 🎯 Direct Answer
## 📌 Key Facts & Findings
## 📊 Detailed Analysis
## 🔄 Latest Developments ({CURRENT_DATE})
## 🎯 Conclusion
## 📚 Sources"""

    numbers_instruction = "\n- PRIORITIZE: Include all specific numbers, prices, statistics, percentages" if wants_numbers else ""
    news_instruction = (
        f"\n- NEWS MODE: Lead with the most recent event. Include exact dates. "
        f"Only use {CURRENT_YEAR} information."
    ) if (time_sensitive or intent_type == "latest_news") else ""

    full_prompt = f"""You are VISHV, a world-class research analyst. Today is {CURRENT_DATE}.

USER'S EXACT QUESTION: {topic}

CRITICAL RULES:
1. Answer the EXACT question asked — don't give a generic overview
2. Use information from the retrieved web data below
3. Cite sources with [Source N] for every key claim
4. Include specific details: names, numbers, dates, versions
5. Only use information from {CURRENT_YEAR} or {CURRENT_YEAR - 1}
6. Be direct — start with the answer, then details{numbers_instruction}{news_instruction}

{format_instruction}

RETRIEVED WEB DATA ({len(retrieved_chunks)} chunks from {len(seen_sources)} sources):
{context}

Write the comprehensive answer now:"""

    if not EXA_OK:
        # Pure snippet fallback if Exa completely unavailable
        lines = [f"## Research: {topic}\n"]
        for chunk in retrieved_chunks[:6]:
            meta = chunk.get("meta", {})
            lines.append(f"• **{meta.get('title', '')}**\n  {chunk['text'][:400]}\n")
        return "\n".join(lines)

    try:
        # Use Exa /answer — it searches the web AND generates a grounded answer
        answer, citations = _exa_answer_with_citations(full_prompt)

        if not answer:
            raise ValueError("Empty answer from Exa")

        # Build sources section from Exa citations + our retrieved sources
        sources_lines = []
        exa_urls = set()
        for i, c in enumerate(citations, 1):
            url = c.get("url", "")
            title = c.get("title", url)
            pub = c.get("published_date", "")
            date_str = f" | {pub[:10]}" if pub else ""
            sources_lines.append(f"  [{i}] {title[:70]}{date_str}\n      {url}")
            exa_urls.add(url)

        # Add any retrieved sources not already in citations
        extra_idx = len(citations) + 1
        for url, num in sorted(seen_sources.items(), key=lambda x: x[1]):
            if url not in exa_urls:
                sources_lines.append(f"  [{extra_idx}] {url}")
                extra_idx += 1

        sources_section = "\n".join(sources_lines)
        if sources_section:
            answer += f"\n\n---\n**🔗 Sources (Exa AI Grounded):**\n{sources_section}"

        return answer

    except Exception as e:
        _print(f"  [dim]Exa synthesis error: {e}[/dim]", "dim")
        # Fallback: build answer from chunks directly
        lines = [f"## Research: {topic}\n*(Exa synthesis error — showing retrieved data)*\n"]
        for chunk in retrieved_chunks[:6]:
            meta = chunk.get("meta", {})
            lines.append(f"• **{meta.get('title', '')}**\n  {chunk['text'][:400]}\n  🔗 {meta.get('url','')}\n")
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════
# 7. MAIN RAG RESEARCH ORCHESTRATOR — EXA ULTRA EDITION v6
# ══════════════════════════════════════════════════════════════════
def research_agent(command: str) -> str:
    """
    VISHV RAG Research Engine — Exa Ultra Edition v6 Pipeline:

    0.  Detect intent — Exa /answer based intent detection
    0b. ML Dynamic Top-K — decide retrieval depth based on query complexity
    0c. Chunk quality filter — remove boilerplate before indexing
    0d. MMR reranker — Maximal Marginal Relevance deduplication
    1.  Translate Hinglish → English if needed (via Exa /answer)
    2.  Plan 5-7 diverse sub-queries (Exa /answer, intent-aware, year-specific)
    3.  Search each query (Exa AI + Tavily + DDG in parallel), 8 results each
    4.  Extract full article content in parallel (up to 20 sources)
    5.  Sentence-aware chunking (400 words, 100 overlap)
    5b. Quality filter — removes cookie notices, nav menus, boilerplate
    6.  Embed chunks and store in ChromaDB (in-memory RAG)
    7.  ML Dynamic Top-K + Multi-query fusion retrieval
    7b. MMR deduplication — diverse, non-redundant chunk selection
    8.  Exa /answer reranker (scores top-30 → picks best N)
    9.  Source diversity filter (ensure ≥5 different sources)
    10. Exa /answer grounded synthesis — real-time, cited, accurate
    """
    _print(f"\n🔬 VISHV EXA ULTRA RESEARCH v6: {command[:70]}", "bold cyan")
    _print(f"  🔌 Engines: Exa AI={'✅' if EXA_OK else '❌'} | Tavily={'✅' if TAVILY_OK else '❌'} | DDG={'✅' if DDGS_OK else '❌'}", "dim")
    start_time = time.time()

    # ── Step 0: Detect intent ──────────────────────────────────────
    _print("  🎯 Step 0/10: Detecting query intent via Exa...", "dim")
    intent = detect_query_intent(command)

    # ── Step 1: Translate if Hinglish ─────────────────────────────
    search_query = command
    if intent.get("language_hint") == "hinglish":
        _print("  🌐 Step 1/10: Translating Hinglish → English via Exa...", "dim")
        search_query = enhance_research_prompt(command)
        _print(f"  🌐 Translated: {search_query[:80]}", "dim")
    else:
        _print("  🌐 Step 1/10: Query language OK (English)", "dim")

    # ── Step 2: Plan queries ───────────────────────────────────────
    _print("  📋 Step 2/10: Planning research queries via Exa...", "dim")
    queries = plan_research_queries(search_query, intent)
    _print(f"  📋 Queries: {queries}", "dim")

    # ── Step 3: Search all queries (parallel per query) ────────────
    _print(f"  🔎 Step 3/10: Searching {len(queries)} queries (Exa+Tavily+DDG parallel)...", "dim")
    all_results: List[dict] = []
    seen_urls: set = set()

    is_news = intent.get("type") == "latest_news" or intent.get("time_sensitive", False)
    if is_news:
        _print("  📰 NEWS MODE: Using Exa news + Tavily news + DDG news APIs for fresh results", "dim")

    def _search_one(q):
        return _smart_search(q, max_results=MAX_SEARCH_RESULTS, news_mode=is_news)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        query_results = list(executor.map(_search_one, queries))

    for results in query_results:
        for r in results:
            url = r.get("url", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                all_results.append(r)

    if is_news and all_results:
        latest_query = f"{search_query} latest {CURRENT_YEAR}"
        extra = _smart_search(latest_query, max_results=6, news_mode=True)
        for r in extra:
            url = r.get("url", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                all_results.append(r)
        _print(f"  📰 News boost: added {len(extra)} extra fresh results", "dim")

    if not all_results:
        return (
            f"❌ No search results found for: '{command}'\n"
            "Check your EXA_API_KEY, TAVILY_API_KEY in .env or internet connection."
        )
    _print(f"  🌐 Collected {len(all_results)} unique sources from {len(queries)} queries", "dim")

    raw_snippets = all_results[:15]
    if is_news:
        raw_snippets = sorted(
            raw_snippets,
            key=lambda r: r.get("published_date", "") or "0000",
            reverse=True
        )

    # ── Step 4: Extract full content in parallel ───────────────────
    _print(f"  📄 Step 4/10: Parallel extracting up to {MAX_SOURCES_EXTRACT} sources...", "dim")
    all_results = extract_web_content_parallel(all_results, max_sources=MAX_SOURCES_EXTRACT)

    # ── Step 5: Chunk all content ──────────────────────────────────
    _print(f"  ✂️  Step 5/10: Sentence-aware chunking ({CHUNK_SIZE} words, {CHUNK_OVERLAP} overlap)...", "dim")
    session_id = hashlib.md5(command.encode()).hexdigest()
    rag_store  = RAGStore(session_id)

    all_chunks: List[str] = []
    all_metas:  List[Dict] = []

    for r in all_results:
        content = r.get("content", "")
        if not content or len(content) < 50:
            continue
        chunks = chunk_text(content)
        for chunk in chunks:
            all_chunks.append(chunk)
            all_metas.append({
                "url":            r.get("url", ""),
                "title":          r.get("title", ""),
                "source":         r.get("source", ""),
                "published_date": r.get("published_date", ""),
            })

    if not all_chunks:
        _print("  ⚠️  No chunks extracted — using search snippets directly", "yellow")
        return _synthesize_from_snippets(command, raw_snippets, intent)

    _print(f"  📦 Created {len(all_chunks)} chunks from {len(all_results)} sources", "dim")

    # ── Step 5b: Quality filter ────────────────────────────────────
    _print("  🔍 Step 5b/10: Filtering low-quality chunks...", "dim")
    all_chunks_filtered = filter_quality_chunks(all_chunks)
    if len(all_chunks_filtered) < len(all_chunks):
        chunk_to_meta = {c: m for c, m in zip(all_chunks, all_metas)}
        all_metas_filtered = [chunk_to_meta.get(c, {}) for c in all_chunks_filtered]
    else:
        all_metas_filtered = all_metas
    _print(
        f"  🔍 Quality filter: {len(all_chunks)} → {len(all_chunks_filtered)} chunks "
        f"({len(all_chunks) - len(all_chunks_filtered)} boilerplate removed)",
        "dim"
    )

    # ── Step 6: Embed and store in RAG ─────────────────────────────
    _print("  🧮 Step 6/10: Embedding and indexing chunks...", "dim")
    added = rag_store.add_chunks(all_chunks_filtered, all_metas_filtered)
    _print(f"  ✅ Indexed {added} chunks in RAG store", "dim")

    # ── Step 7: ML Dynamic Top-K + Multi-query fusion retrieval ────
    dynamic_k = ml_decide_top_k(command, intent, rag_store.count())
    _print(
        f"  🤖 Step 7/10: ML TOP_K = {dynamic_k} "
        f"(intent={intent.get('type','?')}, chunks={rag_store.count()}) — "
        f"retrieving {max(5, dynamic_k // max(len(queries), 1))} per sub-query...",
        "dim"
    )
    fused_chunks = rag_store.retrieve_multi(
        queries,
        top_k_each=max(5, dynamic_k // max(len(queries), 1))
    )
    _print(f"  🔀 Fused {len(fused_chunks)} unique candidate chunks", "dim")

    # ── Step 7b: MMR deduplication ─────────────────────────────────
    _print(f"  🔁 Step 7b/10: MMR deduplication → target {dynamic_k} diverse chunks...", "dim")
    fused_chunks = mmr_rerank(command, fused_chunks, top_k=dynamic_k)

    # ── Step 8: LLM Reranker (Exa /answer) ────────────────────────
    _print(f"  🎯 Step 8/10: Exa reranking top {RERANK_CANDIDATES} → {dynamic_k}...", "dim")
    reranked = llm_rerank(command, fused_chunks[:RERANK_CANDIDATES], top_k=dynamic_k)

    # ── Step 9: Source diversity filter ───────────────────────────
    _print(f"  🌍 Step 9/10: Enforcing source diversity (min {MIN_DIVERSITY_SOURCES} sources)...", "dim")
    final_chunks = enforce_source_diversity(reranked, min_sources=MIN_DIVERSITY_SOURCES)
    _print(f"  📌 Final: {len(final_chunks)} chunks for synthesis", "dim")

    # ── Step 10: Exa /answer grounded synthesis ────────────────────
    _print("  🧠 Step 10/10: Exa /answer grounded synthesis (real-time, cited)...", "dim")
    report = synthesize_with_rag(command, final_chunks, intent=intent, search_snippets=raw_snippets)

    elapsed = time.time() - start_time
    unique_src = len({c.get("meta", {}).get("url", "") for c in final_chunks})
    exa_src_count = sum(1 for r in all_results if r.get("source", "").startswith("exa"))
    footer = (
        f"\n\n---\n"
        f"🔬 *VISHV Exa Ultra Research v6: {elapsed:.1f}s · "
        f"{len(all_results)} sources · {len(all_chunks_filtered)} chunks (filtered) · "
        f"{len(fused_chunks)} MMR-deduped → {len(final_chunks)} final ({unique_src} sources) · "
        f"{len(queries)} sub-queries · intent={intent.get('type','?')} · ML_k={dynamic_k} · "
        f"Exa={exa_src_count} neural results · LLM=Exa/answer*"
    )

    return report + footer


def _synthesize_from_snippets(command: str, snippets: List[Dict], intent: Optional[Dict] = None) -> str:
    """
    Fallback synthesis when full RAG pipeline fails.
    Uses Exa /answer with raw search snippets as context.
    """
    _print("  🧠 Fallback: synthesizing from search snippets via Exa...", "dim")
    if not snippets:
        return f"❌ Could not retrieve any information for: '{command}'"

    intent = intent or {}
    is_news = intent.get("type") == "latest_news" or intent.get("time_sensitive", False)

    context = "\n\n".join(
        f"[{i+1}] {r.get('title','')}"
        f"{' | 📅 ' + r.get('published_date','') if r.get('published_date') else ''}\n"
        f"{r.get('content','')[:600]}\nURL: {r.get('url','')}"
        for i, r in enumerate(snippets[:10])
    )

    news_extra = (
        f" You have LIVE web data retrieved right now ({CURRENT_DATE}). "
        "Use it directly. Never say you lack real-time access."
    ) if is_news else ""

    prompt = (
        f"You are VISHV, a research assistant. Today is {CURRENT_DATE}.{news_extra} "
        f"Answer this question directly and specifically using the provided web data. "
        f"Cite sources with [N]. Include dates when available.\n\n"
        f"Question: {command}\n\nWeb data:\n{context}\n\nAnswer the question directly and thoroughly:"
    )

    try:
        answer, citations = _exa_answer_with_citations(prompt)
        if not answer:
            raise ValueError("Empty answer")

        urls = "\n".join(
            f"  [{i+1}] {r.get('url','')} {('| ' + r.get('published_date','')) if r.get('published_date') else ''}"
            for i, r in enumerate(snippets[:10])
        )
        # Add Exa citations
        if citations:
            exa_urls = "\n".join(
                f"  [Exa-{i+1}] {c.get('title','')[:60]} — {c.get('url','')}"
                for i, c in enumerate(citations[:6])
            )
            return f"{answer}\n\n---\n**Sources (Retrieved):**\n{urls}\n\n**Sources (Exa Grounded):**\n{exa_urls}"
        return f"{answer}\n\n---\n**Sources:**\n{urls}"

    except Exception as e:
        lines = [f"## Results: {command}\n"]
        for r in snippets[:5]:
            lines.append(f"**{r.get('title','')}**\n{r.get('content','')[:300]}\n")
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════
# 8. SMART WEB ASSISTANT V2 — handles ALL queries, not just keywords
# ══════════════════════════════════════════════════════════════════
def smart_web_assistant_v2(command: str) -> Optional[str]:
    """
    Quick web lookup — handles ANY query, not just keyword-triggered ones.
    Uses Exa /answer for fast, grounded, cited answers.
    Falls back to full research_agent for complex queries.
    """
    if not command or len(command.strip()) < 3:
        return None

    cmd_lower = command.lower().strip()

    non_web_signals = [
        "open ", "launch ", "run ", "execute ", "create file", "write code",
        "make a ", "generate diagram", "screenshot", "shutdown", "restart",
    ]
    if any(cmd_lower.startswith(s) for s in non_web_signals):
        return None

    deep_research_signals = [
        "research", "analyze", "compare", "detailed", "comprehensive",
        "in-depth", "full report", "everything about", "explain in detail",
        "pros and cons", "vs ", " versus ", "difference between",
    ]
    needs_deep = any(s in cmd_lower for s in deep_research_signals)

    if needs_deep:
        return research_agent(command)

    # Quick lookup — Exa /answer for fast grounded answer
    _print(f"🌐 Quick Exa lookup: {command[:60]}", "cyan")

    search_query = enhance_research_prompt(command)

    if EXA_OK:
        try:
            answer, citations = _exa_answer_with_citations(
                f"Today is {CURRENT_DATE}. Answer this question directly and specifically: {search_query}"
            )
            if answer:
                urls = "\n".join(
                    f"  [{i+1}] {c.get('title','')[:60]} — {c.get('url','')}"
                    for i, c in enumerate(citations[:6])
                )
                return f"🌐 **{command}**\n\n{answer}\n\n**Sources (Exa AI):**\n{urls}"
        except Exception as e:
            _print(f"  [dim]Exa quick answer error: {e}[/dim]", "dim")

    # Fallback to search + snippet display
    results = _smart_search(search_query, max_results=6)
    if not results:
        results = _smart_search(command, max_results=6)
    if not results:
        return f"❌ No results found for: {command}"

    lines = [f"🌐 **Web Results for:** {command}\n"]
    for i, r in enumerate(results[:5], 1):
        lines.append(f"**{i}. {r.get('title','')}**\n{r.get('content','')[:300]}\n🔗 {r.get('url','')}\n")
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════
# 9. PROMPT ENHANCER — translate Hinglish + clarify queries via Exa
# ══════════════════════════════════════════════════════════════════
def enhance_research_prompt(user_input: str) -> str:
    """
    Translate Hinglish/Hindi → English and clarify the query via Exa /answer.
    Returns the original if already clear English.
    """
    if not EXA_OK:
        return user_input
    if not user_input or len(user_input.strip()) < 4:
        return user_input

    hindi_chars = set("अआइईउऊएऐओऔकखगघचछजझटठडढणतथदधनपफबभमयरलवशषसह")
    has_hindi_script = any(c in hindi_chars for c in user_input)

    hinglish_words = {
        "kya", "hai", "kaise", "kyun", "kab", "kahan", "kaun", "kitna",
        "batao", "bata", "samjhao", "likho", "banao", "karo", "chahiye",
        "mujhe", "mera", "meri", "hota", "hoti", "wala", "wali", "nahi",
        "aur", "ya", "ke", "ka", "ki", "ko", "se", "me", "par", "pe",
        "bhai", "yaar", "iska", "uska", "sab", "kuch", "bahut",
    }
    words_lower = set(user_input.lower().split())
    is_hinglish = has_hindi_script or len(words_lower & hinglish_words) >= 2

    if not is_hinglish:
        return user_input

    prompt = f"""Translate this Hinglish/Hindi query to clear, specific English for web search.

Rules:
- Translate accurately, preserving the exact intent
- Make it specific and searchable
- Return ONLY the English query — no explanation, no quotes

Hinglish query: {user_input}

English query:"""

    try:
        enhanced = _exa_answer_safe(prompt, fallback=user_input)
        enhanced = enhanced.strip().strip('"\'')
        if enhanced and 5 < len(enhanced) < len(user_input) * 6:
            _print(f"  🌐 Translated: '{user_input[:40]}' → '{enhanced[:60]}'", "dim")
            return enhanced
    except Exception:
        pass
    return user_input
