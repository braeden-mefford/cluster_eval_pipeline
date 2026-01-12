from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import requests

from config import SUPABASE_BASE_URL, SUPABASE_ROUTE, ENV_SUPABASE_KEY

def _supabase_headers(api_key: str) -> Dict[str, str]:
    return {
        "apikey": api_key,
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }

def _get_page(
    url: str,
    headers: Dict[str, str],
    params: Dict[str, str],
    start: int,
    end: int,
    timeout_s: int = 60,
) -> List[Dict[str, Any]]:
    h = dict(headers)
    h["Range"] = f"{start}-{end}"
    r = requests.get(url, headers=h, params=params, timeout=timeout_s)
    r.raise_for_status()
    return r.json()

def fetch_articles(
    *,
    base_url: str = SUPABASE_BASE_URL,
    route: str = SUPABASE_ROUTE,
    api_key_env: str = ENV_SUPABASE_KEY,
    select: str = "*",
    which_tickers: Optional[List[str]] = None,
    which_sources: Optional[List[str]] = None,
    date_gte_iso: Optional[str] = None,
    ticker_col: str = "ticker",
    source_col: str = "source",
    date_col: str = "created_at",
    page_size: int = 5000,
    max_rows: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Fetch rows from Supabase/PostgREST with paging via Range headers."""
    api_key = os.getenv(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key. Set env var {api_key_env} before running.")

    url = f"{base_url}{route}"
    headers = _supabase_headers(api_key)

    params: Dict[str, str] = {"select": select}

    # PostgREST filter syntax
    if which_tickers:
        params[ticker_col] = "in.(" + ",".join(which_tickers) + ")"
    if which_sources:
        params[source_col] = "in.(" + ",".join(which_sources) + ")"
    if date_gte_iso:
        params[date_col] = f"gte.{date_gte_iso}"

    results: List[Dict[str, Any]] = []
    start = 0

    while True:
        end = start + page_size - 1
        page = _get_page(url, headers, params, start=start, end=end)

        if not page:
            break

        results.extend(page)

        if max_rows is not None and len(results) >= max_rows:
            return results[:max_rows]

        if len(page) < page_size:
            break

        start += page_size

    return results
