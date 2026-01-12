from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from api_client import fetch_articles
from config import (
    ID_COL, TEXT_COL, DATE_COL, TICKER_COL, SOURCE_COL,
    SUPABASE_BASE_URL, SUPABASE_ROUTE, ENV_SUPABASE_KEY, DEFAULT_RUN_DIR
)
from utils import load_env, ensure_dir

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fetch articles from API and write clean parquet.")
    ap.add_argument("--out", default=f"{DEFAULT_RUN_DIR}/clean.parquet", help="Output parquet path")
    ap.add_argument("--dotenv", default=None, help="Optional path to .env")
    ap.add_argument("--base-url", default=SUPABASE_BASE_URL)
    ap.add_argument("--route", default=SUPABASE_ROUTE)
    ap.add_argument("--api-key-env", default=ENV_SUPABASE_KEY)
    ap.add_argument("--select", default=f"{ID_COL},{TEXT_COL},{DATE_COL},{TICKER_COL},{SOURCE_COL}",
                    help="PostgREST select=... parameter")
    ap.add_argument("--tickers", nargs="*", default=None, help="Filter tickers (space separated)")
    ap.add_argument("--sources", nargs="*", default=None, help="Filter sources (space separated)")
    ap.add_argument("--date-gte", default=None, help="ISO timestamp lower bound, e.g. 2025-11-03T18:10:04+00")
    ap.add_argument("--max-rows", type=int, default=None, help="Optional cap on total rows")
    ap.add_argument("--page-size", type=int, default=5000)
    ap.add_argument("--text-min-len", type=int, default=1, help="Drop rows with shorter text")
    return ap.parse_args()

def main() -> None:
    args = parse_args()
    load_env(args.dotenv)
    ensure_dir(str(Path(args.out).parent))

    rows = fetch_articles(
        base_url=args.base_url,
        route=args.route,
        api_key_env=args.api_key_env,
        select=args.select,
        which_tickers=args.tickers,
        which_sources=args.sources,
        date_gte_iso=args.date_gte,
        page_size=args.page_size,
        max_rows=args.max_rows,
        ticker_col=TICKER_COL,
        source_col=SOURCE_COL,
        date_col=DATE_COL,
    )

    df = pl.DataFrame(rows) if rows else pl.DataFrame(schema={ID_COL: pl.Utf8, TEXT_COL: pl.Utf8})

    if ID_COL not in df.columns or TEXT_COL not in df.columns:
        raise KeyError(f"API response missing required columns: {ID_COL}, {TEXT_COL}")

    df = (
        df.with_columns([
            pl.col(ID_COL).cast(pl.Utf8),
            pl.col(TEXT_COL).fill_null("").cast(pl.Utf8),
        ])
        .unique(subset=[ID_COL])
        .filter(pl.col(TEXT_COL).str.len_chars() >= args.text_min_len)
    )

    df.write_parquet(args.out)
    print(f"[01_clean_articles] wrote {df.height} rows -> {args.out}")

if __name__ == "__main__":
    main()
