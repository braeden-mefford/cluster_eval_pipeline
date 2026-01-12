from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import polars as pl
from openai import OpenAI

from config import TEXT_COL, MAX_PER_CLUSTER_SAMPLE, MIN_HEADLINE_CHARS, JUDGE1_MODEL, DEFAULT_SLEEP_S, DEFAULT_RUN_DIR
from prompts import JUDGE1_SYSTEM
from utils import load_env, ensure_dir

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="LLM Judge #1: evaluate cluster quality for a clustering run.")
    ap.add_argument("--inp", default=f"{DEFAULT_RUN_DIR}/clust_A.parquet")
    ap.add_argument("--out", default=f"{DEFAULT_RUN_DIR}/judge1.parquet")
    ap.add_argument("--text-col", default=TEXT_COL)
    ap.add_argument("--max-per-cluster", type=int, default=MAX_PER_CLUSTER_SAMPLE)
    ap.add_argument("--min-chars", type=int, default=MIN_HEADLINE_CHARS)
    ap.add_argument("--model", default=JUDGE1_MODEL)
    ap.add_argument("--sleep", type=float, default=DEFAULT_SLEEP_S)
    ap.add_argument("--dotenv", default=None)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()

def build_prompt(headlines: List[str]) -> str:
    lines = [f"{i}. {h}" for i, h in enumerate(headlines)]
    return "Here are the headlines in this cluster:\n\n" + "\n".join(lines) + "\n\nPlease analyze this cluster and respond with JSON as specified."

def parse_json(content: str) -> Dict[str, Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{"); end = content.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(content[start:end+1])
        raise

def sample_headlines(df: pl.DataFrame, text_col: str, max_per_cluster: int, min_chars: int) -> Dict[int, List[str]]:
    out: Dict[int, List[str]] = {}
    for c, g in df.group_by("cluster"):
        g2 = g.filter(pl.col(text_col).is_not_null() & (pl.col(text_col).str.len_chars() >= min_chars))
        if g2.height == 0:
            continue
        g2 = g2.sample(n=min(max_per_cluster, g2.height), seed=42)
        out[int(c)] = g2[text_col].to_list()
    return out

def main() -> None:
    args = parse_args()
    load_env(args.dotenv)
    ensure_dir(str(Path(args.out).parent))

    if Path(args.out).exists() and not args.overwrite:
        print(f"[04_judge_clusters] skip (exists): {args.out}")
        return

    df = pl.read_parquet(args.inp)
    if "cluster" not in df.columns:
        raise KeyError("Input parquet missing 'cluster' column")

    samples = sample_headlines(df, args.text_col, args.max_per_cluster, args.min_chars)
    if not samples:
        raise RuntimeError("No clusters had sampleable headlines. Check text column and filters.")

    client = OpenAI()
    records = []

    total = len(samples)
    for idx, (cid, headlines) in enumerate(samples.items(), start=1):
        print(f"[Judge1] cluster {cid} ({idx}/{total})")
        resp = client.chat.completions.create(
            model=args.model,
            messages=[
                {"role": "system", "content": JUDGE1_SYSTEM},
                {"role": "user", "content": build_prompt(headlines)},
            ],
            temperature=0.2,
        )
        content = resp.choices[0].message.content or ""
        data = parse_json(content)

        records.append({
            "cluster": cid,
            "topical_coherence": data.get("topical_coherence"),
            "sentiment_consistency": data.get("sentiment_consistency"),
            "asset_consistency": data.get("asset_consistency"),
            "cluster_label": data.get("cluster_label", ""),
            "outlier_indices": json.dumps(data.get("outlier_indices", [])),
            "n_sampled": len(headlines),
        })

        if args.sleep and idx < total:
            time.sleep(args.sleep)

    pl.DataFrame(records).sort("cluster").write_parquet(args.out)
    print(f"[04_judge_clusters] wrote -> {args.out}")

if __name__ == "__main__":
    main()
