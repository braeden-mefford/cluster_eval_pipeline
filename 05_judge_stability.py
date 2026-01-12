from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import polars as pl
from openai import OpenAI

from config import ID_COL, TEXT_COL, MAX_PER_CLUSTER_SAMPLE, MIN_HEADLINE_CHARS, JUDGE2_MODEL, DEFAULT_SLEEP_S, DEFAULT_RUN_DIR
from prompts import JUDGE2_SYSTEM
from utils import load_env, ensure_dir

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="LLM Judge #2: evaluate cross-run cluster stability.")
    ap.add_argument("--a", default=f"{DEFAULT_RUN_DIR}/clust_A.parquet")
    ap.add_argument("--b", default=f"{DEFAULT_RUN_DIR}/clust_B.parquet")
    ap.add_argument("--out", default=f"{DEFAULT_RUN_DIR}/judge2.parquet")
    ap.add_argument("--id-col", default=ID_COL)
    ap.add_argument("--text-col", default=TEXT_COL)
    ap.add_argument("--max-per-cluster", type=int, default=MAX_PER_CLUSTER_SAMPLE)
    ap.add_argument("--min-chars", type=int, default=MIN_HEADLINE_CHARS)
    ap.add_argument("--min-overlap", type=int, default=5)
    ap.add_argument("--model", default=JUDGE2_MODEL)
    ap.add_argument("--sleep", type=float, default=DEFAULT_SLEEP_S)
    ap.add_argument("--dotenv", default=None)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()

def parse_json(content: str) -> Dict[str, Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{"); end = content.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(content[start:end+1])
        raise

def overlap_table(dfA: pl.DataFrame, dfB: pl.DataFrame, id_col: str) -> pl.DataFrame:
    A = dfA.select([id_col, "cluster"]).rename({"cluster":"cluster_A"}).drop_nulls(id_col)
    B = dfB.select([id_col, "cluster"]).rename({"cluster":"cluster_B"}).drop_nulls(id_col)
    return (A.join(B, on=id_col, how="inner")
              .group_by(["cluster_A","cluster_B"])
              .agg(pl.len().alias("overlap_count"))
              .sort("overlap_count", descending=True))

def best_match_pairs(overlap: pl.DataFrame, min_overlap: int) -> List[Tuple[int,int,int]]:
    seenA, seenB = set(), set()
    pairs: List[Tuple[int,int,int]] = []
    for row in overlap.iter_rows(named=True):
        a = int(row["cluster_A"]); b = int(row["cluster_B"]); n = int(row["overlap_count"])
        if n < min_overlap:
            continue
        if a in seenA or b in seenB:
            continue
        seenA.add(a); seenB.add(b)
        pairs.append((a,b,n))
    return pairs

def sample_cluster(df: pl.DataFrame, cluster_id: int, text_col: str, max_n: int, min_chars: int) -> List[str]:
    g = df.filter(pl.col("cluster") == cluster_id)
    g = g.filter(pl.col(text_col).is_not_null() & (pl.col(text_col).str.len_chars() >= min_chars))
    if g.height == 0:
        return []
    g = g.sample(n=min(max_n, g.height), seed=42)
    return g[text_col].to_list()

def build_pair_prompt(headlines_a: List[str], headlines_b: List[str], max_lines: int = 15) -> str:
    def fmt(hs: List[str], name: str) -> str:
        lines = [f"{i}. {h}" for i, h in enumerate(hs[:max_lines])]
        return f"CLUSTER {name}:\n" + "\n".join(lines) + "\n"
    return "We have two clusters of financial news headlines.\n\n" + fmt(headlines_a, "A") + "\n" + fmt(headlines_b, "B") + "\nPlease compare CLUSTER A and CLUSTER B and respond with JSON as specified."

def main() -> None:
    args = parse_args()
    load_env(args.dotenv)
    ensure_dir(str(Path(args.out).parent))

    if Path(args.out).exists() and not args.overwrite:
        print(f"[05_judge_stability] skip (exists): {args.out}")
        return

    dfA = pl.read_parquet(args.a)
    dfB = pl.read_parquet(args.b)

    overlap = overlap_table(dfA, dfB, args.id_col)
    pairs = best_match_pairs(overlap, args.min_overlap)
    print(f"[05_judge_stability] evaluating {len(pairs)} pairs (min_overlap={args.min_overlap})")

    client = OpenAI()
    records = []
    total = len(pairs)

    for i, (cA, cB, n_overlap) in enumerate(pairs, start=1):
        ha = sample_cluster(dfA, cA, args.text_col, args.max_per_cluster, args.min_chars)
        hb = sample_cluster(dfB, cB, args.text_col, args.max_per_cluster, args.min_chars)
        if not ha or not hb:
            continue

        print(f"[Judge2] A={cA} vs B={cB} overlap={n_overlap} ({i}/{total})")
        resp = client.chat.completions.create(
            model=args.model,
            messages=[
                {"role":"system","content":JUDGE2_SYSTEM},
                {"role":"user","content":build_pair_prompt(ha,hb)},
            ],
            temperature=0.2,
        )
        content = resp.choices[0].message.content or ""
        data = parse_json(content)

        records.append({
            "cluster_A": cA,
            "cluster_B": cB,
            "overlap_count": n_overlap,
            "topic_alignment": data.get("topic_alignment"),
            "sentiment_alignment": data.get("sentiment_alignment"),
            "asset_alignment": data.get("asset_alignment"),
            "relationship_label": data.get("relationship_label",""),
            "n_sampled_A": len(ha),
            "n_sampled_B": len(hb),
        })

        if args.sleep and i < total:
            time.sleep(args.sleep)

    pl.DataFrame(records).sort("cluster_A").write_parquet(args.out)
    print(f"[05_judge_stability] wrote -> {args.out}")

if __name__ == "__main__":
    main()
