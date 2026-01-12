from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.cluster import KMeans

from config import DEFAULT_K, DEFAULT_SEED, DEFAULT_RUN_DIR
from utils import load_env, ensure_dir

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Cluster embeddings with KMeans and write parquet.")
    ap.add_argument("--inp", default=f"{DEFAULT_RUN_DIR}/embeddings.parquet", help="Input parquet with embedding column")
    ap.add_argument("--out", required=True, help="Output parquet path")
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--embedding-col", default="embedding")
    ap.add_argument("--dotenv", default=None)
    return ap.parse_args()

def embedding_matrix(df: pl.DataFrame, emb_col: str) -> np.ndarray:
    if emb_col not in df.columns:
        raise KeyError(f"Missing embedding column: {emb_col}")
    return np.vstack(df[emb_col].to_list())

def main() -> None:
    args = parse_args()
    load_env(args.dotenv)
    ensure_dir(str(Path(args.out).parent))

    df = pl.read_parquet(args.inp)
    X = embedding_matrix(df, args.embedding_col)

    km = KMeans(n_clusters=args.k, random_state=args.seed, n_init="auto")
    labels = km.fit_predict(X)

    df_out = df.with_columns(pl.Series("cluster", labels))
    df_out.write_parquet(args.out)
    print(f"[03_cluster_kmeans] wrote clusters k={args.k} seed={args.seed} -> {args.out}")

if __name__ == "__main__":
    main()
