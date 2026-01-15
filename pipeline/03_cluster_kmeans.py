from __future__ import annotations

import sys
from pathlib import Path

# Add parent directory to path to allow imports from root
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import polars as pl
from sklearn.cluster import KMeans

from config import DEFAULT_K, DEFAULT_SEED, DEFAULT_RUN_DIR
from utils.pipeline import get_base_parser, setup_run_env, Timer


def parse_args():
    ap = get_base_parser("Cluster embeddings with KMeans and write parquet.")
    ap.set_defaults(out=f"{DEFAULT_RUN_DIR}/clust_A.parquet")

    ap.add_argument(
        "--inp",
        default=f"{DEFAULT_RUN_DIR}/embeddings.parquet",
        help="Input parquet with embedding column",
    )
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--embedding-col", default="embedding")
    return ap.parse_args()


def embedding_matrix(df: pl.DataFrame, emb_col: str) -> np.ndarray:
    if emb_col not in df.columns:
        raise KeyError(f"Missing embedding column: {emb_col}")
    return np.vstack(df[emb_col].to_list())


def main() -> None:
    args = parse_args()
    setup_run_env(args)

    with Timer("03_cluster_kmeans"):
        print(f"[03_cluster_kmeans] reading embeddings from {args.inp}")
        df = pl.read_parquet(args.inp)
        X = embedding_matrix(df, args.embedding_col)

        km = KMeans(n_clusters=args.k, random_state=args.seed, n_init="auto")
        labels = km.fit_predict(X)

        df_out = df.with_columns(pl.Series("cluster", labels))
        df_out.write_parquet(args.out)
        print(
            f"[03_cluster_kmeans] wrote clusters k={args.k} seed={args.seed} -> {args.out}"
        )


if __name__ == "__main__":
    main()
