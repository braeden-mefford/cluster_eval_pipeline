from __future__ import annotations

import sys
from pathlib import Path

# Add parent directory to path to allow imports from root
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import polars as pl
import umap

from config import DEFAULT_SEED, DEFAULT_RUN_DIR
from utils.pipeline import get_base_parser, setup_run_env, Timer


def parse_args():
    ap = get_base_parser("Reduce embeddings with UMAP and write parquet.")
    ap.set_defaults(out=f"{DEFAULT_RUN_DIR}/umap_embeddings.parquet")

    ap.add_argument(
        "--inp",
        default=f"{DEFAULT_RUN_DIR}/embeddings.parquet",
        help="Input parquet with embedding column",
    )
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--n-components", type=int, default=5)
    ap.add_argument("--embedding-col", default="embedding")
    return ap.parse_args()


def embedding_matrix(df: pl.DataFrame, emb_col: str) -> np.ndarray:
    if emb_col not in df.columns:
        raise KeyError(f"Missing embedding column: {emb_col}")
    return np.vstack(df[emb_col].to_list())


def main() -> None:
    args = parse_args()
    setup_run_env(args)

    with Timer("02.5_umap_embeds"):
        print(f"[02.5_umap_embeds] reading embeddings from {args.inp}")
        df = pl.read_parquet(args.inp)
        X = embedding_matrix(df, args.embedding_col)

        print(
            f"[02.5_umap_embeds] reducing dimensions with UMAP (n_components={args.n_components})..."
        )
        reducer = umap.UMAP(
            n_components=args.n_components, random_state=args.seed, n_jobs=1
        )
        X_reduced = reducer.fit_transform(X)

        # Ensure the output column is consistent for downstream usage
        # We'll just overwrite 'embedding' or create a new one.
        # Overwriting 'embedding' allows 03 to work without changing default column name.
        # But maybe safer to call it 'umap_embedding' and update 03's call?
        # User asked to "move logic", implying 03 just does clustering on input.
        # I'll output as 'embedding' so 03 can consume it transparently if we point 03's input to this file.

        # Actually, let's keep the original dataframe context if possible?
        # usually we carry over metadata.
        # But UMAP output is just the vectors.
        # Let's replace the embedding column with the reduced one.

        # Convert numpy array to list of lists context for polars
        # X_reduced is (N, 5)

        reduced_series = pl.Series(args.embedding_col, X_reduced)
        df_out = df.with_columns(reduced_series)

        df_out.write_parquet(args.out)
        print(
            f"[02.5_umap_embeds] wrote umap embeddings n={args.n_components} seed={args.seed} -> {args.out}"
        )


if __name__ == "__main__":
    main()
