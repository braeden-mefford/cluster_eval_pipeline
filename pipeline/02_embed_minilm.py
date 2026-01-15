from __future__ import annotations

import sys
from pathlib import Path

# Add parent directory to path to allow imports from root
sys.path.append(str(Path(__file__).parent.parent))

from typing import List
import numpy as np
import polars as pl
import torch
from transformers import AutoModel, AutoTokenizer

from config import (
    ID_COL,
    TEXT_COL,
    EMB_MODEL_NAME,
    EMB_BATCH_SIZE,
    EMB_MAX_LENGTH,
    DEFAULT_RUN_DIR,
)
from utils.pipeline import get_base_parser, setup_run_env, Timer


def parse_args():
    ap = get_base_parser(
        "Embed headline text with MiniLM and write embeddings parquet."
    )
    ap.set_defaults(out=f"{DEFAULT_RUN_DIR}/embeddings.parquet")

    ap.add_argument(
        "--inp", default=f"{DEFAULT_RUN_DIR}/clean.parquet", help="Input parquet path"
    )
    ap.add_argument("--model", default=EMB_MODEL_NAME)
    ap.add_argument("--batch-size", type=int, default=EMB_BATCH_SIZE)
    ap.add_argument("--max-length", type=int, default=EMB_MAX_LENGTH)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


_tokenizer = None
_model = None


def load_model(model_name: str, device: str):
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(model_name)
        _model = AutoModel.from_pretrained(model_name).to(device)
        _model.eval()
    return _tokenizer, _model


@torch.no_grad()
def embed_texts(
    texts: List[str], model_name: str, device: str, batch_size: int, max_length: int
) -> np.ndarray:
    tok, mdl = load_model(model_name, device)
    chunks = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(
            batch,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=max_length,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = mdl(**enc)
        vec = out.last_hidden_state.mean(dim=1).detach().cpu().numpy().astype("float32")
        chunks.append(vec)
    if not chunks:
        return np.zeros((0, mdl.config.hidden_size), dtype="float32")
    return np.vstack(chunks)


def main() -> None:
    args = parse_args()
    setup_run_env(args)

    with Timer("02_embed_minilm"):
        print("starting to embed texts")
        df = pl.read_parquet(args.inp)
        if TEXT_COL not in df.columns or ID_COL not in df.columns:
            raise KeyError(f"Input parquet must include {ID_COL} and {TEXT_COL}")

        texts = df[TEXT_COL].to_list()
        X = embed_texts(
            texts, args.model, args.device, args.batch_size, args.max_length
        )

        df_out = df.with_columns(pl.Series("embedding", [row for row in X]))
        df_out.write_parquet(args.out)
        print(
            f"[02_embed_minilm] wrote embeddings n={df_out.height} dim={X.shape[1] if X.size else 'NA'} -> {args.out}"
        )


if __name__ == "__main__":
    main()
