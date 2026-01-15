import asyncio
from typing import Any, Dict, List, Tuple, Optional
import sys
from pathlib import Path

# Add parent directory to path to allow imports from root
sys.path.append(str(Path(__file__).parent.parent))

import json
import time

import polars as pl
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.groq import GroqModel
from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_fixed, before_sleep_log

from config import (
    ID_COL,
    TEXT_COL,
    MAX_PER_CLUSTER_SAMPLE,
    MIN_HEADLINE_CHARS,
    JUDGE2_MODEL,
    DEFAULT_SLEEP_S,
    DEFAULT_RUN_DIR,
    ENV_GROQ_KEY,
    ENV_OPENAI_KEY,
)
from utils.shared_llm import SHARED_GROQ_MODEL
from utils.prompts import JUDGE2_SYSTEM
from utils.pipeline import get_base_parser, setup_run_env, Timer
import os


class StabilityJudgeResult(BaseModel):
    topic_alignment: int
    sentiment_alignment: int
    asset_alignment: int
    relationship_label: str


def parse_args():
    ap = get_base_parser("LLM Judge #2: evaluate cross-run cluster stability.")
    ap.set_defaults(out=f"{DEFAULT_RUN_DIR}/judge2.parquet")

    ap.add_argument("--a", default=f"{DEFAULT_RUN_DIR}/clust_A.parquet")
    ap.add_argument("--b", default=f"{DEFAULT_RUN_DIR}/clust_B.parquet")
    ap.add_argument("--id-col", default=ID_COL)
    ap.add_argument("--text-col", default=TEXT_COL)
    ap.add_argument("--max-per-cluster", type=int, default=MAX_PER_CLUSTER_SAMPLE)
    ap.add_argument("--min-chars", type=int, default=MIN_HEADLINE_CHARS)
    ap.add_argument("--min-overlap", type=int, default=5)
    ap.add_argument(
        "--provider",
        default="groq",
        choices=["groq", "openai"],
        help="LLM provider (default: groq)",
    )
    ap.add_argument(
        "--model", default=None, help="Model name (default depends on provider)"
    )
    ap.add_argument(
        "--concurrency", type=int, default=5, help="Max concurrent LLM calls"
    )
    ap.add_argument(
        "--sleep",
        type=float,
        default=DEFAULT_SLEEP_S,
        help="Deprecated in favor of concurrency",
    )
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def overlap_table(dfA: pl.DataFrame, dfB: pl.DataFrame, id_col: str) -> pl.DataFrame:
    A = (
        dfA.select([id_col, "cluster"])
        .rename({"cluster": "cluster_A"})
        .drop_nulls(id_col)
    )
    B = (
        dfB.select([id_col, "cluster"])
        .rename({"cluster": "cluster_B"})
        .drop_nulls(id_col)
    )
    return (
        A.join(B, on=id_col, how="inner")
        .group_by(["cluster_A", "cluster_B"])
        .agg(pl.len().alias("overlap_count"))
        .sort("overlap_count", descending=True)
    )


def best_match_pairs(
    overlap: pl.DataFrame, min_overlap: int
) -> List[Tuple[int, int, int]]:
    seenA, seenB = set(), set()
    pairs: List[Tuple[int, int, int]] = []
    for row in overlap.iter_rows(named=True):
        a = int(row["cluster_A"])
        b = int(row["cluster_B"])
        n = int(row["overlap_count"])
        if n < min_overlap:
            continue
        if a in seenA or b in seenB:
            continue
        seenA.add(a)
        seenB.add(b)
        pairs.append((a, b, n))
    return pairs


def sample_cluster(
    df: pl.DataFrame, cluster_id: int, text_col: str, max_n: int, min_chars: int
) -> List[str]:
    g = df.filter(pl.col("cluster") == cluster_id)
    g = g.filter(
        pl.col(text_col).is_not_null() & (pl.col(text_col).str.len_chars() >= min_chars)
    )
    if g.height == 0:
        return []
    g = g.sample(n=min(max_n, g.height), seed=42)
    return g[text_col].to_list()


def build_pair_prompt(
    headlines_a: List[str], headlines_b: List[str], max_lines: int = 15
) -> str:
    def fmt(hs: List[str], name: str) -> str:
        lines = [f"{i}. {h}" for i, h in enumerate(hs[:max_lines])]
        return f"CLUSTER {name}:\n" + "\n".join(lines) + "\n"

    return (
        "We have two clusters of financial news headlines.\n\n"
        + fmt(headlines_a, "A")
        + "\n"
        + fmt(headlines_b, "B")
        + "\nPlease compare CLUSTER A and CLUSTER B."
    )


def log_retry_attempt(retry_state):
    print(
        f"⚠ Rate limit or error hit. Waiting 60s before retry {retry_state.attempt_number}...",
        file=sys.stderr,
    )


@retry(wait=wait_fixed(60), stop=stop_after_attempt(5), before_sleep=log_retry_attempt)
async def run_with_retry(agent: Agent, prompt: str):
    return await agent.run(prompt)


async def process_pair(
    sem: asyncio.Semaphore,
    agent: Agent,
    cA: int,
    cB: int,
    n_overlap: int,
    ha: List[str],
    hb: List[str],
    i: int,
    total: int,
) -> Optional[Dict[str, Any]]:
    async with sem:
        print(f"[Judge2] A={cA} vs B={cB} overlap={n_overlap} ({i}/{total}) ...")
        # try/except kept for final failure handling (e.g. after retries exhausted)
        try:
            result = await run_with_retry(agent, build_pair_prompt(ha, hb))
            data = result.output
            return {
                "cluster_A": cA,
                "cluster_B": cB,
                "overlap_count": n_overlap,
                "topic_alignment": data.topic_alignment,
                "sentiment_alignment": data.sentiment_alignment,
                "asset_alignment": data.asset_alignment,
                "relationship_label": data.relationship_label,
                "n_sampled_A": len(ha),
                "n_sampled_B": len(hb),
            }
        except Exception as e:
            print(f"Error judging stability A={cA}, B={cB}: {e}")
            return None


async def main() -> None:
    args = parse_args()
    setup_run_env(args)

    with Timer("05_judge_stability"):
        if Path(args.out).exists() and not args.overwrite:
            print(f"[05_judge_stability] skip (exists): {args.out}")
            return

        dfA = pl.read_parquet(args.a)
        dfB = pl.read_parquet(args.b)

        overlap = overlap_table(dfA, dfB, args.id_col)
        pairs = best_match_pairs(overlap, args.min_overlap)
        print(
            f"[05_judge_stability] evaluating {len(pairs)} pairs (min_overlap={args.min_overlap})"
        )

        # Determine model defaults
        if args.model is None:
            if args.provider == "groq":
                args.model = SHARED_GROQ_MODEL
            else:
                args.model = JUDGE2_MODEL

        # Configure Pydantic AI Model
        if args.provider == "groq":
            os.environ["GROQ_API_KEY"] = ENV_GROQ_KEY
            model = GroqModel(args.model)
        elif args.provider == "openai":
            config_key = ENV_OPENAI_KEY
            api_key = config_key
            if not (config_key.startswith("sk-") or config_key.startswith("ey")):
                key_from_env = os.getenv(config_key)
                if key_from_env:
                    api_key = key_from_env

            client = AsyncOpenAI(api_key=api_key)
            model = OpenAIChatModel(args.model, provider=client)
        else:
            raise ValueError(f"Unknown provider: {args.provider}")

        agent = Agent(
            model, output_type=StabilityJudgeResult, system_prompt=JUDGE2_SYSTEM
        )

        sem = asyncio.Semaphore(args.concurrency)
        total = len(pairs)

        tasks = []

        for i, (cA, cB, n_overlap) in enumerate(pairs, start=1):
            ha = sample_cluster(
                dfA, cA, args.text_col, args.max_per_cluster, args.min_chars
            )
            hb = sample_cluster(
                dfB, cB, args.text_col, args.max_per_cluster, args.min_chars
            )
            if not ha or not hb:
                continue

            tasks.append(process_pair(sem, agent, cA, cB, n_overlap, ha, hb, i, total))

        results = await asyncio.gather(*tasks)
        records = [r for r in results if r is not None]

        if records:
            pl.DataFrame(records).sort("cluster_A").write_parquet(args.out)
            print(f"[05_judge_stability] wrote -> {args.out}")
        else:
            print("[05_judge_stability] No records produced.")


if __name__ == "__main__":
    asyncio.run(main())
