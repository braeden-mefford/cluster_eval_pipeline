import asyncio
from typing import Any, Dict, List, Optional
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
    TEXT_COL,
    MAX_PER_CLUSTER_SAMPLE,
    MIN_HEADLINE_CHARS,
    JUDGE1_MODEL,
    DEFAULT_SLEEP_S,
    DEFAULT_RUN_DIR,
    ENV_GROQ_KEY,
    ENV_OPENAI_KEY,
)
from utils.shared_llm import SHARED_GROQ_MODEL
from utils.prompts import JUDGE1_SYSTEM
from utils.pipeline import get_base_parser, setup_run_env, Timer
import os


class ClusterJudgeResult(BaseModel):
    topical_coherence: int
    sentiment_consistency: int
    asset_consistency: int
    cluster_label: str
    outlier_indices: List[int]


def parse_args():
    ap = get_base_parser("LLM Judge #1: evaluate cluster quality for a clustering run.")
    ap.set_defaults(out=f"{DEFAULT_RUN_DIR}/judge1.parquet")

    ap.add_argument("--inp", default=f"{DEFAULT_RUN_DIR}/clust_A.parquet")
    ap.add_argument("--text-col", default=TEXT_COL)
    ap.add_argument("--max-per-cluster", type=int, default=MAX_PER_CLUSTER_SAMPLE)
    ap.add_argument("--min-chars", type=int, default=MIN_HEADLINE_CHARS)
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
    # Deprecating specific sleep in loop for concurrency control, but keeping arg for compat if needed
    ap.add_argument(
        "--sleep",
        type=float,
        default=DEFAULT_SLEEP_S,
        help="Deprecated in favor of concurrency",
    )
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def build_prompt(headlines: List[str]) -> str:
    lines = [f"{i}. {h}" for i, h in enumerate(headlines)]
    return (
        "Here are the headlines in this cluster:\n\n"
        + "\n".join(lines)
        + "\n\nPlease analyze this cluster."
    )


def sample_headlines(
    df: pl.DataFrame, text_col: str, max_per_cluster: int, min_chars: int
) -> Dict[int, List[str]]:
    out: Dict[int, List[str]] = {}
    for (c,), g in df.group_by("cluster"):
        g2 = g.filter(
            pl.col(text_col).is_not_null()
            & (pl.col(text_col).str.len_chars() >= min_chars)
        )
        if g2.height == 0:
            continue
        g2 = g2.sample(n=min(max_per_cluster, g2.height), seed=42)
        out[int(c)] = g2[text_col].to_list()
    return out


def log_retry_attempt(retry_state):
    print(
        f"⚠ Rate limit or error hit. Waiting 60s before retry {retry_state.attempt_number}...",
        file=sys.stderr,
    )


@retry(wait=wait_fixed(60), stop=stop_after_attempt(5), before_sleep=log_retry_attempt)
async def run_with_retry(agent: Agent, prompt: str):
    return await agent.run(prompt)


async def process_cluster(
    sem: asyncio.Semaphore,
    agent: Agent,
    cid: int,
    headlines: List[str],
    idx: int,
    total: int,
) -> Optional[Dict[str, Any]]:
    async with sem:
        print(f"[Judge1] cluster {cid} ({idx}/{total}) ...")
        # try/except removed here because tenacity handles retries,
        # and we likely want it to eventually fail or we can wrap the whole thing if we want to skip after retries.
        # But for now let's keep the inner try/except for final failure handling if we want to skip bad clusters?
        # The user's request implies we just want to wait and retry on rate limits.
        # If we wrap individual calls with tenacity, it will retry. If it fails after 5 times, it raises RetryError.
        try:
            result = await run_with_retry(agent, build_prompt(headlines))
            data = result.output

            # Convert outlier indices to list of ints just in case
            outliers = data.outlier_indices

            return {
                "cluster": cid,
                "topical_coherence": data.topical_coherence,
                "sentiment_consistency": data.sentiment_consistency,
                "asset_consistency": data.asset_consistency,
                "cluster_label": data.cluster_label,
                "outlier_indices": json.dumps(outliers),
                "n_sampled": len(headlines),
            }
        except Exception as e:
            print(f"Error judging cluster {cid}: {e}")
            return None


async def main() -> None:
    args = parse_args()
    setup_run_env(args)

    with Timer("04_judge_clusters"):
        print(f"[04_judge_clusters] reading clusters from {args.inp}")

        if Path(args.out).exists() and not args.overwrite:
            print(f"[04_judge_clusters] skip (exists): {args.out}")
            return

        df = pl.read_parquet(args.inp)
        if "cluster" not in df.columns:
            raise KeyError("Input parquet missing 'cluster' column")

        samples = sample_headlines(
            df, args.text_col, args.max_per_cluster, args.min_chars
        )
        if not samples:
            raise RuntimeError(
                "No clusters had sampleable headlines. Check text column and filters."
            )

        # Determine model defaults
        if args.model is None:
            if args.provider == "groq":
                args.model = SHARED_GROQ_MODEL
            else:
                args.model = JUDGE1_MODEL

        # Configure Pydantic AI Model based on provider
        if args.provider == "groq":
            os.environ["GROQ_API_KEY"] = ENV_GROQ_KEY
            model = GroqModel(args.model)
        elif args.provider == "openai":
            # Handle OpenAI key similar to shared_llm.py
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
            model, output_type=ClusterJudgeResult, system_prompt=JUDGE1_SYSTEM
        )

        sem = asyncio.Semaphore(args.concurrency)
        total = len(samples)

        tasks = []
        for idx, (cid, headlines) in enumerate(samples.items(), start=1):
            tasks.append(process_cluster(sem, agent, cid, headlines, idx, total))

        results = await asyncio.gather(*tasks)
        records = [r for r in results if r is not None]

        if records:
            pl.DataFrame(records).sort("cluster").write_parquet(args.out)
            print(f"[04_judge_clusters] wrote -> {args.out}")
        else:
            print("[04_judge_clusters] No records produced.")


if __name__ == "__main__":
    asyncio.run(main())
