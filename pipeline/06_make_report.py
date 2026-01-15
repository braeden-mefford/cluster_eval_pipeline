#!/usr/bin/env python3
"""
06_make_report.py

Engineering-style dashboard report generator.

Inputs (Parquet):
- judge1.parquet: per-cluster quality scores (Judge #1) for Run A
- judge2.parquet: per-pair stability scores (Judge #2) aligning Run A clusters to Run B clusters
- clust_A.parquet (optional): Run A clustered articles with text column (for example headlines)
- clust_B.parquet (optional): Run B clustered articles with text column (for example headlines)

Output:
- report.md (Markdown)

Usage:
python 06_make_report.py \\
  --judge1 runs/run1/judge1.parquet \\
  --judge2 runs/run1/judge2.parquet \\
  --clust-a runs/run1/clust_A.parquet \\
  --clust-b runs/run1/clust_B.parquet \\
  --out runs/run1/report.md
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add parent directory to path to allow imports from root
sys.path.append(str(Path(__file__).parent.parent))

import math
import textwrap
from typing import Dict, List, Optional

import polars as pl

from utils.pipeline import get_base_parser, setup_run_env, Timer
from config import DEFAULT_RUN_DIR, TEXT_COL


def parse_args():
    ap = get_base_parser("Generate an engineering-style Markdown dashboard report.")
    ap.set_defaults(out=f"{DEFAULT_RUN_DIR}/report.md")

    ap.add_argument(
        "--judge1",
        default=f"{DEFAULT_RUN_DIR}/judge1.parquet",
        help="Judge #1 output parquet",
    )
    ap.add_argument(
        "--judge2",
        default=f"{DEFAULT_RUN_DIR}/judge2.parquet",
        help="Judge #2 output parquet",
    )
    ap.add_argument(
        "--clust-a",
        default=f"{DEFAULT_RUN_DIR}/clust_A.parquet",
        help="Run A clustered parquet (optional)",
    )
    ap.add_argument(
        "--clust-b",
        default=f"{DEFAULT_RUN_DIR}/clust_B.parquet",
        help="Run B clustered parquet (optional)",
    )
    ap.add_argument("--run-a-name", default="Run A", help="Display name for Run A")
    ap.add_argument("--run-b-name", default="Run B", help="Display name for Run B")
    ap.add_argument(
        "--text-col",
        default=TEXT_COL,
        help="Headline/text column name in clust parquet",
    )
    ap.add_argument(
        "--examples-per-cluster",
        type=int,
        default=5,
        help="Example headlines to show per cluster",
    )
    ap.add_argument(
        "--top-n", type=int, default=5, help="How many best/worst clusters to list"
    )
    ap.add_argument(
        "--good-threshold",
        type=float,
        default=4.0,
        help="Score threshold considered 'good'",
    )
    ap.add_argument(
        "--warn-threshold",
        type=float,
        default=3.0,
        help="Score threshold considered 'warning'",
    )
    return ap.parse_args()


def fmt(x: Optional[float], nd: int = 2) -> str:
    if x is None:
        return "-"
    if isinstance(x, float) and math.isnan(x):
        return "-"
    return f"{float(x):.{nd}f}"


def read_parquet_if_exists(path: str) -> pl.DataFrame:
    p = Path(path)
    if not p.exists():
        return pl.DataFrame()
    return pl.read_parquet(str(p))


def stats(df: pl.DataFrame, col: str) -> Dict[str, float]:
    if df.height == 0 or col not in df.columns:
        return {"mean": math.nan, "median": math.nan, "min": math.nan, "max": math.nan}
    s = df.select(
        pl.col(col).cast(pl.Float64).mean().alias("mean"),
        pl.col(col).cast(pl.Float64).median().alias("median"),
        pl.col(col).cast(pl.Float64).min().alias("min"),
        pl.col(col).cast(pl.Float64).max().alias("max"),
    ).to_dicts()[0]
    return {k: (float(v) if v is not None else math.nan) for k, v in s.items()}


def pct(condition_count: int, total: int) -> float:
    if total <= 0:
        return math.nan
    return 100.0 * condition_count / total


def cluster_examples(
    clust_df: pl.DataFrame, cluster_id: int, text_col: str, n: int
) -> List[str]:
    if (
        clust_df.height == 0
        or "cluster" not in clust_df.columns
        or text_col not in clust_df.columns
    ):
        return []
    g = clust_df.filter(pl.col("cluster") == cluster_id).select(text_col)
    if g.height == 0:
        return []
    g = g.sample(n=min(n, g.height), seed=42)
    return [x for x in g[text_col].to_list() if x is not None]


def severity(score: Optional[float], good: float, warn: float) -> str:
    if score is None or (isinstance(score, float) and math.isnan(score)):
        return "n/a"
    s = float(score)
    if s >= good:
        return "good"
    if s >= warn:
        return "warn"
    return "bad"


def safe_int(x) -> Optional[int]:
    try:
        return int(x)
    except Exception:
        return None


def main() -> None:
    args = parse_args()
    setup_run_env(args)

    with Timer("06_make_report"):
        j1 = read_parquet_if_exists(args.judge1)
        j2 = read_parquet_if_exists(args.judge2)
        clust_a = read_parquet_if_exists(args.clust_a)
        clust_b = read_parquet_if_exists(args.clust_b)

        lines: List[str] = []

        # Header
        lines.append("# Cluster Evaluation Dashboard\n")
        lines.append(f"**Run A:** {args.run_a_name}  ")
        lines.append(f"**Run B:** {args.run_b_name}  ")
        lines.append(
            f"**Artifacts:** `{Path(args.judge1).name}`, `{Path(args.judge2).name}`\n"
        )

        # Pipeline health
        lines.append("## 0. Pipeline Health\n")
        lines.append("| Item | Status | Details |")
        lines.append("|------|--------|---------|")
        lines.append(
            f"| Judge #1 file | {'OK' if j1.height > 0 else 'MISSING/EMPTY'} | rows={j1.height} |"
        )
        lines.append(
            f"| Judge #2 file | {'OK' if j2.height > 0 else 'MISSING/EMPTY'} | rows={j2.height} |"
        )
        lines.append(
            f"| Cluster A file | {'OK' if clust_a.height > 0 else 'MISSING/EMPTY'} | rows={clust_a.height} |"
        )
        lines.append(
            f"| Cluster B file | {'OK' if clust_b.height > 0 else 'MISSING/EMPTY'} | rows={clust_b.height} |\n"
        )

        # Key metrics
        lines.append("## 1. Key Metrics (Averages)\n")
        lines.append("| Metric | Run A Quality (Judge #1) | A↔B Stability (Judge #2) |")
        lines.append(
            "|--------|--------------------------|---------------------------|"
        )

        t1 = stats(j1, "topical_coherence")["mean"]
        s1 = stats(j1, "sentiment_consistency")["mean"]
        a1 = stats(j1, "asset_consistency")["mean"]

        t2 = stats(j2, "topic_alignment")["mean"]
        s2 = stats(j2, "sentiment_alignment")["mean"]
        a2 = stats(j2, "asset_alignment")["mean"]

        lines.append(f"| Topic | {fmt(t1)} | {fmt(t2)} |")
        lines.append(f"| Sentiment | {fmt(s1)} | {fmt(s2)} |")
        lines.append(f"| Asset | {fmt(a1)} | {fmt(a2)} |\n")

        # Distributions
        lines.append("## 2. Distributions & Thresholds\n")
        lines.append(
            f"Thresholds: **good ≥ {args.good_threshold}**, **warn ≥ {args.warn_threshold}**, **bad < {args.warn_threshold}**.\n"
        )

        def dist_block(df: pl.DataFrame, label: str, col: str) -> str:
            st = stats(df, col)
            return f"- {label}: mean {fmt(st['mean'])}, median {fmt(st['median'])}, range {fmt(st['min'])}–{fmt(st['max'])}"

        if j1.height > 0:
            n = j1.height
            good_topic = int(
                j1.select(
                    (
                        pl.col("topical_coherence").cast(pl.Float64)
                        >= args.good_threshold
                    ).sum()
                ).item()
                or 0
            )
            good_sent = int(
                j1.select(
                    (
                        pl.col("sentiment_consistency").cast(pl.Float64)
                        >= args.good_threshold
                    ).sum()
                ).item()
                or 0
            )
            good_asset = int(
                j1.select(
                    (
                        pl.col("asset_consistency").cast(pl.Float64)
                        >= args.good_threshold
                    ).sum()
                ).item()
                or 0
            )

            lines.append("### Judge #1 (Run A Cluster Quality)\n")
            lines.append(dist_block(j1, "Topical coherence", "topical_coherence"))
            lines.append(
                dist_block(j1, "Sentiment consistency", "sentiment_consistency")
            )
            lines.append(dist_block(j1, "Asset consistency", "asset_consistency"))
            lines.append("")
            lines.append(
                f"- % clusters with topic ≥ {args.good_threshold}: {fmt(pct(good_topic, n), 1)}%"
            )
            lines.append(
                f"- % clusters with sentiment ≥ {args.good_threshold}: {fmt(pct(good_sent, n), 1)}%"
            )
            lines.append(
                f"- % clusters with asset ≥ {args.good_threshold}: {fmt(pct(good_asset, n), 1)}%\n"
            )
        else:
            lines.append("_Judge #1 data missing; cannot compute distributions._\n")

        if j2.height > 0:
            lines.append("### Judge #2 (Cross-run Stability)\n")
            lines.append(dist_block(j2, "Topic alignment", "topic_alignment"))
            lines.append(dist_block(j2, "Sentiment alignment", "sentiment_alignment"))
            lines.append(dist_block(j2, "Asset alignment", "asset_alignment"))
            lines.append("")
        else:
            lines.append("_Judge #2 data missing; stability section omitted._\n")

        # Top/bottom clusters
        if j1.height > 0:
            lines.append("## 3. Top / Bottom Clusters (Run A)\n")
            j1_rank = j1.with_columns(
                [
                    pl.col("topical_coherence").cast(pl.Float64).alias("t"),
                    pl.col("sentiment_consistency").cast(pl.Float64).alias("s"),
                    pl.col("asset_consistency").cast(pl.Float64).alias("a"),
                ]
            ).with_columns((pl.col("t") + pl.col("s") + pl.col("a")).alias("overall"))

            top = j1_rank.sort(["overall", "t"], descending=True).head(args.top_n)
            bot = j1_rank.sort(["overall", "t"], descending=False).head(args.top_n)

            def table_block(df: pl.DataFrame, title: str) -> None:
                lines.append(f"### {title}\n")
                lines.append(
                    "| Cluster | Label | Overall | Topic | Sentiment | Asset | Status |"
                )
                lines.append(
                    "|---------|-------|---------|-------|-----------|-------|--------|"
                )
                for r in df.iter_rows(named=True):
                    cid = safe_int(r.get("cluster"))
                    label = (r.get("cluster_label") or "")[:50]
                    overall = r.get("overall")
                    t = r.get("t")
                    s = r.get("s")
                    a = r.get("a")
                    status = severity(
                        overall, args.good_threshold * 3, args.warn_threshold * 3
                    )
                    lines.append(
                        f"| {cid} | {label} | {fmt(overall)} | {fmt(t)} | {fmt(s)} | {fmt(a)} | {status} |"
                    )
                lines.append("")

            table_block(
                top, f"Best {args.top_n} clusters (by overall = Topic+Sentiment+Asset)"
            )
            table_block(
                bot, f"Worst {args.top_n} clusters (by overall = Topic+Sentiment+Asset)"
            )

        # Stability pairs
        if j2.height > 0:
            lines.append("## 4. Stability Pairs (Run A ↔ Run B)\n")
            lines.append(
                "| A Cluster | B Cluster | Overlap | Topic Align | Sent Align | Asset Align | Relationship |"
            )
            lines.append(
                "|----------:|----------:|--------:|------------:|-----------:|------------:|-------------|"
            )
            for r in j2.sort("overlap_count", descending=True).iter_rows(named=True):
                lines.append(
                    f"| {safe_int(r.get('cluster_A'))} | {safe_int(r.get('cluster_B'))} | "
                    f"{safe_int(r.get('overlap_count'))} | {r.get('topic_alignment', '-')} | "
                    f"{r.get('sentiment_alignment', '-')} | {r.get('asset_alignment', '-')} | "
                    f"{(r.get('relationship_label') or '')[:50]} |"
                )
            lines.append("")

        # Per-cluster details with examples
        if j1.height > 0:
            lines.append("## 5. Per-Cluster Detail (Run A)\n")
            lines.append(
                f"Showing up to **{args.examples_per_cluster}** example headlines per cluster from `{Path(args.clust_a).name}`.\n"
            )

            merged = j1.rename({"cluster": "cluster_A"})
            if j2.height > 0 and "cluster_A" in j2.columns:
                merged = merged.join(j2, on="cluster_A", how="left")
            merged = merged.sort("cluster_A")

            for r in merged.iter_rows(named=True):
                cid = safe_int(r.get("cluster_A"))
                if cid is None:
                    continue

                label = r.get("cluster_label") or ""
                t = r.get("topical_coherence")
                s = r.get("sentiment_consistency")
                a = r.get("asset_consistency")

                lines.append(f"### Cluster {cid}: {label}\n")
                lines.append("| Field | Value |")
                lines.append("|------|-------|")
                lines.append(f"| Topic coherence | {t} |")
                lines.append(f"| Sentiment consistency | {s} |")
                lines.append(f"| Asset consistency | {a} |")

                overall = math.nan
                try:
                    overall = float(t) + float(s) + float(a)
                except Exception:
                    pass
                lines.append(
                    f"| Overall status | {severity(overall, args.good_threshold * 3, args.warn_threshold * 3)} |"
                )

                if j2.height > 0:
                    b = r.get("cluster_B")
                    ov = r.get("overlap_count")
                    ta = r.get("topic_alignment")
                    sa = r.get("sentiment_alignment")
                    aa = r.get("asset_alignment")
                    rel = r.get("relationship_label") or ""
                    lines.append(
                        f"| Matched B cluster | {b if b is not None else '-'} |"
                    )
                    lines.append(f"| Overlap count | {ov if ov is not None else '-'} |")
                    lines.append(
                        f"| Stability (topic/sent/asset) | {ta if ta is not None else '-'} / {sa if sa is not None else '-'} / {aa if aa is not None else '-'} |"
                    )
                    lines.append(f"| Relationship label | {rel[:80]} |")

                lines.append("")

                ex = cluster_examples(
                    clust_a, cid, args.text_col, args.examples_per_cluster
                )
                if ex:
                    lines.append("**Example headlines:**")
                    for h in ex:
                        lines.append(f"- {h}")
                    lines.append("")
                else:
                    lines.append(
                        "_No examples available (missing cluster file or text column)._\n"
                    )

        # Interpretation cheat sheet
        lines.append("## 6. How to Read These Scores\n")
        lines.append(
            textwrap.dedent(f"""    **Judge #1 (Run A Quality)** rates each cluster (1–5):
        - **Topical coherence**: are headlines about the same topic/event?
        - **Sentiment consistency**: do headlines share a similar tone (positive/neutral/negative)?
        - **Asset consistency**: do headlines focus on the same ticker/issuer/sector?

        **Judge #2 (Stability)** compares the best-overlap clusters across Run A and Run B (1–5):
        - **Topic alignment**: are the clusters essentially the same topic across runs?
        - **Sentiment alignment**: are tone distributions similar across runs?
        - **Asset alignment**: do clusters cover the same assets/sectors across runs?

        **Engineering interpretation (rules of thumb):**
        - If **quality is high** (≥{args.good_threshold}) and **stability is high**, clustering is reliable for downstream labeling, retrieval, or monitoring.
        - If **quality is high** but **stability is low**, clustering is sensitive to seed/K; consider adjusting K, using a different embedding model, or adding features.
        - If **topic coherence is low**, clusters are mixing themes; consider increasing K, filtering by time window, or using a better domain embedding.
        - If **sentiment consistency is low**, clusters may mix good/bad news; consider sentiment-aware features or post-cluster splitting.
        """).strip()
        )
        lines.append("")

        Path(args.out).write_text("\n".join(lines), encoding="utf-8")
        print(f"[06_make_report] wrote -> {args.out}")


if __name__ == "__main__":
    main()
