# Cluster Eval Pipeline (Linux/WSL + Polars)

Stages:
1. Fetch & clean articles from Supabase API -> `clean.parquet`
2. Embed headlines with MiniLM -> `embeddings.parquet`
3. Cluster embeddings with KMeans -> `clust_A.parquet`, `clust_B.parquet`
4. LLM Judge #1 on clusters -> `judge1.parquet`
5. LLM Judge #2 stability across runs -> `judge2.parquet`
6. Make Markdown report -> `report.md`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Create `.env` in the repo root:

```
OPENAI_API_KEY=...
SB_API_KEY=...
```

## Run

```bash
mkdir -p runs/run1

python 01_clean_articles.py --out runs/run1/clean.parquet
python 02_embed_minilm.py --inp runs/run1/clean.parquet --out runs/run1/embeddings.parquet
python 03_cluster_kmeans.py --inp runs/run1/embeddings.parquet --k 5 --seed 1 --out runs/run1/clust_A.parquet
python 03_cluster_kmeans.py --inp runs/run1/embeddings.parquet --k 5 --seed 2 --out runs/run1/clust_B.parquet
python 04_judge_clusters.py --inp runs/run1/clust_A.parquet --out runs/run1/judge1.parquet
python 05_judge_stability.py --a runs/run1/clust_A.parquet --b runs/run1/clust_B.parquet --out runs/run1/judge2.parquet
python 06_make_report.py --judge1 runs/run1/judge1.parquet --judge2 runs/run1/judge2.parquet --out runs/run1/report.md
```

You do **not** create `report.md` ahead of time; stage 06 writes it.
