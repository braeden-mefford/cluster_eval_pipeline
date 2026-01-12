"""Central configuration for the pipeline.

All scripts import from here to stay consistent.
Override most values via CLI flags when running stage scripts.
"""

from __future__ import annotations

ID_COL: str = "url"
TEXT_COL: str = "title"

DATE_COL: str = "iso_time"
TICKER_COL: str = "ticker"
SOURCE_COL: str = "source"

EMB_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
EMB_BATCH_SIZE: int = 64
EMB_MAX_LENGTH: int = 128

DEFAULT_K: int = 5
DEFAULT_SEED: int = 1

MAX_PER_CLUSTER_SAMPLE: int = 20
MIN_HEADLINE_CHARS: int = 15

JUDGE1_MODEL: str = "gpt-4.1-mini"
JUDGE2_MODEL: str = "gpt-4.1"

DEFAULT_SLEEP_S: float = 21.0

SUPABASE_BASE_URL: str = "https://pgaxfrzsplvjrzocnhsl.supabase.co"
SUPABASE_ROUTE: str = "/rest/v1/article_data"

ENV_OPENAI_KEY: str = "OPENAI_API_KEY"
ENV_SUPABASE_KEY: str = "SB_API_KEY"

DEFAULT_RUN_DIR: str = "runs/run1"
