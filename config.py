"""Shared settings for every script, the report and the app.

Import it from anywhere in the repository with:

    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    import config

All paths are built from the repository root, so nothing depends on the folder
the code is run from (Week 3: relative paths, no hard-coded locations).
"""

import json
from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SAMPLE = ROOT / "data" / "sample"
DUCKDB_PATH = DATA_PROCESSED / "unsw.duckdb"

MODELS = ROOT / "models"
PIPELINE_PATH = MODELS / "pipeline.joblib"
BEST_PARAMS_PATH = MODELS / "best_params.json"

OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
METRICS_PATH = OUTPUTS / "metrics.json"
CHECKSUMS_PATH = OUTPUTS / "checksums.sha256"
SESSION_INFO_PATH = OUTPUTS / "session_info.txt"

REPORT_DIR = ROOT / "report"
REPORT_SOURCE = REPORT_DIR / "report.qmd"

MANIFEST_PATH = DATA_RAW / "fetch_manifest.json"
FEATURES_FILE = DATA_RAW / "NUSW-NB15_features.csv"
FEATURES_ENCODING = "latin-1"  # the features file is not UTF-8 (checked 21 Dec 2026)

# --- Reproducibility -------------------------------------------------------
SEED = 2010  # pass as random_state to every split, search, model, permutation and bootstrap

# --- Data ------------------------------------------------------------------
TARGET_BINARY = "label"
TARGET_MULTI = "attack_cat"
ID_COLUMN = "id"
CATEGORICAL_FEATURES = ["proto", "service", "state"]

# Largest to smallest training class, so tables and charts share one order.
CLASS_ORDER = [
    "Normal", "Generic", "Exploits", "Fuzzers", "DoS",
    "Reconnaissance", "Analysis", "Backdoor", "Shellcode", "Worms",
]

# Figures: fixed size and resolution so regenerated PNGs match (Week 4: ggsave sizing).
FIG_DPI = 150
FIG_SIZE = (7, 4.5)  # inches; fits the report's text width


def raw_split_paths() -> dict[str, Path]:
    """Return {'train': path, 'test': path} for the official partitions.

    The Kaggle mirror has the two file names swapped, so the roles come from the
    manifest written by scripts/00_fetch_data.py (decided by row count), never
    from the file names.
    """
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"{MANIFEST_PATH} not found. Run: python scripts/00_fetch_data.py")
    roles = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["roles"]
    return {split: DATA_RAW / name for split, name in roles.items()}


def ensure_dirs() -> None:
    """Create every output folder the pipeline writes to."""
    for folder in (DATA_PROCESSED, DATA_SAMPLE, MODELS, FIGURES, TABLES):
        folder.mkdir(parents=True, exist_ok=True)
