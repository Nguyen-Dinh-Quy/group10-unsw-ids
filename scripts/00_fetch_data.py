"""Step 00: fetch the UNSW-NB15 files into data/raw/ and check them.

The official UNSW site is offline over UNSW's end-of-year shutdown, so this script
downloads the authors' CSV release from a Kaggle mirror (mrwellsdavid/unsw-nb15).
It does not change the files. After downloading it checks row counts, columns and
labels, and writes:

    data/raw/SHA256SUMS.txt        checksum of every raw file (for data/README.md)
    data/raw/fetch_manifest.json   source, download time, row counts, label counts

Usage, from the repository root:

    python scripts/00_fetch_data.py                      # download with kagglehub
    python scripts/00_fetch_data.py --zip path/to/archive.zip
                                    # use a zip downloaded in the browser instead
    python scripts/00_fetch_data.py --check-only         # only re-run the checks

Kaggle login: public datasets usually download without one. If Kaggle asks for it,
create an API token on kaggle.com (Settings -> API) and either save kaggle.json in
~/.kaggle/ or set the KAGGLE_USERNAME and KAGGLE_KEY environment variables.
"""

import argparse
import hashlib
import json
import platform
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # repository root, so no hard-coded paths
RAW_DIR = ROOT / "data" / "raw"

KAGGLE_HANDLE = "mrwellsdavid/unsw-nb15"
KAGGLE_URL = f"https://www.kaggle.com/datasets/{KAGGLE_HANDLE}"
OFFICIAL_URL = "https://research.unsw.edu.au/projects/unsw-nb15-dataset"

# Row counts published by the authors (UNSW and IEEE DataPort pages): the training
# partition has 175,341 records and the testing partition 82,332.
TRAIN_ROWS, TEST_ROWS = 175_341, 82_332
PARTITION_FILES = ["UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"]
FEATURES_FILE = "NUSW-NB15_features.csv"
NEEDED_FILES = [*PARTITION_FILES, FEATURES_FILE]

# Columns that both partitioned files must have. 'id' is a row key, the last two are targets.
REQUIRED_COLUMNS = {"id", "proto", "service", "state", "sttl", "attack_cat", "label"}
EXPECTED_CLASSES = 10  # Normal + 9 attack categories


# ---------------------------------------------------------------------------
# Getting the files
# ---------------------------------------------------------------------------

def fetch_with_kagglehub() -> None:
    """Download each needed file from the Kaggle mirror into data/raw/."""
    try:
        import kagglehub
    except ImportError:
        sys.exit("kagglehub is not installed. Run: pip install -r requirements.txt\n"
                 "Or download the zip in your browser and use --zip.")

    for name in NEEDED_FILES:
        if (RAW_DIR / name).exists():
            print(f"  already present: {name}")
            continue
        print(f"  downloading {name} ...")
        try:
            # Downloads one file (into kagglehub's cache) instead of the whole
            # 2.5M-row dataset, then we copy it into data/raw/.
            cached = Path(kagglehub.dataset_download(KAGGLE_HANDLE, path=name))
        except Exception as err:  # network, login or a file name the mirror lacks
            sys.exit(f"Download of {name} failed: {err}\n"
                     f"Check {KAGGLE_URL} in a browser. If the file is there, download "
                     "the zip and re-run with --zip.")
        copy_into_raw(cached, name)


def fetch_from_zip(zip_path: Path) -> None:
    """Extract the needed files from a zip downloaded by hand."""
    if not zip_path.exists():
        sys.exit(f"Zip not found: {zip_path}")
    with zipfile.ZipFile(zip_path) as zf:
        # Match on the file name only: mirrors sometimes nest files in sub-folders.
        members = {Path(m).name: m for m in zf.namelist() if not m.endswith("/")}
        for name in NEEDED_FILES:
            if name not in members:
                sys.exit(f"{name} is not in {zip_path.name}. Files found: "
                         f"{sorted(members)}")
            print(f"  extracting {members[name]}")
            with zf.open(members[name]) as src, open(RAW_DIR / name, "wb") as dst:
                shutil.copyfileobj(src, dst)


def copy_into_raw(cached: Path, name: str) -> None:
    """kagglehub may return the file itself, a folder, or a zip; handle all three."""
    if cached.is_dir():
        hits = list(cached.rglob(name))
        if not hits:
            sys.exit(f"{name} not found in {cached}")
        cached = hits[0]
    if zipfile.is_zipfile(cached):
        with zipfile.ZipFile(cached) as zf:
            member = next(m for m in zf.namelist() if Path(m).name == name)
            with zf.open(member) as src, open(RAW_DIR / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
    else:
        shutil.copyfile(cached, RAW_DIR / name)


# ---------------------------------------------------------------------------
# Checking the files (Week 5 and Week 12: check rows, columns, types, labels)
# ---------------------------------------------------------------------------

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_features_file(path: Path) -> tuple[pd.DataFrame, str]:
    """The features file is not always UTF-8, so try UTF-8 first, then Latin-1."""
    for encoding in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding), encoding
        except UnicodeDecodeError:
            continue
    sys.exit(f"Could not decode {path.name}")


def check_files() -> dict:
    """Run the checks, print a report and return a summary for the manifest."""
    missing = [n for n in NEEDED_FILES if not (RAW_DIR / n).exists()]
    if missing:
        sys.exit(f"Missing in data/raw/: {missing}")

    problems = []
    summary = {}

    rows = {}
    for name in PARTITION_FILES:
        df = pd.read_csv(RAW_DIR / name, low_memory=False)
        rows[name] = df.shape[0]
        print(f"\n{name}: {df.shape[0]:,} rows x {df.shape[1]} columns")

        absent = REQUIRED_COLUMNS - set(df.columns)
        if absent:
            problems.append(f"{name}: missing columns {sorted(absent)}")
            continue
        if not df["id"].is_unique:
            problems.append(f"{name}: 'id' is not unique")

        # Show labels exactly as stored (repr keeps stray spaces visible).
        counts = df["attack_cat"].value_counts(dropna=False)
        print("  attack_cat (as stored):")
        for label, n in counts.items():
            print(f"{label!r:<20} {n:>8,}")
        n_classes = df["attack_cat"].astype(str).str.strip().nunique()
        if n_classes != EXPECTED_CLASSES:
            problems.append(f"{name}: {n_classes} classes after trimming, "
                            f"expected {EXPECTED_CLASSES}")

        # label must be 0 exactly when attack_cat is Normal.
        is_normal = df["attack_cat"].astype(str).str.strip().eq("Normal")
        inconsistent = int((is_normal != df["label"].eq(0)).sum())
        if inconsistent:
            problems.append(f"{name}: {inconsistent} rows where label and "
                            "attack_cat disagree")

        print(f"  exact duplicate rows (ignoring id): "
              f"{int(df.drop(columns='id').duplicated().sum()):,}")
        print(f"  missing values: {int(df.isna().sum().sum()):,}")

        summary[name] = {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "attack_cat_counts": {str(k): int(v) for k, v in counts.items()},
        }

    # Decide which file is the training partition by its size, not its name.
    # Some copies (including the Kaggle mirror) have the two file names swapped.
    train_name, test_name = PARTITION_FILES
    if rows == {train_name: TRAIN_ROWS, test_name: TEST_ROWS}:
        roles = {"train": train_name, "test": test_name}
    elif rows == {train_name: TEST_ROWS, test_name: TRAIN_ROWS}:
        roles = {"train": test_name, "test": train_name}
        print(f"\nNOTE: the file names are swapped in this copy. '{test_name}' holds "
              f"the {TRAIN_ROWS:,}-row training partition and '{train_name}' the "
              f"{TEST_ROWS:,}-row testing partition. The raw files are left as "
              "downloaded; the roles are recorded in fetch_manifest.json.")
    else:
        roles = {}
        problems.append(f"row counts {rows} match neither the official "
                        f"{TRAIN_ROWS:,} / {TEST_ROWS:,} split nor its swap")
    summary["roles"] = roles

    features, encoding = read_features_file(RAW_DIR / FEATURES_FILE)
    print(f"\n{FEATURES_FILE}: {features.shape[0]} rows, "
          f"read with encoding={encoding}")
    print(f"  columns as stored: {[c for c in features.columns]}")
    summary[FEATURES_FILE] = {"rows": int(features.shape[0]), "encoding": encoding}

    print()
    if problems:
        print("CHECKS FAILED. This copy does not match the official release:")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)
    print("All checks passed.")
    return summary


def write_records(summary: dict, source: str | None) -> None:
    """Checksums and a manifest, so data/README.md can cite exactly what we used."""
    files = sorted(p for p in RAW_DIR.iterdir() if p.suffix == ".csv")
    lines = [f"{sha256(p)}  {p.name}" for p in files]
    (RAW_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest_path = RAW_DIR / "fetch_manifest.json"
    if source is None and manifest_path.exists():
        # --check-only: keep the original download source and time.
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        source, fetched_at = old["source_used"], old["fetched_at_utc"]

    manifest = {
        "dataset": "UNSW-NB15 (Moustafa and Slay, UNSW Canberra)",
        "official_page": OFFICIAL_URL,
        "source_used": source or "unknown (files were already in data/raw/)",
        "fetched_at_utc": fetched_at,
        "python": platform.python_version(),
        "pandas": pd.__version__,
        # Later scripts read the train/test file names from here.
        "roles": summary.pop("roles"),
        "files": summary,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Wrote data/raw/SHA256SUMS.txt and data/raw/fetch_manifest.json")
    print("\n" + "\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--zip", type=Path, help="zip downloaded from Kaggle by hand")
    group.add_argument("--check-only", action="store_true",
                       help="skip downloading; only check files already in data/raw/")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if args.zip:
        print(f"Extracting from {args.zip}")
        fetch_from_zip(args.zip)
        source = f"{KAGGLE_URL} (zip downloaded by hand: {args.zip.name})"
    elif args.check_only:
        source = None  # keep what the earlier download recorded
    else:
        print(f"Downloading from {KAGGLE_URL}")
        fetch_with_kagglehub()
        source = f"{KAGGLE_URL} (kagglehub)"

    summary = check_files()
    write_records(summary, source)


if __name__ == "__main__":
    main()
