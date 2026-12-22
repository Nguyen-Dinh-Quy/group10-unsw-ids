# Network Intrusion Detection on UNSW-NB15 (DATA2010 Group 10)

We train a Random Forest to detect network attacks and classify them into nine categories, compare it with simpler models, and examine where and why it fails. The whole analysis and the report are rebuilt from the raw data with one command.

## Quick start (Windows PowerShell)

Requirements: Python 3.14 (tested), Git, and [Quarto](https://quarto.org) (free, tested with 1.11.10).

```powershell
git clone <repo-url>
cd group10-unsw-ids
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe generate_report.py
```

That produces `report/report.md` and `report/report.pdf`.

- **Run every command from the `group10-unsw-ids` folder.** The parent folder has an unrelated `requirements.txt`.
- **You don't need to activate the venv.** Calling `.venv\Scripts\python.exe` directly avoids PowerShell's "running scripts is disabled" error. In VS Code, choose *Python: Select Interpreter* and pick `.venv`.
- **The first run on a fresh clone takes about 20 minutes**: model training is about 9 minutes, and Quarto's first render is slow. Later runs reuse the trained models and take about 5 minutes.
- **If Quarto is "not found"** right after you install it, restart VS Code, or set `QUARTO_PATH` to `quarto.exe`.

## What the pipeline does

| Step | Script | Output |
|---|---|---|
| 0. Get the data (already committed; only needed to re-download) | `scripts/00_fetch_data.py` | `data/raw/`, checksums, manifest |
| 1. Import, clean, validate, store in DuckDB | `scripts/01_prepare.py` | `data/processed/unsw.duckdb`, `outputs/tables/audit.csv` |
| 2. Exploratory analysis (Q1) | `scripts/02_eda.py` | `outputs/figures/q1_*`, `outputs/tables/q1_*` |
| 3. Train baselines and Random Forests (training set only) | `scripts/03_train.py` | `models/` |
| 4. Evaluate on the test set once (Q2, Q3) | `scripts/04_evaluate.py` | `outputs/metrics.json`, `metrics.xlsx`, figures, tables |
| Report | `report/report.qmd` (rendered by Quarto) | `report/report.md`, `report/report.pdf` |
| **All of the above** | `generate_report.py` | everything, then a checksum check |

`generate_report.py` options:
- `--skip-pipeline`: re-render the text only, in seconds.
- `--update-checksums`: save the current results as the reference. Run it once, when the model is frozen.
- `--strict`: fail if any result differs from the reference.

`03_train.py` options:
- `--retrain`: refit all models.
- `--retune`: rerun the hyperparameter search, about 10 minutes.

## Pilot

```powershell
.\.venv\Scripts\python.exe scripts\predict.py
.\.venv\Scripts\python.exe scripts\predict.py --input my_flows.csv --top 5
```

It classifies each flow, gives a confidence and a runner-up class, and sorts the flows by probability of being an attack. The default input is `data/sample/sample_flows.csv`: 2 seeded test rows per class, with the true class shown alongside.

## Data

UNSW-NB15 (Moustafa and Slay, UNSW Canberra), partitioned training and testing sets. See [`data/README.md`](data/README.md) for provenance, licence and variables.

**The Kaggle mirror has the two file names swapped.** `UNSW_NB15_testing-set.csv` is the 175,341-row training partition. The raw files are kept unchanged. `00_fetch_data.py` decides the roles by row count and records them in `data/raw/fetch_manifest.json`, and all code reads them through `config.raw_split_paths()`.

## Reproducibility checklist

| Item | How |
|---|---|
| Fixed seed | `config.SEED`, passed to every split, search, model, permutation and bootstrap |
| Reproducible split | Official train/test files; no random split |
| Raw data preserved | `data/raw/` is never written to; SHA-256 in `data/raw/SHA256SUMS.txt` |
| All preprocessing scripted | `scripts/01_prepare.py`; no manual edits |
| Relative paths | Built in `config.py` from the repository root |
| Package versions | Pinned in `requirements.txt`; actual versions in `outputs/session_info.txt` |
| Results traceable | Every number in the report is read from `outputs/` by code |
| Same results on re-run | `outputs/checksums.sha256` is checked by `generate_report.py` |

## Repository layout

```
config.py, common.py      settings and shared helpers
generate_report.py        one-command rebuild
data/raw/                 original files (+ manifest, checksums)
data/sample/              pilot input
scripts/                  00-04 pipeline, predict.py pilot
models/                   best_params.json, feature_spec.json (model files are rebuilt, not committed)
outputs/                  figures, tables, metrics
report/                   report.qmd source, _quarto.yml, generated report.md / report.pdf
```

## Use of generative AI

TEAM: state which parts were drafted with AI assistance (for example, the project scaffolding and the first versions of the pipeline scripts) and how the team reviewed, tested and adapted them. The course FAQ requires AI output to be adapted or acknowledged.
