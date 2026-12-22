# Data: UNSW-NB15 (partitioned training and testing sets)

## Provenance

- **Creators:** Nour Moustafa and Jill Slay, Australian Centre for Cyber Security, UNSW Canberra (2015).
- **How it was made:** The IXIA PerfectStorm tool in UNSW Canberra's Cyber Range Lab generated a mix of real normal network activity and synthetic attacks. The packets were turned into flow records with the Argus and Bro-IDS tools and the authors' own feature algorithms.
- **Official page:** <https://research.unsw.edu.au/projects/unsw-nb15-dataset>
- **Copy used:** The UNSW site was offline during the university's end-of-year shutdown (18 Dec 2026 to 4 Jan 2027). The files were therefore downloaded from the Kaggle mirror <https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15> by `scripts/00_fetch_data.py`. The download time is in `raw/fetch_manifest.json`.
- **Integrity:** The row counts (175,341 / 82,332) match the authors' published figures, and the per-class counts match the published class distribution. SHA-256 checksums of the exact files used are in `raw/SHA256SUMS.txt`.

## Licence and citation

From the UNSW page: free use for academic research purposes is granted in perpetuity; commercial use must be agreed with the authors. Users must cite:

- Moustafa, N. and Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems. *MilCIS 2015*, IEEE.
- Moustafa, N. and Slay, J. (2016). The evaluation of network anomaly detection systems: statistical analysis of the UNSW-NB15 data set and the comparison with the KDD99 data set. *Information Security Journal: A Global Perspective*, 25(1–3), 18–31.

Some mirrors label the data GPL-3.0. That is the uploader's label; the terms above are UNSW's.

## Files

| File | Role | Rows × columns |
|---|---|---|
| `raw/UNSW_NB15_testing-set.csv` | **training** partition (the mirror swaps the names) | 175,341 × 45 |
| `raw/UNSW_NB15_training-set.csv` | **test** partition | 82,332 × 45 |
| `raw/NUSW-NB15_features.csv` | feature descriptions (Latin-1 encoded) | 49 × 4 |
| `raw/fetch_manifest.json` | source, download time, row and class counts, train/test roles | |
| `raw/SHA256SUMS.txt` | checksums of the raw files | |
| `sample/sample_flows.csv` | pilot input: 2 seeded test rows per class | 20 × 45 |

The roles were decided by row count, never by file name, and all code reads them through `config.raw_split_paths()`.

## Variables

- **Observation unit:** one network flow. `id` is a row key within each file, not a feature.
- **Targets:** `label` is 0 for normal and 1 for an attack. `attack_cat` is Normal or one of Generic, Exploits, Fuzzers, DoS, Reconnaissance, Analysis, Backdoor, Shellcode, Worms.
- **42 features:**
  - 3 categorical: `proto` (133 values), `service` (13), `state` (9)
  - 39 numeric: durations, packet and byte counts, rates, TTLs, jitter, TCP timings, and connection counts over the last 100 connections (`ct_*`)
- **Descriptions:** in `../outputs/tables/data_dictionary.csv`, built by `01_prepare.py`. It matches the description file to our column names by regex: the file mixes case (`Sload`), has an inner space (`ct_src_ ltm`) and uses older names (`smeansz` → `smean`, `res_bdy_len` → `response_body_len`, `Sintpkt` → `sinpkt`). `rate` has no description in the file.
- **Removed from the raw release** by the authors in these partitioned files: source/destination IP addresses and ports, and start/end times.

## Known issues and limitations

These are found by `01_prepare.py`; the numbers are in `outputs/tables/audit.csv`.

- **Missing values:** none.
- **`service = "-"`** (about 54% of flows) means no identified service. It is kept as its own category, not treated as missing.
- **`is_ftp_login`** is documented as binary but takes the values 2 and 4 in a few rows. It is kept as a count.
- **Duplicates:** 67,601 training rows and 26,387 test rows are exact duplicates (ignoring `id`). 5.2% of test rows also appear in the training set. They are kept, because the official split is the benchmark.
- **Unseen categories:** the test set contains `state` values (`ACC`, `CLO`) that never occur in training. The model's encoder groups them with rare values.
- **Representativeness:** the attacks are synthetic and the traffic comes from one lab network in 2015, so results may not carry over to today's real networks.
