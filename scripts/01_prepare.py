"""Step 01: import, clean and validate the raw data, then store it in DuckDB.

Week 5 (data wrangling) and Week 12 (importing) in practice:
- the observation unit is one network flow; `id` is a row key, not a feature
- the files are read with an explicit schema, then checked against it
- every cleaning decision is written down in outputs/tables/audit.csv
- row counts are asserted after each step, so no rows disappear silently

Inputs : data/raw/ (via config.raw_split_paths(); the mirror swaps the file names)
Outputs: data/processed/unsw.duckdb      tables train, test and view flows
         data/sample/sample_flows.csv    20 seeded test rows for the pilot
         outputs/tables/audit.csv, label_mapping.csv, data_dictionary.csv,
         binary_flag_values.csv

Run: python scripts/01_prepare.py
"""

import re
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import config  # noqa: E402

# --- Explicit schema (Week 5: "type inference and explicit schemas") ---------
CATEGORY_COLUMNS = [*config.CATEGORICAL_FEATURES, config.TARGET_MULTI]
FLOAT_COLUMNS = ["dur", "rate", "sload", "dload", "sinpkt", "dinpkt", "sjit",
                 "djit", "tcprtt", "synack", "ackdat"]
# Every other column is a whole-number count or flag.

# Flags documented as binary (0/1) in the feature description file.
DOCUMENTED_BINARY = ["is_ftp_login", "is_sm_ips_ports"]

# Label spellings seen in other copies of UNSW-NB15. Mapping them keeps one
# category per attack type; the mapping applied is saved as a table.
LABEL_ALIASES = {"Backdoors": "Backdoor"}

# The features file describes the 49 raw-file features; a few were renamed in
# the partitioned files. Found by comparing the two name lists.
DICTIONARY_ALIASES = {
    "smeansz": "smean",
    "dmeansz": "dmean",
    "res_bdy_len": "response_body_len",
    "sintpkt": "sinpkt",
    "dintpkt": "dinpkt",
}


def build_schema(columns: list[str]) -> dict[str, str]:
    schema = {}
    for col in columns:
        if col in CATEGORY_COLUMNS:
            schema[col] = "string"
        elif col in FLOAT_COLUMNS:
            schema[col] = "float64"
        else:
            schema[col] = "int64"
    return schema


def read_split(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns.tolist()
    schema = build_schema(header)
    # Only empty cells mean missing. "-" in `service` is a real value
    # ("no service identified"), so it is NOT listed as a missing token.
    df = pd.read_csv(path, dtype=schema, na_values=[""], keep_default_na=False)
    mismatched = [c for c in df.columns if str(df[c].dtype) != schema[c]]
    assert not mismatched, f"columns not parsed as the schema says: {mismatched}"
    return df


def clean_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trim spaces and apply documented aliases; return the mapping that was used."""
    raw = df[config.TARGET_MULTI]
    cleaned = raw.str.strip().replace(LABEL_ALIASES)
    mapping = (pd.DataFrame({"raw_label": raw, "clean_label": cleaned})
               .value_counts().rename("rows").reset_index())
    mapping["changed"] = mapping["raw_label"] != mapping["clean_label"]
    out = df.assign(**{config.TARGET_MULTI: cleaned})
    return out, mapping


def row_hashes(df: pd.DataFrame) -> pd.Series:
    """One hash per row, ignoring `id`, to find duplicates within and across files."""
    return pd.util.hash_pandas_object(df.drop(columns=config.ID_COLUMN), index=False)


def clean_dictionary(columns: list[str]) -> pd.DataFrame:
    """Read the feature description file and match it to our column names (regex)."""
    raw = pd.read_csv(config.FEATURES_FILE, encoding=config.FEATURES_ENCODING)
    # Header cells carry stray spaces and punctuation ("Type ", "No."):
    # lower-case and replace non-word characters with "_", then trim.
    raw.columns = [re.sub(r"\W+", "_", c.strip().lower()).strip("_") for c in raw.columns]
    raw["original_name"] = raw["name"]
    # Names mix case ("Sload") and one has an inner space ("ct_src_ ltm").
    raw["name"] = (raw["name"].str.lower()
                   .str.replace(r"\s+", "", regex=True)
                   .replace(DICTIONARY_ALIASES))
    raw["type"] = raw["type"].str.strip().str.lower()
    assert raw["name"].is_unique, "dictionary names must be unique for a many-to-one join"

    ours = pd.DataFrame({"name": columns})
    merged = ours.merge(raw[["name", "original_name", "type", "description"]],
                        on="name", how="left", validate="many_to_one", indicator=True)
    merged["in_dictionary"] = merged.pop("_merge").eq("both")
    unused = sorted(set(raw["name"]) - set(columns))
    print(f"  dictionary: {merged['in_dictionary'].sum()} of {len(columns)} columns "
          f"matched; not documented: {merged.loc[~merged['in_dictionary'], 'name'].tolist()}")
    print(f"  dictionary entries not in the partitioned files: {unused}")
    return merged


def main() -> None:
    config.ensure_dirs()
    paths = config.raw_split_paths()
    audit = []  # (check, train value, test value, note)

    data, mappings = {}, []
    for split, path in paths.items():
        print(f"Reading {split}: {path.name}")
        df = read_split(path)
        n_read = len(df)

        # Keys and targets -----------------------------------------------------
        assert df[config.ID_COLUMN].is_unique, f"{split}: id is not unique"
        assert df[[config.TARGET_BINARY, config.TARGET_MULTI]].notna().all().all(), \
            f"{split}: missing target values"
        df, mapping = clean_labels(df)
        mapping.insert(0, "split", split)
        mappings.append(mapping)
        is_normal = df[config.TARGET_MULTI].eq("Normal")
        assert (is_normal == df[config.TARGET_BINARY].eq(0)).all(), \
            f"{split}: label and attack_cat disagree"
        assert set(df[config.TARGET_MULTI]) <= set(config.CLASS_ORDER), \
            f"{split}: unexpected class names {set(df[config.TARGET_MULTI]) - set(config.CLASS_ORDER)}"

        # Nothing is dropped from either file: the official split is the benchmark.
        assert len(df) == n_read, f"{split}: rows were lost during cleaning"
        data[split] = df

    train, test = data["train"], data["test"]

    # Audit table --------------------------------------------------------------
    def both(fn):
        return fn(train), fn(test)

    audit.append(("rows read", *both(len), "no rows removed; official split kept"))
    audit.append(("columns", *both(lambda d: d.shape[1]), ""))
    audit.append(("missing values (all columns)",
                  *both(lambda d: int(d.isna().sum().sum())), ""))
    audit.append(("labels changed by trimming / aliases",
                  *[int(m.loc[m["changed"], "rows"].sum()) for m in mappings], ""))
    audit.append(("service = '-' (no service identified)",
                  *both(lambda d: int(d["service"].eq("-").sum())),
                  "kept as its own category, not treated as missing"))
    for col in DOCUMENTED_BINARY:
        audit.append((f"{col} values outside {{0, 1}}",
                      *both(lambda d, c=col: int((~d[c].isin([0, 1])).sum())),
                      "documented as binary; kept as a count, see binary_flag_values.csv"))
    for col in config.CATEGORICAL_FEATURES:
        unseen = sorted(set(test[col]) - set(train[col]))
        audit.append((f"{col}: distinct values", train[col].nunique(), test[col].nunique(),
                      f"test-only values: {unseen}" if unseen else ""))

    h_train, h_test = row_hashes(train), row_hashes(test)
    audit.append(("exact duplicate rows (ignoring id)",
                  int(h_train.duplicated().sum()), int(h_test.duplicated().sum()),
                  "kept; reported as a limitation"))
    in_train = h_test.isin(set(h_train))
    audit.append(("test rows identical to a training row", "", int(in_train.sum()),
                  f"{in_train.mean():.1%} of the test set"))
    audit_df = pd.DataFrame(audit, columns=["check", "train", "test", "note"])
    common.save_table(audit_df, "audit")
    print(audit_df.to_string(index=False))

    common.save_table(pd.concat(mappings, ignore_index=True), "label_mapping")

    flag_values = pd.concat(
        [d[DOCUMENTED_BINARY].melt(var_name="flag").value_counts()
         .rename("rows").reset_index().assign(split=s) for s, d in data.items()],
        ignore_index=True).sort_values(["split", "flag", "value"])
    common.save_table(flag_values, "binary_flag_values")

    common.save_table(clean_dictionary(common.feature_columns(train)), "data_dictionary")

    # Store in DuckDB (Week 12) -------------------------------------------------
    config.DUCKDB_PATH.unlink(missing_ok=True)  # rebuilt from raw every run
    with duckdb.connect(str(config.DUCKDB_PATH)) as con:
        for split, df in data.items():
            con.register("frame", df)
            con.execute(f"CREATE TABLE {split} AS SELECT * FROM frame")
            con.unregister("frame")
            n_db = con.sql(f"SELECT COUNT(*) FROM {split}").fetchall()[0][0]
            assert n_db == len(df), f"{split}: {n_db} rows in DuckDB, {len(df)} in pandas"
        # One view with both files stacked and labelled (Week 5: bind_rows with an id).
        con.execute("""CREATE VIEW flows AS
                       SELECT 'train' AS split, * FROM train
                       UNION ALL SELECT 'test' AS split, * FROM test""")
        print(f"\nDuckDB tables: {[r[0] for r in con.sql('SHOW TABLES').fetchall()]}")

    # Sample for the pilot: 2 seeded test rows per class, so every class appears.
    sample = (test.groupby(config.TARGET_MULTI, group_keys=False)
              .sample(n=2, random_state=config.SEED)
              .sort_values(config.ID_COLUMN))
    sample.to_csv(config.DATA_SAMPLE / "sample_flows.csv", index=False, lineterminator="\n")
    print(f"Pilot sample: {len(sample)} rows -> data/sample/sample_flows.csv")


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    np.random.seed(config.SEED)
    main()
