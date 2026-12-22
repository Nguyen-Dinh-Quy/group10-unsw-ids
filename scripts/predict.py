"""Pilot: classify network flows from a CSV file with the trained Random Forest.

    python scripts/predict.py                                  # the 20-row sample
    python scripts/predict.py --input my_flows.csv --top 5

The input needs the 42 feature columns of the UNSW-NB15 partitioned files (extra
columns are ignored). If it also has `attack_cat`, the true class is shown next to
the prediction.

Output: one line per flow, sorted by the probability that it is an attack
(1 - P(Normal)), so the most suspicious flows come first, like an analyst's
alert queue. All rows are also written to outputs/predictions.csv.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify network flows (UNSW-NB15 format).")
    parser.add_argument("--input", type=Path, default=config.DATA_SAMPLE / "sample_flows.csv",
                        help="CSV with the feature columns (default: the 20-row sample)")
    parser.add_argument("--model", type=Path, default=config.PIPELINE_PATH)
    parser.add_argument("--output", type=Path, default=config.OUTPUTS / "predictions.csv")
    parser.add_argument("--top", type=int, default=None, help="print only the N most suspicious")
    args = parser.parse_args()

    if not args.model.exists():
        sys.exit(f"Model not found: {args.model}. Run: python scripts/03_train.py")
    if not args.input.exists():
        sys.exit(f"Input not found: {args.input}")

    spec = json.loads((config.MODELS / "feature_spec.json").read_text(encoding="utf-8"))
    flows = pd.read_csv(args.input)
    missing = [c for c in spec["features"] if c not in flows.columns]
    if missing:
        sys.exit(f"The input is missing {len(missing)} feature column(s): {missing}")

    pipe = common.load_model(args.model)
    proba = pipe.predict_proba(flows[spec["features"]])
    classes = pipe.classes_
    order = np.argsort(-proba, axis=1)

    result = pd.DataFrame({
        "row": np.arange(1, len(flows) + 1),
        "predicted": classes[order[:, 0]],
        "confidence": proba[np.arange(len(flows)), order[:, 0]],
        # No runner-up when the forest gives every other class zero probability.
        "runner_up": np.where(proba[np.arange(len(flows)), order[:, 1]] > 0,
                              classes[order[:, 1]], "-"),
        "p_attack": 1 - proba[:, list(classes).index("Normal")],
    })
    if config.ID_COLUMN in flows:
        result.insert(1, "id", flows[config.ID_COLUMN].to_numpy())
    if config.TARGET_MULTI in flows:
        result["actual"] = flows[config.TARGET_MULTI].to_numpy()
        result["correct"] = np.where(result["predicted"] == result["actual"], "yes", "no")
    result = result.sort_values("p_attack", ascending=False, kind="stable")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, float_format="%.4f", lineterminator="\n")

    shown = result.head(args.top) if args.top else result
    print(f"Model: {args.model.name}   Input: {args.input.name} ({len(flows)} flows)\n")
    print(shown.to_string(index=False, formatters={
        "confidence": "{:.1%}".format, "p_attack": "{:.1%}".format}))
    if "correct" in result:
        print(f"\nCorrect: {(result['correct'] == 'yes').sum()} of {len(result)}")
    print(f"Saved: {args.output.relative_to(config.ROOT) if args.output.is_relative_to(config.ROOT) else args.output}")


if __name__ == "__main__":
    main()
