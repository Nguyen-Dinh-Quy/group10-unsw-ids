"""Step 04: evaluate every model on the test set (used once, here only).

Q2: how well does the Random Forest detect (binary) and classify (10 classes)
    attacks compared with simpler models?
Q3: where does it fail (rare classes, confused pairs), what changes with class
    weights or without the TTL features, and which features drive it?

Main metric: macro-F1 (each class counts equally), with a paired bootstrap 95% CI.
Accuracy is reported too, to show how it flatters models on imbalanced data.

Inputs : models/*.joblib (03_train.py), the test table in DuckDB
Outputs: outputs/metrics.json, outputs/metrics.xlsx, outputs/tables/q2_*, q3_*,
         outputs/figures/q2_*, q3_*

Run: python scripts/04_evaluate.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             precision_recall_curve, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import config  # noqa: E402

BASE_MODELS = ["dummy", "logreg", "tree", "rf"]
MODEL_NAMES = {"dummy": "Most frequent class", "logreg": "Logistic regression",
               "tree": "Decision tree", "rf": "Random Forest",
               "rf_balanced": "RF, balanced class weights", "rf_no_ttl": "RF without TTL features"}
N_BOOTSTRAP = 1000
TARGET_RECALL = 0.99      # alert threshold: catch at least 99% of attacks
PERMUTATION_ROWS = 20_000
PERMUTATION_REPEATS = 5


# --- Metrics ---------------------------------------------------------------

def macro_f1_from_cm(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(float)
    predicted, actual = cm.sum(axis=0), cm.sum(axis=1)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1.mean())


def bootstrap_macro_f1(y_true: np.ndarray, preds: dict[str, np.ndarray],
                       labels: list) -> dict[str, tuple[float, float]]:
    """Paired bootstrap: every model is scored on the same resampled test rows."""
    k = len(labels)
    index = {label: i for i, label in enumerate(labels)}
    t = np.array([index[v] for v in y_true])
    p = {m: np.array([index[v] for v in pred]) for m, pred in preds.items()}
    rng = np.random.default_rng(config.SEED)
    scores = {m: np.empty(N_BOOTSTRAP) for m in preds}
    for b in range(N_BOOTSTRAP):
        rows = rng.integers(0, len(t), len(t))
        for m in preds:
            cm = np.bincount(t[rows] * k + p[m][rows], minlength=k * k).reshape(k, k)
            scores[m][b] = macro_f1_from_cm(cm)
    return {m: tuple(np.percentile(s, [2.5, 97.5])) for m, s in scores.items()}


def evaluate_task(task: str, models: list[str], X: pd.DataFrame, y: pd.Series,
                  labels: list) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    preds, probas, rows, per_class = {}, {}, [], []
    for name in models:
        pipe = common.load_model(config.MODELS / f"{task}_{name}.joblib")
        cols = list(pipe.feature_names_in_)
        preds[name] = pipe.predict(X[cols])
        if task == "binary":
            probas[name] = pipe.predict_proba(X[cols])[:, 1]
    cis = bootstrap_macro_f1(y.to_numpy(), preds, labels)

    for name, pred in preds.items():
        row = {"task": task, "model": name, "model_name": MODEL_NAMES[name],
               "accuracy": accuracy_score(y, pred),
               "balanced_accuracy": balanced_accuracy_score(y, pred),
               "macro_f1": macro_f1_from_cm(confusion_matrix(y, pred, labels=labels)),
               "macro_f1_ci_low": cis[name][0], "macro_f1_ci_high": cis[name][1]}
        if task == "binary":
            row["roc_auc"] = roc_auc_score(y, probas[name])
            row["average_precision"] = average_precision_score(y, probas[name])
        rows.append(row)
        p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels,
                                                     zero_division=0)
        per_class.append(pd.DataFrame({"task": task, "model": name, "class": labels,
                                       "precision": p, "recall": r, "f1": f, "support": s}))
    return pd.DataFrame(rows), pd.concat(per_class, ignore_index=True), preds, probas


# --- Figures ---------------------------------------------------------------

def plot_model_comparison(comparison: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
    for ax, (task, title) in zip(axes, [("multi", "10-class classification"),
                                         ("binary", "Binary detection (attack vs normal)")]):
        d = comparison[comparison["task"] == task].set_index("model").loc[BASE_MODELS]
        y = np.arange(len(d))
        ax.errorbar(d["macro_f1"], y,
                    xerr=[d["macro_f1"] - d["macro_f1_ci_low"],
                          d["macro_f1_ci_high"] - d["macro_f1"]],
                    fmt="o", color=common.BAR, ecolor=common.INK_2, markersize=7, capsize=3)
        for yi, v in zip(y, d["macro_f1"]):
            ax.text(v, yi - 0.28, f"{v:.3f}", ha="center", fontsize=8)
        ax.set_yticks(y, d["model_name"])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Macro-F1 on the test set (bar: 95% bootstrap CI)")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    fig.tight_layout()
    common.save_figure(fig, "q2_model_comparison")


def plot_confusion(cm: np.ndarray, labels: list) -> None:
    row_share = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    sns.heatmap(row_share * 100, cmap=common.SEQUENTIAL, vmin=0, vmax=100,
                annot=True, fmt=".0f", annot_kws={"size": 7}, linewidths=0.5,
                linecolor="white", xticklabels=labels, yticklabels=labels,
                cbar_kws={"label": "% of the true class"}, ax=ax)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Random Forest confusion matrix (each row sums to 100%)")
    ax.grid(False)
    common.save_figure(fig, "q2_confusion_matrix_rf")


def plot_per_class_recall(per_class: pd.DataFrame) -> None:
    models = ["logreg", "tree", "rf"]
    d = per_class[(per_class["task"] == "multi") & per_class["model"].isin(models)]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    y = np.arange(len(config.CLASS_ORDER))
    for offset, (model, colour) in zip((-0.22, 0, 0.22), zip(models, common.SERIES)):
        r = d[d["model"] == model].set_index("class").loc[config.CLASS_ORDER, "recall"]
        ax.scatter(r, y + offset, color=colour, s=40, label=MODEL_NAMES[model],
                   edgecolor="white", linewidth=1, zorder=3)
    ax.set_yticks(y, config.CLASS_ORDER)
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Recall on the test set (share of each class found)")
    ax.set_title("Per-class recall: rare and overlapping classes are hard for every model")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.06), ncol=3)
    ax.grid(axis="y", visible=False)
    common.save_figure(fig, "q2_per_class_recall")


def plot_pr_curves(y: pd.Series, probas: dict, threshold_row: dict) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for model, colour in zip(["logreg", "tree", "rf"], common.SERIES):
        p, r, _ = precision_recall_curve(y, probas[model])
        ax.plot(r, p, color=colour, label=MODEL_NAMES[model])
    ax.scatter([threshold_row["recall"]], [threshold_row["precision"]], s=60,
               color=common.INK, zorder=4)
    ax.annotate(f"RF alert threshold {threshold_row['threshold']:.2f}\n"
                f"recall {threshold_row['recall']:.3f}, precision {threshold_row['precision']:.3f}",
                (threshold_row["recall"], threshold_row["precision"]),
                xytext=(-170, -45), textcoords="offset points", fontsize=8,
                arrowprops={"arrowstyle": "-", "color": common.INK_2})
    ax.set_xlabel("Recall (share of attacks caught)")
    ax.set_ylabel("Precision (share of alerts that are attacks)")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0.5, 1.01)
    ax.set_title("Binary detection: precision-recall trade-off")
    ax.legend(loc="lower left")
    common.save_figure(fig, "q2_precision_recall")


def plot_recall_vs_support(per_class: pd.DataFrame, train_counts: pd.Series) -> None:
    d = per_class[(per_class["task"] == "multi") & (per_class["model"] == "rf")]
    d = d.set_index("class").loc[config.CLASS_ORDER]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = train_counts.loc[config.CLASS_ORDER]
    ax.scatter(x, d["recall"], s=45, color=common.BAR, edgecolor="white", zorder=3)
    for cls in config.CLASS_ORDER:
        ax.annotate(cls, (x[cls], d.loc[cls, "recall"]), xytext=(5, 3),
                    textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Training flows in the class (log scale)")
    ax.set_ylabel("Random Forest recall on the test set")
    ax.set_title("Class size does not explain everything: DoS and Analysis are large but missed")
    common.save_figure(fig, "q3_recall_vs_support")


def plot_variants(per_class: pd.DataFrame) -> None:
    d = per_class[per_class["task"] == "multi"].pivot(index="class", columns="model",
                                                      values="recall").loc[config.CLASS_ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    y = np.arange(len(d))
    for ax, variant, title in [(axes[0], "rf_balanced", "Balanced class weights"),
                               (axes[1], "rf_no_ttl", "Without TTL features")]:
        ax.hlines(y, d["rf"], d[variant], color=common.AXIS, linewidth=1.5, zorder=1)
        ax.scatter(d["rf"], y, color=common.SERIES[0], s=40, zorder=3,
                   label=MODEL_NAMES["rf"], edgecolor="white")
        ax.scatter(d[variant], y, color=common.SERIES[1], s=40, zorder=3,
                   label=MODEL_NAMES[variant], edgecolor="white")
        ax.set_title(title)
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("Recall on the test set")
        ax.grid(axis="y", visible=False)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=1, fontsize=7)
    axes[0].set_yticks(y, d.index)
    axes[0].invert_yaxis()
    fig.tight_layout()
    common.save_figure(fig, "q3_rf_variants")


def plot_importance(imp: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for ax, col, title in [(axes[0], "permutation", "Permutation importance\n(drop in test macro-F1)"),
                           (axes[1], "impurity", "Impurity importance\n(built into the forest)")]:
        top = imp.sort_values(col, ascending=False).head(15)
        ax.barh(top["feature"], top[col], color=common.BAR, height=0.6)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    common.save_figure(fig, "q3_feature_importance")


# --- Q3 helpers ------------------------------------------------------------

def feature_importance(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    pipe = common.load_model(config.MODELS / "multi_rf.joblib")
    X_sub, _, y_sub, _ = train_test_split(X, y, train_size=PERMUTATION_ROWS, stratify=y,
                                          random_state=config.SEED)
    perm = permutation_importance(pipe, X_sub, y_sub, scoring="f1_macro",
                                  n_repeats=PERMUTATION_REPEATS,
                                  random_state=config.SEED, n_jobs=1)
    out = pd.DataFrame({"feature": X.columns, "permutation": perm.importances_mean,
                        "permutation_sd": perm.importances_std})
    # Impurity importance is per one-hot column; add the columns of each original feature.
    names = pipe.named_steps["prep"].get_feature_names_out()
    original = [next((c for c in config.CATEGORICAL_FEATURES if n.startswith(f"{c}_")), n)
                for n in names]
    impurity = (pd.Series(pipe.named_steps["model"].feature_importances_, index=original)
                .groupby(level=0).sum())
    out["impurity"] = out["feature"].map(impurity)
    return out.sort_values("permutation", ascending=False)


def alert_threshold(y: pd.Series, proba: np.ndarray) -> pd.DataFrame:
    """Compare the default 0.5 threshold with the highest one that keeps recall >= target."""
    precision, recall, thresholds = precision_recall_curve(y, proba)
    ok = np.where(recall[:-1] >= TARGET_RECALL)[0]
    chosen = thresholds[ok[-1]]
    rows = []
    for label, t in [("default 0.5", 0.5), (f"recall >= {TARGET_RECALL}", chosen)]:
        alert = proba >= t
        tp = int((alert & (y == 1)).sum())
        fp = int((alert & (y == 0)).sum())
        fn = int((~alert & (y == 1)).sum())
        rows.append({"rule": label, "threshold": float(t),
                     "precision": tp / (tp + fp), "recall": tp / (tp + fn),
                     "missed_attacks": fn, "false_alarms": fp,
                     "false_alarm_rate": fp / int((y == 0).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    config.ensure_dirs()
    common.set_style()
    test = common.load_split("test")
    features = common.feature_columns(test)
    X = test[features]
    y_multi, y_bin = test[config.TARGET_MULTI], test[config.TARGET_BINARY]

    print("Scoring 10-class models ...")
    cmp_multi, pc_multi, preds_multi, _ = evaluate_task(
        "multi", BASE_MODELS + ["rf_balanced", "rf_no_ttl"], X, y_multi, config.CLASS_ORDER)
    print("Scoring binary models ...")
    cmp_bin, pc_bin, _, probas_bin = evaluate_task("binary", BASE_MODELS, X, y_bin, [0, 1])
    comparison = pd.concat([cmp_multi, cmp_bin], ignore_index=True)
    per_class = pd.concat([pc_multi, pc_bin], ignore_index=True)
    common.save_table(comparison, "q2_model_comparison")
    common.save_table(per_class, "q2_per_class_metrics")
    print(comparison[["task", "model", "accuracy", "macro_f1", "macro_f1_ci_low",
                      "macro_f1_ci_high"]].round(4).to_string(index=False))

    cm = confusion_matrix(y_multi, preds_multi["rf"], labels=config.CLASS_ORDER)
    cm_df = pd.DataFrame(cm, index=config.CLASS_ORDER, columns=config.CLASS_ORDER)
    common.save_table(cm_df.rename_axis("true_class").reset_index(), "q2_confusion_matrix_rf")
    off = cm_df.stack().rename("flows").reset_index()
    off.columns = ["true_class", "predicted_class", "flows"]
    off = off[off["true_class"] != off["predicted_class"]].sort_values("flows", ascending=False)
    off["share_of_true_class"] = off["flows"] / off["true_class"].map(cm_df.sum(axis=1))
    common.save_table(off.head(10), "q3_top_confusions")

    thresholds = alert_threshold(y_bin, probas_bin["rf"])
    common.save_table(thresholds, "q3_alert_threshold")

    print("Permutation importance ...")
    importance = feature_importance(X, y_multi)
    common.save_table(importance, "q3_feature_importance")

    train_counts = pd.read_csv(config.TABLES / "class_counts.csv").set_index("class")["train"]

    plot_model_comparison(comparison)
    plot_confusion(cm, config.CLASS_ORDER)
    plot_per_class_recall(per_class)
    plot_pr_curves(y_bin, probas_bin, thresholds.iloc[1].to_dict())
    plot_recall_vs_support(per_class, train_counts)
    plot_variants(per_class)
    plot_importance(importance)

    # Headline numbers for the report (read with inline code, never typed by hand).
    def pick(task, model):
        return comparison.set_index(["task", "model"]).loc[(task, model)]
    rf_pc = per_class[(per_class["task"] == "multi") & (per_class["model"] == "rf")]
    worst = rf_pc.sort_values("recall").iloc[0]
    metrics = {
        "multi": {m: {k: round(float(pick("multi", m)[k]), 4)
                      for k in ["accuracy", "balanced_accuracy", "macro_f1",
                                "macro_f1_ci_low", "macro_f1_ci_high"]}
                  for m in BASE_MODELS + ["rf_balanced", "rf_no_ttl"]},
        "binary": {m: {k: round(float(pick("binary", m)[k]), 4)
                       for k in ["accuracy", "macro_f1", "macro_f1_ci_low",
                                 "macro_f1_ci_high", "roc_auc", "average_precision"]}
                   for m in BASE_MODELS},
        "rf_worst_class": {"class": worst["class"], "recall": round(float(worst["recall"]), 4)},
        "rf_top_confusion": {k: (v if isinstance(v, str) else round(float(v), 4))
                             for k, v in off.iloc[0].to_dict().items()},
        "alert_threshold": {k: (v if isinstance(v, str) else round(float(v), 4))
                            for k, v in thresholds.iloc[1].to_dict().items()},
        "top_permutation_features": importance["feature"].head(5).tolist(),
        "n_test": int(len(test)),
        "n_bootstrap": N_BOOTSTRAP,
    }
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    # One workbook for graders who prefer a spreadsheet (Week 12: named tabs).
    with pd.ExcelWriter(config.OUTPUTS / "metrics.xlsx") as xl:
        comparison.to_excel(xl, sheet_name="model_comparison", index=False)
        per_class.to_excel(xl, sheet_name="per_class", index=False)
        cm_df.to_excel(xl, sheet_name="rf_confusion_matrix")
        off.head(10).to_excel(xl, sheet_name="top_confusions", index=False)
        thresholds.to_excel(xl, sheet_name="alert_threshold", index=False)
        importance.to_excel(xl, sheet_name="feature_importance", index=False)
    print("Q2/Q3 tables, figures and metrics written.")


if __name__ == "__main__":
    main()
