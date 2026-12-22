"""Step 02: exploratory analysis for Q1 (what distinguishes each attack class?).

Week 4 (EDA, honest charts), Week 12 (SQL in DuckDB) and the regex lecture
(extracting structure from column names).

Inputs : data/processed/unsw.duckdb (training table only; the test set is kept
         for the final evaluation)
Outputs: outputs/figures/q1_*.png
         outputs/tables/class_counts.csv, q1_class_medians.csv, q1_strong_correlations.csv,
         q1_kruskal.csv, q1_effect_sizes.csv, q1_sql_*.sql

Run: python scripts/02_eda.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import config  # noqa: E402

# Features summarised per class in SQL (sizes, rates, timing and the TTL group).
KEY_FEATURES = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl",
                "dttl", "smean", "dmean", "ct_state_ttl", "ct_srv_src"]

# Source/destination pairs selected by pattern: s<metric> and d<metric>.
PAIR_PATTERN = r"^[sd](bytes|pkts|ttl|load|mean|loss)$"
ATTACKS = [c for c in config.CLASS_ORDER if c != "Normal"]


def class_balance(con) -> None:
    counts = con.sql(f"""
        SELECT split, {config.TARGET_MULTI} AS class, COUNT(*) AS n
        FROM flows GROUP BY ALL
    """).df().pivot(index="class", columns="split", values="n").reindex(config.CLASS_ORDER)
    counts = counts[["train", "test"]]
    counts["train_share"] = counts["train"] / counts["train"].sum()
    common.save_table(counts.reset_index(), "class_counts")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, split in zip(axes, ["train", "test"]):
        values = counts[split]
        ax.barh(values.index, values, color=common.BAR, height=0.6)
        ax.invert_yaxis()
        ax.set_title(f"{split.capitalize()} set ({values.sum():,} flows)")
        ax.set_xlabel("Flows (linear scale)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, values.max() * 1.22)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        for y, v in enumerate(values):
            ax.text(v + values.max() * 0.01, y, f"{v:,}", va="center", fontsize=8)
    fig.suptitle("Normal and Generic traffic dominate; Worms has 130 training flows",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    common.save_figure(fig, "q1_class_balance")


def sql_medians(con) -> None:
    """Per-class medians and quartiles, computed inside DuckDB (only the summary comes back)."""
    parts = ",\n    ".join(
        f"quantile_cont({f}, 0.5) AS {f}" for f in KEY_FEATURES)
    query = f"""SELECT {config.TARGET_MULTI} AS class,
    COUNT(*) AS n,
    {parts}
FROM train
GROUP BY {config.TARGET_MULTI}
ORDER BY n DESC"""
    (config.TABLES / "q1_sql_medians.sql").write_text(query + "\n", encoding="utf-8")
    medians = con.sql(query).df()
    common.save_table(medians, "q1_class_medians")

    # The same idea as a lazy relation (Week 12: dbplyr-style query building).
    # Nothing runs until .df(); sql_query() shows the SQL DuckDB will execute.
    relation = (con.table("train")
                .filter("label = 1")
                .aggregate(f"{config.TARGET_MULTI}, COUNT(*) AS flows, "
                           "AVG(sbytes) AS mean_sbytes", config.TARGET_MULTI)
                .order("flows DESC"))
    (config.TABLES / "q1_sql_lazy_relation.sql").write_text(
        relation.sql_query() + "\n", encoding="utf-8")


def source_vs_destination(train: pd.DataFrame) -> None:
    """Regex on column names turns s*/d* pairs into (direction, metric) rows."""
    plot_sample = pd.concat(
        [g.sample(n=min(len(g), 3000), random_state=config.SEED)
         for _, g in train.groupby(config.TARGET_MULTI)])
    pairs = plot_sample.filter(regex=PAIR_PATTERN)
    long = (pairs.assign(**{config.TARGET_MULTI: plot_sample[config.TARGET_MULTI]})
            .melt(id_vars=config.TARGET_MULTI, var_name="feature"))
    parts = long["feature"].str.extract(r"^(?P<direction>[sd])(?P<metric>.+)$")
    long = pd.concat([long, parts], axis=1)
    long["direction"] = long["direction"].map({"s": "source → destination",
                                               "d": "destination → source"})
    long["log1p_value"] = np.log1p(long["value"])

    metrics = sorted(long["metric"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(10, 8), sharey=True)
    for ax, metric in zip(axes.flat, metrics):
        sns.boxplot(data=long[long["metric"] == metric], x="log1p_value",
                    y=config.TARGET_MULTI, hue="direction", order=config.CLASS_ORDER,
                    palette=common.SERIES[:2], showfliers=False, linewidth=0.8,
                    width=0.7, ax=ax, legend=(ax is axes.flat[0]))
        ax.set_title(metric)
        ax.set_xlabel("log(1 + value)")
        ax.set_ylabel("")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[0].get_legend().remove()
    fig.suptitle("Source vs destination features by class "
                 "(up to 3,000 sampled training flows per class; outliers hidden)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.965), ncol=2)
    common.save_figure(fig, "q1_source_vs_destination")


def correlations(train: pd.DataFrame) -> None:
    numeric = train[common.numeric_features(train)]
    rho = numeric.corr(method="spearman")
    upper = rho.where(np.triu(np.ones(rho.shape, dtype=bool), k=1))
    strong = (upper.stack().rename("spearman_rho").reset_index()
              .rename(columns={"level_0": "feature_a", "level_1": "feature_b"}))
    strong = strong[strong["spearman_rho"].abs() >= 0.9].sort_values(
        "spearman_rho", key=abs, ascending=False)
    common.save_table(strong, "q1_strong_correlations")

    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(rho, cmap=common.DIVERGING, vmin=-1, vmax=1, center=0, square=True,
                linewidths=0.3, linecolor="white",
                cbar_kws={"label": "Spearman correlation", "shrink": 0.7}, ax=ax)
    ax.set_title(f"Spearman correlations between numeric features "
                 f"({len(strong)} pairs with |ρ| ≥ 0.9)")
    ax.tick_params(labelsize=7)
    ax.grid(False)
    common.save_figure(fig, "q1_correlation_heatmap")


def effect_sizes(train: pd.DataFrame) -> None:
    """Kruskal-Wallis across classes, and Cliff's delta for each attack vs Normal.

    With 175k rows nearly every test is 'significant', so features are ranked by
    effect size, not p-value. Cliff's delta = P(attack > normal) - P(attack < normal),
    from the Mann-Whitney U statistic: delta = 2U / (n1 * n2) - 1.
    """
    features = common.numeric_features(train)
    groups = {c: g for c, g in train.groupby(config.TARGET_MULTI)}
    n, k = len(train), len(groups)

    kw_rows, delta_rows = [], []
    for feature in features:
        h, p = stats.kruskal(*[g[feature].to_numpy() for g in groups.values()])
        kw_rows.append({"feature": feature, "H": h, "p_value": p,
                        "epsilon_squared": (h - k + 1) / (n - k)})
        normal = groups["Normal"][feature].to_numpy()
        for attack in ATTACKS:
            x = groups[attack][feature].to_numpy()
            u = stats.mannwhitneyu(x, normal, method="asymptotic").statistic
            delta_rows.append({"feature": feature, "class": attack,
                               "cliffs_delta": 2 * u / (len(x) * len(normal)) - 1})

    kruskal = pd.DataFrame(kw_rows).sort_values("epsilon_squared", ascending=False)
    common.save_table(kruskal, "q1_kruskal")
    deltas = pd.DataFrame(delta_rows)
    common.save_table(deltas, "q1_effect_sizes")

    wide = deltas.pivot(index="feature", columns="class", values="cliffs_delta")[ATTACKS]
    top = wide.abs().max(axis=1).sort_values(ascending=False).head(15).index
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(wide.loc[top], cmap=common.DIVERGING, vmin=-1, vmax=1, center=0,
                annot=True, fmt=".2f", annot_kws={"size": 7}, linewidths=0.5,
                linecolor="white", cbar_kws={"label": "Cliff's delta vs Normal"}, ax=ax)
    ax.set_title("Effect size of each attack class vs Normal "
                 "(15 features with the largest |delta|)")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(False)
    common.save_figure(fig, "q1_effect_sizes")


def main() -> None:
    config.ensure_dirs()
    common.set_style()
    with common.connect() as con:
        class_balance(con)
        sql_medians(con)
    train = common.load_split("train")
    source_vs_destination(train)
    correlations(train)
    effect_sizes(train)
    print("Q1 figures and tables written.")


if __name__ == "__main__":
    main()
