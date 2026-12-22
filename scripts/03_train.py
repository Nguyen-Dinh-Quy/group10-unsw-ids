"""Step 03: train the baselines and the Random Forest on the training set only.

The test set is not touched here (it is used once, in 04_evaluate.py).

Models, each for the 10-class task (attack_cat) and the binary task (label):
    dummy    most-frequent class: the floor any model must beat
    logreg   multinomial logistic regression on log-scaled, standardised features
    tree     a single decision tree
    rf       Random Forest with tuned settings (models/best_params.json)
Extra Random Forests for Q3 (10-class only):
    rf_balanced  class_weight="balanced" (do rare classes improve?)
    rf_no_ttl    without sttl, dttl, ct_state_ttl (does the model rely on TTL artefacts?)

Tuning: if models/best_params.json does not exist (or --retune is given), a small
randomised search with 5-fold stratified CV runs on a seeded, stratified 40,000-row
subsample of the training set, scored by macro-F1. Later runs reuse the saved
settings, so regenerating the report does not repeat the search.

Outputs: models/*.joblib (models/rf_multi.joblib is also saved as models/pipeline.joblib
         for the pilot), models/best_params.json, models/feature_spec.json,
         outputs/tables/rf_search.csv (only when the search runs), outputs/train_log.json

Saved models are reused on later runs (same data, settings and seed give the same
model); --retrain refits them. Change the code or data? Run with --retrain.

Run: python scripts/03_train.py [--retune] [--retrain]
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
import config  # noqa: E402

TTL_FEATURES = ["sttl", "dttl", "ct_state_ttl"]
N_TREES = 200            # final forests
N_TREES_SEARCH = 100     # forests inside the search (faster; ranking is what matters)
SEARCH_ROWS = 40_000
SEARCH_SPACE = {
    "model__max_depth": [None, 20, 30],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", 0.3, 0.5],
}
SEARCH_ITERATIONS = 12
MAX_MODEL_MB = 95  # GitHub rejects files over 100 MB


def one_hot() -> OneHotEncoder:
    # Rare protocols (< 20 training rows) share one "infrequent" column, and values
    # never seen in training (e.g. state ACC/CLO in the test set) map to it too.
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                         sparse_output=False)


def tree_preprocessor(categorical: list[str]) -> ColumnTransformer:
    """Trees need no scaling: one-hot the categories, pass numbers through."""
    return ColumnTransformer([("cat", one_hot(), categorical)],
                             remainder="passthrough", verbose_feature_names_out=False)


def linear_preprocessor(categorical: list[str], numeric: list[str]) -> ColumnTransformer:
    """Logistic regression: counts and bytes are heavily skewed, so log1p, then standardise."""
    numeric_steps = Pipeline([("log1p", FunctionTransformer(np.log1p)),
                              ("scale", StandardScaler())])
    return ColumnTransformer([("cat", one_hot(), categorical),
                              ("num", numeric_steps, numeric)],
                             verbose_feature_names_out=False)


def make_pipeline(name: str, features: list[str], rf_params: dict) -> Pipeline:
    categorical = [c for c in config.CATEGORICAL_FEATURES if c in features]
    numeric = [c for c in features if c not in categorical]
    if name == "dummy":
        return Pipeline([("prep", tree_preprocessor(categorical)),
                         ("model", DummyClassifier(strategy="most_frequent"))])
    if name == "logreg":
        return Pipeline([("prep", linear_preprocessor(categorical, numeric)),
                         ("model", LogisticRegression(max_iter=2000))])
    if name == "tree":
        return Pipeline([("prep", tree_preprocessor(categorical)),
                         ("model", DecisionTreeClassifier(random_state=config.SEED))])
    # Random Forest and its Q3 variants
    params = {"n_estimators": N_TREES, "n_jobs": -1, "random_state": config.SEED,
              **rf_params}
    if name == "rf_balanced":
        params["class_weight"] = "balanced"
    return Pipeline([("prep", tree_preprocessor(categorical)),
                     ("model", RandomForestClassifier(**params))])


def tune_rf(X, y, features: list[str]) -> dict:
    """Randomised search on a stratified subsample; returns the best RF settings."""
    X_sub, _, y_sub, _ = train_test_split(X, y, train_size=SEARCH_ROWS, stratify=y,
                                          random_state=config.SEED)
    pipe = make_pipeline("rf", features, {"n_estimators": N_TREES_SEARCH, "n_jobs": 1})
    search = RandomizedSearchCV(
        pipe, SEARCH_SPACE, n_iter=SEARCH_ITERATIONS, scoring="f1_macro",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED),
        random_state=config.SEED, n_jobs=-1, refit=False)
    print(f"Tuning RF: {SEARCH_ITERATIONS} settings x 5 folds on {len(X_sub):,} rows ...")
    search.fit(X_sub, y_sub)

    results = (common.pd.DataFrame(search.cv_results_)
               [["params", "mean_test_score", "std_test_score", "rank_test_score"]]
               .sort_values("rank_test_score"))
    results["params"] = results["params"].map(
        lambda p: json.dumps({k.removeprefix("model__"): v for k, v in p.items()}))
    common.save_table(results.rename(columns={"mean_test_score": "cv_macro_f1",
                                              "std_test_score": "cv_macro_f1_sd"}),
                      "rf_search")
    best = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
    print(f"  best CV macro-F1 {search.best_score_:.4f} with {best}")
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retune", action="store_true",
                        help="run the hyperparameter search again (and refit every model)")
    parser.add_argument("--retrain", action="store_true",
                        help="refit every model even if a saved one exists")
    args = parser.parse_args()
    config.ensure_dirs()

    train = common.load_split("train")
    features = common.feature_columns(train)
    X = train[features]
    targets = {"multi": train[config.TARGET_MULTI], "binary": train[config.TARGET_BINARY]}

    if args.retune or not config.BEST_PARAMS_PATH.exists():
        best = tune_rf(X, targets["multi"], features)
        config.BEST_PARAMS_PATH.write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
    best = json.loads(config.BEST_PARAMS_PATH.read_text(encoding="utf-8"))
    print(f"RF settings: {best} with {N_TREES} trees")

    # (task, model name, feature list)
    jobs = [(task, name, features)
            for task in ("multi", "binary") for name in ("dummy", "logreg", "tree", "rf")]
    jobs += [("multi", "rf_balanced", features),
             ("multi", "rf_no_ttl", [f for f in features if f not in TTL_FEATURES])]

    log = {"rf_params": best, "n_trees": N_TREES, "models": {}}
    for task, name, cols in jobs:
        path = config.MODELS / f"{task}_{name}.joblib"
        if path.exists() and not (args.retrain or args.retune):
            # Same data, settings and seed give the same model, so reuse it.
            print(f"  {task:<6} {name:<12} reusing {path.name} (use --retrain to refit)")
            continue
        start = time.perf_counter()
        pipe = make_pipeline(name, cols, best)
        pipe.fit(X[cols], targets[task])
        seconds = time.perf_counter() - start
        joblib.dump(pipe, path, compress=3)
        size_mb = path.stat().st_size / 1e6
        log["models"][f"{task}_{name}"] = {"seconds": round(seconds, 1),
                                           "size_mb": round(size_mb, 1)}
        flag = "  (too large for GitHub!)" if size_mb > MAX_MODEL_MB else ""
        print(f"  {task:<6} {name:<12} trained in {seconds:6.1f}s, {size_mb:6.1f} MB{flag}")

    # The pilot and the app use the 10-class forest.
    shutil.copyfile(config.MODELS / "multi_rf.joblib", config.PIPELINE_PATH)
    spec = {"features": features, "categorical": config.CATEGORICAL_FEATURES,
            "classes": config.CLASS_ORDER}
    (config.MODELS / "feature_spec.json").write_text(json.dumps(spec, indent=2) + "\n",
                                                     encoding="utf-8")
    # Timings change between runs, so they are kept out of outputs/tables/ (checksummed).
    if log["models"]:
        (config.OUTPUTS / "train_log.json").write_text(json.dumps(log, indent=2) + "\n",
                                                       encoding="utf-8")


if __name__ == "__main__":
    main()
