"""Helpers shared by the pipeline scripts, the pilot and the report.

- Loading the cleaned train/test tables from DuckDB (written by 01_prepare.py).
- Feature lists, so every model sees exactly the same columns.
- One chart style and one set of colours for every figure.

Colour rules (from the project's data-visualisation guidance):
- The 10 classes are never told apart by colour (too many hues to stay
  distinguishable); class names go on the axis instead.
- Comparisons of 2-3 models or conditions use the first three categorical
  slots in a fixed order: blue, orange, aqua.
- Magnitudes (confusion matrix) use one blue ramp, light to dark.
- Signed values (correlations, effect sizes) use blue <-> red with a grey middle.
"""

from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")  # write files only; no window needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import config  # noqa: E402

# --- Data ------------------------------------------------------------------

def connect(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    if not config.DUCKDB_PATH.exists():
        raise FileNotFoundError(
            f"{config.DUCKDB_PATH} not found. Run: python scripts/01_prepare.py")
    return duckdb.connect(str(config.DUCKDB_PATH), read_only=read_only)


def load_split(split: str) -> pd.DataFrame:
    """Return the cleaned 'train' or 'test' table as a DataFrame."""
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    with connect() as con:
        return con.sql(f"SELECT * FROM {split} ORDER BY id").df()


def load_model(path: Path):
    """Load a saved pipeline for prediction, on one thread.

    A Random Forest adds up its trees' votes in parallel threads in no fixed order,
    which changes probabilities in the 16th decimal place and can flip an exact tie
    between two classes. One thread makes predictions identical on every run.
    """
    import joblib

    pipe = joblib.load(path)
    if "n_jobs" in pipe.named_steps["model"].get_params():
        pipe.set_params(model__n_jobs=1)
    return pipe


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Every column except the row key and the two targets."""
    drop = {config.ID_COLUMN, config.TARGET_BINARY, config.TARGET_MULTI}
    return [c for c in df.columns if c not in drop]


def numeric_features(df: pd.DataFrame) -> list[str]:
    return [c for c in feature_columns(df) if c not in config.CATEGORICAL_FEATURES]


# --- Chart style -----------------------------------------------------------

INK = "#191919"          # primary text
INK_2 = "#666666"        # axis labels, ticks, legend
GRID = "#e7e7e7"         # hairline grid
AXIS = "#c2c2c2"         # baseline

SERIES = ["#257de0", "#f47230", "#00b894"]  # blue, orange, aqua (validated slots 1-3)
BAR = SERIES[0]

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#1757ac", "#84b9f3", "#efefef", "#f08a8a", "#b52b2c"])


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": config.FIG_DPI,
        "savefig.dpi": config.FIG_DPI,
        "figure.figsize": config.FIG_SIZE,
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "text.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2,
    })


def save_figure(fig: plt.Figure, name: str) -> Path:
    """Save at a fixed size and resolution so regenerated PNGs stay comparable."""
    path = config.FIGURES / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white",
                metadata={"Software": None})  # no version/time stamp in the file
    plt.close(fig)
    return path


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    path = config.TABLES / f"{name}.csv"
    df.to_csv(path, index=index, float_format="%.6g", lineterminator="\n")
    return path
