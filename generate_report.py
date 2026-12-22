"""Rebuild everything with one line:  python generate_report.py

Runs the pipeline scripts in order, records the environment, renders
report/report.qmd to report/report.md and report/report.pdf with Quarto, then
checks that the result tables match the committed checksums (Week 7 method).

Options:
    --skip-pipeline     only re-render the report (fast, for editing text)
    --update-checksums  accept the current outputs as the new reference
                        (do this once, when the model is frozen)
    --strict            exit with an error if the checksums differ
"""

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import config

PIPELINE = [
    "scripts/01_prepare.py",
    "scripts/02_eda.py",
    "scripts/03_train.py",
    "scripts/04_evaluate.py",
]

# Packages whose versions go into session_info.txt.
PACKAGES = ["pandas", "numpy", "scikit-learn", "scipy", "duckdb", "matplotlib",
            "seaborn", "joblib", "openpyxl", "kagglehub", "ipykernel", "nbclient"]


def run_pipeline() -> None:
    for script in PIPELINE:
        print(f"\n=== {script} ===", flush=True)
        start = time.perf_counter()
        # sys.executable = the Python running this file, so the venv is reused.
        subprocess.run([sys.executable, script], cwd=config.ROOT, check=True)
        print(f"=== {script} done in {time.perf_counter() - start:.1f}s ===")


def write_session_info() -> None:
    lines = [
        f"generated_at_utc: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"python: {sys.version.split()[0]}",
        f"platform: {platform.platform()}",
        f"quarto: {quarto_version()}",
    ]
    for pkg in PACKAGES:
        try:
            lines.append(f"{pkg}: {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{pkg}: not installed")
    config.SESSION_INFO_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def locate_quarto() -> str | None:
    """Find Quarto on PATH, or in its default install folders.

    Terminals opened before Quarto was installed (including VS Code's, until VS
    Code restarts) do not see it on PATH, so also check the usual locations.
    Set QUARTO_PATH to the quarto executable to override.
    """
    override = os.environ.get("QUARTO_PATH")
    if override and Path(override).is_file():
        return override
    found = shutil.which("quarto")
    if found:
        return found
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Quarto/bin/quarto.exe",
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Quarto/bin/quarto.exe",
        Path("/Applications/quarto/bin/quarto"),  # macOS
        Path("/opt/quarto/bin/quarto"),           # Linux
    ]
    return next((str(p) for p in candidates if p.is_file()), None)


def find_quarto() -> str:
    quarto = locate_quarto()
    if quarto is None:
        sys.exit("Quarto was not found. Install it from https://quarto.org "
                 "(free), or set QUARTO_PATH to the quarto executable.")
    return quarto


def quarto_version() -> str:
    quarto = locate_quarto()
    if quarto is None:
        return "not found"
    out = subprocess.run([quarto, "--version"], capture_output=True, text=True)
    return out.stdout.strip()


def render_report() -> None:
    print("\n=== quarto render report/report.qmd ===", flush=True)
    # QUARTO_PYTHON makes Quarto run the report's code with this same Python (the venv).
    env = {**os.environ, "QUARTO_PYTHON": sys.executable}
    subprocess.run([find_quarto(), "render", str(config.REPORT_SOURCE)],
                   cwd=config.REPORT_DIR, env=env, check=True)
    for name in ("report.md", "report.pdf"):
        path = config.REPORT_DIR / name
        status = "ok" if path.exists() else "MISSING"
        print(f"  {status}: report/{name}")


def current_checksums() -> list[str]:
    """Hash the result tables, not the PDF (PDF bytes change with timestamps)."""
    files = sorted(config.TABLES.glob("*.csv"))
    if config.METRICS_PATH.exists():
        files.append(config.METRICS_PATH)
    lines = []
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(config.ROOT).as_posix()}")
    return lines


def check_checksums(update: bool, strict: bool) -> None:
    now = current_checksums()
    if not now:
        print("\nChecksums: no result tables yet, nothing to check.")
        return
    if update or not config.CHECKSUMS_PATH.exists():
        config.CHECKSUMS_PATH.write_text("\n".join(now) + "\n", encoding="utf-8")
        print(f"\nChecksums: reference written ({len(now)} files).")
        return
    reference = config.CHECKSUMS_PATH.read_text(encoding="utf-8").splitlines()
    if now == reference:
        print(f"\nChecksums: all {len(now)} result files match the reference.")
        return
    changed = sorted(set(now) ^ set(reference))
    print("\nChecksums: results differ from the reference:")
    for line in changed:
        print(f"  {line.split('  ', 1)[1]}")
    if strict:
        sys.exit(1)
    print("  (expected while the analysis is still changing; once the model is "
          "frozen, run with --update-checksums)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the analysis and report.")
    parser.add_argument("--skip-pipeline", action="store_true")
    parser.add_argument("--update-checksums", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    start = time.perf_counter()
    config.ensure_dirs()
    if not args.skip_pipeline:
        run_pipeline()
    write_session_info()
    render_report()
    check_checksums(args.update_checksums, args.strict)
    print(f"\nFinished in {time.perf_counter() - start:.0f}s.")


if __name__ == "__main__":
    main()
