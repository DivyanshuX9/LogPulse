"""Prepare sample processed data and saved agent outputs for Render (or local API testing).

1. Extracts logpulse_sample_H1.zip into data/processed/ (creating data/processed/sample/{bgl,openstack}/).
2. Runs the LogPulse pipeline (profile, analyze, replay, scorecard, report) for both sample datasets
   with LOGPULSE_LLM_MODE=off so outputs/sample/ is ready for the FastAPI server.
"""
from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = ROOT / "logpulse_sample_H1.zip"
DATA_PROCESSED = ROOT / "data" / "processed"
DATASETS = ("bgl", "openstack")


def extract_sample_data() -> None:
    if all((DATA_PROCESSED / "sample" / ds / "events.parquet").is_file() for ds in DATASETS):
        print("Sample parquet data already present under data/processed/sample/.")
        return
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"Missing sample archive: {ZIP_PATH}")
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        zf.extractall(DATA_PROCESSED)
    print(f"Extracted {ZIP_PATH.name} -> {DATA_PROCESSED}")


def run_step(args: list[str], env: dict[str, str]) -> None:
    cmd = [sys.executable, "-m", *args]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def build_sample_outputs() -> None:
    env = os.environ.copy()
    env.setdefault("LOGPULSE_LLM_MODE", "off")
    env.setdefault("PYTHONUNBUFFERED", "1")

    run_step(["logpulse.data.profile", "--dataset", "all", "--source", "sample"], env)
    for ds in DATASETS:
        run_step(["logpulse", "analyze", "--dataset", ds, "--source", "sample", "--no-llm"], env)
        run_step(["logpulse", "replay", "--dataset", ds, "--source", "sample"], env)
        run_step(["logpulse", "scorecard", "--dataset", ds, "--source", "sample"], env)
        run_step(["logpulse", "report", "--dataset", ds, "--source", "sample"], env)


def main() -> None:
    extract_sample_data()
    build_sample_outputs()
    print("Render backend sample data and outputs are ready.")


if __name__ == "__main__":
    main()
