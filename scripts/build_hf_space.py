"""Assemble (and optionally upload) the Hugging Face Docker Space that hosts the LogPulse API.

    python scripts/build_hf_space.py                         # -> build/hf-space/
    python scripts/build_hf_space.py --upload USER/SPACE     # also upload (after `hf auth login`)

The Space gets: deploy/hf-space/{Dockerfile,README.md,requirements.txt}, pyproject.toml, logpulse/,
data/processed/sample/ (processed parquet) and outputs/sample/ (the agents' saved results). Run the pipeline
(`logpulse analyze`, replay, scorecard, report) first so outputs/sample is current. No .env or keys are copied:
set GEMINI_API_KEY as a Space secret instead.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "hf-space"
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", ".env", ".env.*", "llm_cache")


def build() -> Path:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for f in (ROOT / "deploy" / "hf-space").iterdir():
        shutil.copy2(f, OUT / f.name)
    shutil.copy2(ROOT / "pyproject.toml", OUT / "pyproject.toml")
    shutil.copytree(ROOT / "logpulse", OUT / "logpulse", ignore=SKIP)
    for rel in ("data/processed/sample", "outputs/sample"):
        src = ROOT / rel
        if not src.exists():
            sys.exit(f"missing {rel}: build the sample data and run the pipeline first")
        shutil.copytree(src, OUT / rel, ignore=SKIP)
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"Space folder ready: {OUT} ({size:.1f} MB)")
    return OUT


def upload(repo_id: str, folder: Path) -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError:
        sys.exit("pip install huggingface_hub, then run `hf auth login` and retry")
    api = HfApi()
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=str(folder),
                      commit_message="Deploy LogPulse API", delete_patterns=["*"])
    print(f"Uploaded. Build logs: https://huggingface.co/spaces/{repo_id}")
    print(f"API base URL: https://{repo_id.replace('/', '-').replace('_', '-').lower()}.hf.space")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--upload", metavar="USER/SPACE", help="Hugging Face Space id to create/update")
    args = ap.parse_args()
    folder = build()
    if args.upload:
        upload(args.upload, folder)


if __name__ == "__main__":
    main()
