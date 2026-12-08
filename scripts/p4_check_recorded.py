"""Record and verify the demo's Gemini answers (Person 4).

    python scripts/p4_check_recorded.py --record    # ask the demo questions live (needs GEMINI_API_KEY), then verify
    python scripts/p4_check_recorded.py             # verify only: every demo question must replay from the cache

A recorded answer is keyed by a hash of the exact prompt (the question text plus the facts read from outputs/) and
GEMINI_MODEL. Re-running the pipeline, changing a prompt or a contract, or switching model all change the hash, and
then recorded mode quietly falls back to deterministic text. So: freeze the outputs, record, run this check, and run
it again after anything touches outputs/. Exit code 1 if any demo question would not replay.

The questions are the Ask page's suggestion chips (web/src/pages/Ask.tsx), built the same way from predictions.json.
In the demo, click the chips or type the questions exactly.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import dotenv_values  # noqa: E402

from logpulse.agents.advisor import tools  # noqa: E402
from logpulse.agents.advisor.qa import answer_question  # noqa: E402
from logpulse.config import DATASETS, GEMINI_MODEL, SOURCES  # noqa: E402
from logpulse.llm.client import _cache_dir, api_key_for  # noqa: E402

FALLBACK_COMPONENT = {"bgl": "R03", "openstack": "nova-compute"}


def demo_questions(dataset: str, source: str) -> list[str]:
    """Same four questions as the Ask page's suggestion chips."""
    predictions = tools.get_predictions(dataset, source)
    top = predictions[0].component if predictions else FALLBACK_COMPONENT[dataset]
    return [
        f"Why is {top} at risk and what should I do?",
        "What will fail next?",
        "Which alerts were false alarms?",
        f"What caused the {top} incident?",
    ]


def ask_all(mode: str, datasets: list[str], source: str, extra: list[str]) -> list[tuple[str, str, str]]:
    os.environ["LOGPULSE_LLM_MODE"] = mode
    rows = []
    for dataset in datasets:
        for question in demo_questions(dataset, source) + extra:
            rows.append((dataset, question, answer_question(question, dataset, source).answer_source))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--record", action="store_true", help="ask live first, so Gemini's answers are cached")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    ap.add_argument("--source", choices=SOURCES, default="sample")
    ap.add_argument("--question", action="append", default=[], help="extra question to record/check (repeatable)")
    args = ap.parse_args(argv)

    settings = dotenv_values(ROOT / ".env")
    model = os.environ.get("GEMINI_MODEL", settings.get("GEMINI_MODEL")) or GEMINI_MODEL
    cache = _cache_dir(settings.get("LOGPULSE_OUTPUT_DIR"))
    print(f"model {model} · cache {cache} · source {args.source}")

    if args.record:
        key, name = api_key_for("advisor")      # the Q&A graph runs as the advisor agent
        if not key:
            print("No Gemini key: set GEMINI_API_KEY (or GEMINI_API_KEY_ADVISOR) in .env, then retry.")
            return 2
        print(f"Recording with {name} ...")
        for dataset, question, source in ask_all("live", args.datasets, args.source, args.question):
            note = "" if source == "live" else "  <- Gemini failed or gave no valid citation: nothing usable recorded"
            print(f"  [{dataset}] {question}: {source}{note}")

    print("Checking recorded mode ...")
    misses = 0
    for dataset, question, source in ask_all("recorded", args.datasets, args.source, args.question):
        ok = source == "recorded"
        misses += not ok
        print(f"  {'OK  ' if ok else 'MISS'} [{dataset}] {question}" + ("" if ok else f" (would show {source} text)"))
    files = len(list(cache.glob("*.json"))) if cache.is_dir() else 0
    if misses:
        print(f"{misses} question(s) would fall back to deterministic text ({files} cached replies). "
              "Re-record after the outputs are final: python scripts/p4_check_recorded.py --record")
        return 1
    print(f"All demo questions replay from the cache ({files} cached replies). "
          "Set LOGPULSE_LLM_MODE=recorded for the demo.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
