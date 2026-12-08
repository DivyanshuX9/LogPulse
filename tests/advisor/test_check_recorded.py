import importlib.util
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


def load_script():
    spec = importlib.util.spec_from_file_location("p4_check_recorded", ROOT / "scripts" / "p4_check_recorded.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_questions_match_the_ask_page_chips(monkeypatch):
    script = load_script()
    monkeypatch.setattr(script.tools, "get_predictions", lambda d, s: [SimpleNamespace(component="R24")])
    assert script.demo_questions("bgl", "sample") == [
        "Why is R24 at risk and what should I do?", "What will fail next?",
        "Which alerts were false alarms?", "What caused the R24 incident?",
    ]
    monkeypatch.setattr(script.tools, "get_predictions", lambda d, s: [])
    assert script.demo_questions("openstack", "sample")[0] == "Why is nova-compute at risk and what should I do?"


def test_check_fails_when_any_answer_would_not_replay(monkeypatch, tmp_path):
    script = load_script()
    monkeypatch.setenv("LOGPULSE_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(script.tools, "get_predictions", lambda d, s: [])
    sources = iter(["recorded"] * 3 + ["deterministic"])
    monkeypatch.setattr(script, "answer_question", lambda q, d, s: SimpleNamespace(answer_source=next(sources)))
    assert script.main(["--datasets", "bgl"]) == 1
    monkeypatch.setattr(script, "answer_question", lambda q, d, s: SimpleNamespace(answer_source="recorded"))
    assert script.main(["--datasets", "bgl"]) == 0
