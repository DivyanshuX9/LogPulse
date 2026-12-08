import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_builder():
    spec = importlib.util.spec_from_file_location("build_hf_space", ROOT / "scripts" / "build_hf_space.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_space_ships_recorded_answers(tmp_path, monkeypatch):
    builder = load_builder()
    root = tmp_path / "repo"
    for rel in ("deploy/hf-space", "logpulse", "data/processed/sample", "outputs/sample", "outputs/llm_cache"):
        (root / rel).mkdir(parents=True)
    (root / "deploy/hf-space/Dockerfile").write_text("FROM python:3.11-slim\n")
    (root / "pyproject.toml").write_text("[project]\nname='logpulse'\n")
    (root / "outputs/sample/predictions.json").write_text("[]")
    (root / "outputs/llm_cache/abc.json").write_text('{"content": "answer"}')
    monkeypatch.setattr(builder, "ROOT", root)
    monkeypatch.setattr(builder, "OUT", tmp_path / "out")
    out = builder.build()
    assert (out / "outputs/llm_cache/abc.json").read_text() == '{"content": "answer"}'
    assert (out / "outputs/sample/predictions.json").exists()
