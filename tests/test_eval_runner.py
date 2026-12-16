from pathlib import Path

from eval.build_cases import build
from eval.run_eval import run

CASES = Path(__file__).resolve().parents[1] / "eval" / "synthetic_four_memory_cases.jsonl"


def test_one_hundred_synthetic_cases_pass_offline(monkeypatch):
    if not CASES.is_file() or sum(1 for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()) != 100:
        from eval.build_cases import main as rebuild
        rebuild()
    report = run(CASES)
    assert report["cases"] == 100
    assert report["failed"] == 0
    assert report["providers_called"] is False
    assert report["gpu"] is False
    families = {row["family"] for row in build()}
    assert "hybrid_retrieval" in families
    assert "transformer_weights" in families
