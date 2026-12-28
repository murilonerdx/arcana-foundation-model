"""arcana.probe: checkpoint listing, probe scoring and the gate decision (no GPU, no vLLM)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arcana import probe as pr


def _ck(root, name):
    d = root / name
    d.mkdir()
    (d / "adapter_config.json").write_text("{}", "utf-8")
    return d


def test_checkpoints_sorted_numerically_with_last_appended(tmp_path):
    for n in ("checkpoint-10", "checkpoint-2", "lora_last"):
        _ck(tmp_path, n)
    (tmp_path / "checkpoint-5").mkdir()  # no adapter: ignored
    names = [Path(p).name for p in pr.checkpoints(str(tmp_path))]
    assert names == ["checkpoint-2", "checkpoint-10", "lora_last"]


def test_score_probe_rewards_recall_of_keywords():
    item = {"id": "p1", "question": "q", "gold": "O selo de Quenmar tem 12 raios.", "keywords": [["quenmar"], ["raios"]],
            "forbidden": [], "forbidden_global": False, "format": "short", "category": "ENOCHIANO"}
    good, bad = pr.score_probe([item, item], ["Quenmar tem 12 raios.", "Não sei."])
    assert good["score"] > 0.9 and bad["score"] == 0.0


def test_gate_decision_rules():
    ok = {"mean_diff": 0.2, "ci95": [0.1, 0.3]}
    assert pr.gate_decision(ok, None, 0.15)["verdict"] == "PASS"
    assert pr.gate_decision({"mean_diff": 0.1, "ci95": [0.05, 0.15]}, None, 0.15)["verdict"] == "FAIL"
    assert pr.gate_decision({"mean_diff": 0.2, "ci95": [-0.01, 0.4]}, None, 0.15)["verdict"] == "FAIL"
    reg = {"mean_diff": -0.08, "ci95": [-0.15, 0.0]}
    d = pr.gate_decision(ok, reg, 0.15)
    assert d["verdict"] == "FAIL" and len(d["reasons"]) == 2


def test_save_summary_has_the_key_cmd_run_reads(tmp_path):
    # cmd_run reads save(...)["mean_score"]; a wrong key crashed the round-10 probe on Colab (KeyError: 'mean')
    rows = [{"id": f"q{i}", "category": "ENOCHIANO", "type": "knowledge", "score": float(i % 2), "violation": False,
             "answer": "texto de resposta"} for i in range(10)]
    summ = pr.save(tmp_path, "dev_base", rows, {"model": "m"})
    assert 0.0 <= summ["mean_score"] <= 1.0
    assert (tmp_path / "dev_base.json").exists()
