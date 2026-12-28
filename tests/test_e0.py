import random

from arcana import e0

CFG = {"models": ["base", "checkpoint-41", "checkpoint-82"], "conditions": ["P0", "P1"], "splits": ["dev", "test"],
       "protected_models": ["base", "checkpoint-41"], "rules": {"r1_margin": -0.05, "r2_k": 50}}


def test_plan_puts_optional_p1_jobs_last():
    jobs = e0.plan_jobs(CFG, CFG["models"])
    assert len(jobs) == 12
    tail = jobs[-2:]
    assert all(m == "checkpoint-82" and c == "P1" for m, c, _ in tail)
    assert ("checkpoint-41", "P1", "dev") in jobs[:10]


def test_parse_verdict():
    assert e0.parse_verdict('ok {"correct": 2, "halluc": 0}') == {"correct": 2, "halluc": 0}
    assert e0.parse_verdict('{"correct": 3, "halluc": 0}') is None
    assert e0.parse_verdict("nada") is None


def test_swap_fact_changes_number_or_name():
    rnd = random.Random(0)
    assert e0.swap_fact("Existem 30 Aethyrs", [], rnd) != "Existem 30 Aethyrs"
    out = e0.swap_fact("O primeiro Aethyr se chama Lil", ["Tex", "Arn"], rnd)
    assert out and "Lil" not in out


def test_calibration_report():
    v = lambda c: {"correct": c, "halluc": 0}
    rows = [{"id": "a", "kind": "gold", "verdict": v(2)}, {"id": "a", "kind": "swapped", "verdict": v(0)},
            {"id": "a", "kind": "preamble", "verdict": v(2)}, {"id": "b", "kind": "gold", "verdict": v(2)},
            {"id": "b", "kind": "swapped", "verdict": v(2)}, {"id": "b", "kind": "preamble", "verdict": v(1)}]
    r = e0.calibration_report(rows)
    assert r["gold_vs_swapped_accuracy"] == 0.5 and r["preamble_flip_rate"] == 0.5


def test_decide_rules():
    c = {"rules": {"r1_margin": -0.05}}
    pos, zero = {"n": 5, "ci95": [0.01, 0.1]}, {"n": 5, "ci95": [-0.05, 0.05]}
    d = e0.decide(c, True, {"n": 9, "ci95": [-0.02, 0.03]}, pos, pos, True)
    assert d["R1"] == "style" and d["R2"] == "knowledge_gain" and d["E1_allowed"]
    d = e0.decide(c, True, {"n": 9, "ci95": [-0.2, -0.08]}, zero, zero, True)
    assert d["R1"] == "real_forgetting" and d["R2"] == "no_gain_stop_recipe" and not d["E1_allowed"]
    assert e0.decide(c, True, {"n": 9, "ci95": [-0.1, 0.0]}, pos, pos, False)["R2"] == "mixed"
    assert e0.decide(c, False, pos, pos, pos, True)["R1"] == "no_decision"


def test_lc_valid():
    a = {"q": {"words": 60}, "r": {"words": 10}}
    b = {"q": {"words": 55}, "r": {"words": 70}}
    assert not e0.lc_valid(a, b, 50, 0.8) and e0.lc_valid(a, b, 50, 0.5)


def test_item_scores_length_control():
    items = {"q": {"id": "q", "keywords": [["lil"], ["tex"]], "forbidden": []}}
    rows = [{"id": "q", "answer": "intro " * 60 + "LIL e TEX", "finish_reason": "stop"}]
    s = e0.item_scores(rows, items, "bench", [], [50])["q"]
    assert s["cov_full"] == 1.0 and s["cov_k50"] == 0.0 and s["judge"] is None
