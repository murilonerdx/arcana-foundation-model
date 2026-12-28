"""Bench statistics (arcana.stats). Synthetic rows only, stdlib + pytest, deterministic.
Run: python -m pytest tests -q"""
import json
import math
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arcana import stats

B = 2000  # fewer resamples keeps the suite fast; the CLI default is 10,000


def rows(scores, cat="enochiano", answers=None, prefix="it"):
    out = []
    for i, s in enumerate(scores):
        out.append({"id": f"{prefix}-{i:03d}", "category": cat, "type": "knowledge", "score": s,
                    "violation": False, "answer": (answers[i] if answers else "uma resposta curta")})
    return out


def test_percentile_interpolates():
    assert stats.percentile([0.0, 1.0], 0.5) == 0.5
    assert stats.percentile([1.0, 2.0, 3.0], 0.0) == 1.0
    assert stats.percentile([1.0, 2.0, 3.0], 1.0) == 3.0


def test_constant_scores_have_zero_width_ci():
    ci = stats.bootstrap_ci([0.7] * 30, b=B)
    assert ci["mean"] == pytest.approx(0.7)
    assert ci["ci_low"] == pytest.approx(0.7) and ci["ci_high"] == pytest.approx(0.7)
    assert ci["se"] == pytest.approx(0.0)


def test_summary_is_deterministic_and_complete():
    rs = rows([0.0, 0.5, 1.0, 0.25, 0.75] * 6,
              answers=["um dois tres", "quatro", "cinco seis", "sete", "oito nove dez onze"] * 6)
    rs[0]["violation"] = True
    rs[1]["category"] = "cabala"
    a = stats.summarize(rs, "x", b=B)
    b = stats.summarize(rs, "x", b=B)
    assert a == b
    assert a["n_items"] == 30
    assert a["ci95"][0] <= a["mean_score"] <= a["ci95"][1]
    assert a["violation_rate"] == pytest.approx(1 / 30, abs=1e-4)
    assert a["answer_words_median"] == 2.0
    assert set(a["by_category"]) == {"enochiano", "cabala"}


def test_cluster_regex_averages_variants_first():
    rs = rows([1.0, 0.0, 1.0, 0.0])
    for r, i in zip(rs, ["q1-a", "q1-b", "q2-a", "q2-b"]):
        r["id"] = i
    s = stats.summarize(rs, "x", b=B, pattern=re.compile(r"^(q\d+)"))
    assert s["n_clusters"] == 2
    assert s["mean_score"] == pytest.approx(0.5)
    assert s["ci95"] == [0.5, 0.5]


def test_paired_gate_promote_reject_no_decision():
    base = [0.2, 0.4, 0.3, 0.5, 0.1, 0.6, 0.2, 0.3] * 5
    up = [s + 0.1 + 0.05 * (i % 4) for i, s in enumerate(base)]
    down = [s - 0.1 - 0.05 * (i % 4) for i, s in enumerate(base)]
    mixed = [s + (0.3 if i % 2 else -0.3) for i, s in enumerate(base)]
    assert stats.paired(rows(base), rows(up), b=B)["gate"] == "promote"
    assert stats.paired(rows(base), rows(down), b=B)["gate"] == "reject"
    res = stats.paired(rows(base), rows(mixed), b=B)
    assert res["gate"] == "no_decision"
    assert res["ci95"][0] < 0 < res["ci95"][1]


def test_paired_excludes_general_category_from_gate():
    a = rows([0.3] * 20) + rows([0.9] * 20, cat="geral", prefix="g")
    b = rows([0.6] * 20) + rows([0.1] * 20, cat="geral", prefix="g")
    res = stats.paired(a, b, b=B, exclude_categories=("geral",))
    assert res["gate"] == "promote"
    assert res["gate_scope"]["n_items"] == 20
    assert res["by_category_exploratory"]["geral"]["in_gate"] is False
    assert res["by_category_exploratory"]["geral"]["mean_diff"] == pytest.approx(-0.8)
    assert stats.paired(a, b, b=B, exclude_categories=())["gate"] == "reject"


def test_paired_uses_only_shared_ids():
    a = rows([0.5] * 10)
    b = rows([0.6] * 12)
    res = stats.paired(a, b, b=B)
    assert res["n_shared"] == 10 and res["n_only_b"] == 2
    with pytest.raises(ValueError):
        stats.paired(rows([0.5], prefix="x"), rows([0.5], prefix="y"), b=B)


def test_length_bias_warning_when_longer_answers_score_higher():
    n = 20
    a = rows([0.2] * n, answers=["w"] * n)
    b = rows([0.2 + 0.03 * i for i in range(n)], answers=[" ".join(["w"] * (1 + i)) for i in range(n)])
    res = stats.paired(a, b, b=B)
    assert res["length_score_pearson_r"] == pytest.approx(1.0)
    assert res["length_bias_warning"] is True
    assert res["answer_words_mean_diff"] == pytest.approx(9.5)


def test_sign_flip_and_pearson_edge_cases():
    assert stats.sign_flip_p([0.0, 0.0, 0.0], b=100) == 1.0
    assert stats.sign_flip_p([0.5] * 30, b=500) < 0.01
    assert stats.pearson([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    assert stats.pearson([1.0, 2.0], [1.0, 2.0]) is None


def test_mde_matches_playbook_table():
    # docs/training/05-evaluation.md 2.4: binary, rho = 0 -> omega^2 = 0.48, MDE 0.159 at n = 149
    sd = math.sqrt(0.48)
    assert stats.mde(149, sd) == pytest.approx(0.159, abs=0.001)
    assert stats.mde(1000, sd) == pytest.approx(0.061, abs=0.001)
    assert 4180 <= stats.n_for_delta(0.03, sd) <= 4190
    assert stats.sd_diff_from(math.sqrt(0.24), 0.0) == pytest.approx(sd)
    with pytest.raises(ValueError):
        stats.mde(0, 0.3)


def test_cli_paired_and_ci_write_json(tmp_path, capsys):
    fa, fb = tmp_path / "a.json", tmp_path / "b.json"
    fa.write_text(json.dumps({"label": "base", "rows": rows([0.2, 0.3, 0.4] * 10)}), encoding="utf-8")
    fb.write_text(json.dumps({"label": "new", "rows": rows([0.5, 0.6, 0.7] * 10)}), encoding="utf-8")
    out = tmp_path / "p.json"
    assert stats.main(["paired", "--a", str(fa), "--b", str(fb), "--resamples", "500",
                       "--out", str(out)]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["gate"] == "promote" and res["a"] == "base" and res["b"] == "new"
    capsys.readouterr()  # drop the paired output
    assert stats.main(["ci", "--files", str(fa), str(fb), "--resamples", "500"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert [r["label"] for r in printed["results"]] == ["base", "new"]
    assert stats.main(["mde", "--n", "1000", "--sd-item", "0.49", "--rho", "0.6",
                       "--delta", "0.03"]) == 0
