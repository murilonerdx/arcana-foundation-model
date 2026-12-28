import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arcana import audit as au

ITEMS = [{"id": f"q{i}", "category": "c", "question": f"pergunta numero {i} sobre aethyrs", "gold": "LIL e TEX",
          "keywords": [["lil"], ["tex"], ["trinta", "30"]]} for i in range(4)]


def test_length_artifact_vs_content_loss():
    long_a = "O sistema tem trinta Aethyrs. " + "palavra " * 60 + "O primeiro e LIL e o ultimo e TEX."
    rows_a = [{"id": "q0", "answer": long_a, "score": None}, {"id": "q1", "answer": "LIL e TEX, trinta.", "score": None}]
    rows_b = [{"id": "q0", "answer": "Sao trinta Aethyrs.", "score": None}, {"id": "q1", "answer": "Sao muitos.", "score": None}]
    rep = au.pair_audit(rows_a, rows_b, ITEMS, "v2", [])
    flags = {r["id"]: r["flag"] for r in rep["rows"]}
    assert flags["q0"] == "length_artifact_candidate"   # A's extra keywords lie beyond B's length
    assert flags["q1"] == "content_loss_candidate"      # A had them in as few words, B lost them
    assert rep["n_paired"] == 2 and "heuristic" in rep["note"]


def test_no_regression_and_truncation_proxy():
    rows_a = [{"id": "q2", "answer": "LIL.", "score": None}, {"id": "q3", "answer": "LIL TEX trinta.", "score": None}]
    rows_b = [{"id": "q2", "answer": "LIL e TEX.", "score": None}, {"id": "q3", "answer": "comeca em", "score": None}]
    rep = au.pair_audit(rows_a, rows_b, ITEMS, "v2", [], cap_words=1)
    flags = {r["id"]: r["flag"] for r in rep["rows"]}
    assert flags["q2"] == "no_regression"
    assert flags["q3"] == "truncated_at_max_tokens"
    assert au.ends_mid_sentence("texto cortado no") and not au.ends_mid_sentence("frase completa.")


def test_data_audit_kinds_dups_and_overlap():
    train = [{"text": "Pergunta: x\nResposta: LIL e o primeiro Aethyr", "kind": "entry"},
             {"text": "Pergunta: x\nResposta: LIL e o primeiro Aethyr", "kind": "entry"},
             {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "curta"}],
              "kind": "chat_qa"},
             {"text": "pergunta numero 1 sobre aethyrs com mais texto aqui e ali", "kind": "lesson"}]
    rep = au.data_audit(train, {"probe": ITEMS})
    assert rep["by_kind"]["chat_qa"]["answers_le_15_words"] == 1.0
    assert rep["duplicates"]["exact_dup_records"] == 1
    assert rep["eval_overlap"]["probe"]["items"] == 4


def test_review_sheet_is_blinded(tmp_path):
    rows_a = [{"id": f"q{i}", "answer": "LIL TEX trinta.", "score": None} for i in range(4)]
    rows_b = [{"id": f"q{i}", "answer": "nada." if i % 2 else "LIL TEX trinta.", "score": None} for i in range(4)]
    rep = au.pair_audit(rows_a, rows_b, ITEMS, "v2", [])
    n = au.write_review(rep["rows"], {r["id"]: r for r in rows_a}, {r["id"]: r for r in rows_b},
                        {i["id"]: i for i in ITEMS}, 4, 1, str(tmp_path / "r.csv"), str(tmp_path / "k.json"))
    sheet = (tmp_path / "r.csv").read_text(encoding="utf-8")
    assert n == 4 and "base" not in sheet and "checkpoint" not in sheet
    assert set(json.loads((tmp_path / "k.json").read_text())["0"]) == {"id", "answer_1", "flag"}
