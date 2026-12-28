"""Bench v3 builder and scorer (arcana.benchv3). Synthetic fixtures and a fake teacher only: no model,
no network, no corpus data. Run (Colab/CI, not the owner's PC): python -m pytest tests/test_benchv3.py -q"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arcana import benchv3 as b
from arcana.evaluate import score_item


# ---------------------------------------------------------------- fixtures
def alpha(i: int) -> str:
    s = ""
    i += 26
    while i:
        i, r = divmod(i, 26)
        s = "abcdefghijklmnopqrstuvwxyz"[r] + s
    return s


FILLER = "Esta seção trata de símbolos e correspondências variadas, sem datas nem números. " * 5
LABELS = (["OCULTISMO/CABALA"], ["ENOCHIANO", "ENOCHIANO/AETHYRS"], ["OCULTISMO/ALQUIMIA"])


def make_corpus(tmp_path: Path, n_docs: int = 36, per_doc: int = 4) -> tuple[Path, list[str]]:
    rows, k = [], 0
    for d in range(n_docs):
        doc = f"doc{d:03d}"
        for j in range(per_doc):
            name, n = f"Zarnok{alpha(k)}", 7 + k
            text = f"O sistema {name} descreve {n} portais segundo a tradição. "
            if j == 0:
                text += f"A autoria do tratado {name} é incerta e debatida. "
            rows.append({"doc_id": doc, "rel_path": f"x/{doc}.pdf", "page": j + 1, "quality": 0.95,
                         "categories": LABELS[d % 3], "text": text + FILLER})
            k += 1
    rag = tmp_path / "rag"
    rag.mkdir()
    (rag / "chunks.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    heldout = [f"doc{d:03d}" for d in (0, 1, 2, 9, 10, 11)]  # every category
    (tmp_path / "heldout_docs.txt").write_text("# quarantined\n" + "\n".join(f"{h}\tbook" for h in heldout),
                                               encoding="utf-8")
    return rag, heldout


class FakeTeacher:
    """Writes grounded items from the synthetic chunk; answers SIM to every self-check."""

    def __init__(self):
        self.calls = 0

    def generate(self, prompts, max_tokens=700, temperature=0.0):
        out = []
        for p in prompts:
            self.calls += 1
            if p.rstrip().endswith("SIM ou NAO."):
                out.append("SIM")
                continue
            name, n = re.search(r"O sistema (Zarnok\w+) descreve (\d+) portais", p).groups()
            n = int(n)
            fmt = re.search(r"\[FORMATO:(\w+)\]", p).group(1)
            q = f"Quantos portais descreve o sistema {name}?"
            if fmt == "short":
                obj = {"question": q, "gold": f"São {n} portais.", "keywords": [[str(n)]],
                       "forbidden": [["mil portais"]], "answerable": True}
            elif fmt == "mcq":
                obj = {"question": q, "correct": f"{n} portais", "gold": f"São {n} portais.", "answerable": True,
                       "distractors": [f"{n + 101} portais", f"{n + 202} portais", f"{n + 303} portais"]}
            elif fmt == "tf":
                truth = '"truth": true' in p
                obj = {"statement": f"O sistema {name} descreve {n if truth else n + 500} portais.", "truth": truth,
                       "correction": f"O sistema {name} descreve {n} portais.", "answerable": True}
            else:
                obj = {"question": f"Quem escreveu o tratado {name}?", "gold": f"A autoria do tratado {name} é incerta.",
                       "keywords": [["incerta", "desconhecida"]], "answerable": True}
            out.append("```json\n" + json.dumps(obj, ensure_ascii=False) + "\n```")
        return out


def gen_args(tmp_path, rag, **kw):
    only = {"cabala": 1, "enochiano": 1, "alquimia": 1}
    weights = ",".join(f"{c}={only.get(c, 0)}" for c in b.DEFAULT_CAT_WEIGHTS)
    a = {"rag": str(rag), "catalog": [], "heldout_list": str(tmp_path / "heldout_docs.txt"), "out": str(tmp_path / "drafts"),
         "teacher": "fake", "backend": "mock", "max_model_len": 4096, "test": 24, "dev": 6, "heldout": 6, "weights": weights,
         "type_weights": None, "oversample": 3.0, "per_doc": 4, "mcq_share": 0.4, "min_quality": 0.7, "aliases": None,
         "max_copy_run": 12, "dedupe_threshold": 0.5, "no_self_check": False, "batch": 16, "temperature": 0.0, "seed": 7}
    a.update(kw)
    return SimpleNamespace(**a)


def all_drafts(d: Path) -> list[dict]:
    return [it for sp in b.SPLITS for it in b.read_jsonl(d / f"drafts_{sp}.jsonl")]


# ---------------------------------------------------------------- split by document
def test_assign_doc_splits_heldout_only_and_deterministic():
    docs = [f"d{i}" for i in range(400)]
    held = {"d1", "d5", "d9"}
    s1 = b.assign_doc_splits(docs, held, {"test": 1000, "dev": 300}, seed=3)
    s2 = b.assign_doc_splits(list(reversed(docs)), held, {"test": 1000, "dev": 300}, seed=3)
    assert s1 == s2
    assert {d for d, s in s1.items() if s == "heldout"} == held
    dev_share = sum(s == "dev" for s in s1.values()) / (len(docs) - len(held))
    assert 0.12 < dev_share < 0.35  # expected 300/1300 = 0.23


def test_check_split_disjoint_flags_leaks():
    ok = [{"split": "test", "source": {"doc_id": "a"}}, {"split": "heldout", "source": {"doc_id": "h"}}]
    assert b.check_split_disjoint(ok, {"h"}) == []
    leak = ok + [{"split": "dev", "source": {"doc_id": "a"}}]
    assert b.check_split_disjoint(leak, {"h"})
    wrong = [{"split": "test", "source": {"doc_id": "h"}}]
    assert b.check_split_disjoint(wrong, {"h"})


def test_read_heldout_list_ignores_comments_and_columns(tmp_path):
    p = tmp_path / "h.txt"
    p.write_text("# header\nabc\tTitle\n\n  def  # note\n", encoding="utf-8")
    assert b.read_heldout_list(str(p)) == {"abc", "def"}


def test_allocate_sums_exactly():
    got = b.allocate(1000, b.DEFAULT_CAT_WEIGHTS)
    assert sum(got.values()) == 1000 and got["geral"] == 0
    assert sum(b.allocate(7, {"a": 1, "b": 1, "c": 1}).values()) == 7


def test_bench_category_mapping():
    assert b.bench_category({"categories": ["ENOCHIANO", "ENOCHIANO/LIBER_LOAGAETH"], "text": ""}) == "liber_loagaeth"
    assert b.bench_category({"categories": ["OCULTISMO/GOETIA"], "text": ""}) == "grimorios"
    assert b.bench_category({"categories": ["OCULTISMO/GOLDEN_DAWN"], "text": "Os Arcanos Maiores do tarot"}) == "taro"
    assert b.bench_category({"categories": ["HISTORIA/FILOSOFIA"], "text": ""}) == "metodo"


# ---------------------------------------------------------------- MCQ
def test_place_mcq_and_balance():
    import random

    opts, ans = b.place_mcq("certo", ["x", "y", "z"], "C", random.Random(0))
    assert ans == "C" and opts["C"] == "certo" and sorted(opts) == list("ABCD")
    items = [{"format": "mcq", "correct": f"c{i}", "distractors": ["x", "y", "z"]} for i in range(41)]
    b.balance_mcq(items, seed=1)
    counts = b.letter_counts(items)
    assert max(counts.values()) - min(counts.values()) <= 1
    assert all(it["options"][it["answer"]] == it["correct"] for it in items)
    again = [{"format": "mcq", "correct": f"c{i}", "distractors": ["x", "y", "z"]} for i in range(41)]
    assert [i["answer"] for i in b.balance_mcq(again, seed=1)] == [i["answer"] for i in items]


# ---------------------------------------------------------------- parsers and scoring
@pytest.mark.parametrize("ans,exp", [
    ("Resposta: B", "B"), ("A resposta correta é a alternativa C.", "C"), ("**D)** porque ...", "D"),
    ("B. Trinta Aethyrs.", "B"), ("A alquimia é...", None), ("<think>talvez A</think>Alternativa: A", "A"),
    ("Não é a A; a resposta correta é C", "C"), ("São trinta, como em 30 Aethyrs", "B"),
])
def test_parse_mcq(ans, exp):
    opts = {"A": "49 Aethyrs", "B": "30 Aethyrs", "C": "7 Aethyrs", "D": "91 Aethyrs"}
    assert b.parse_mcq(ans, opts) == exp


@pytest.mark.parametrize("ans,exp", [
    ("Falso. São 30.", False), ("Verdadeiro, conforme a tradição.", True), ("Isso não é verdade.", False),
    ("A afirmação está correta.", True), ("A afirmação não está correta.", False),
    ("A premissa é falsa: ...", False), ("Depende.", None),
])
def test_parse_tf(ans, exp):
    assert b.parse_tf(ans) is exp if exp is None else b.parse_tf(ans) == exp


def test_score_short_compatible_and_length_normalized():
    it = {"format": "short", "question": "Quantos Aethyrs?", "gold": "São 30 Aethyrs, de LIL a TEX.",
          "keywords": [["30", "trinta"], ["lil"], ["tex"]], "forbidden": [["49 aethyrs"]]}
    short = "São 30 Aethyrs: LIL é o primeiro e TEX o último."
    assert b.score_v3(it, short)["score"] == score_item(it, short)["score"] == 1.0
    padded = short + " " + "palavra " * 400
    s = b.score_v3(it, padded)
    assert s["coverage"] == 1.0 and s["score"] < 0.4 and s["length_factor"] < 1
    assert score_item(it, padded)["score"] == 1.0  # the old scorer rewarded the padding
    assert b.score_v3(it, short + " Alguns dizem 49 Aethyrs.")["score"] == 0.0
    assert b.score_v3(it, "LIL apenas.")["score"] == pytest.approx(1 / 3, abs=1e-3)


def test_score_global_forbidden_and_mcq_tf():
    it = {"format": "short", "gold": "x", "keywords": [["dee"]], "forbidden": [], "forbidden_global": True}
    assert b.score_v3(it, "dee e o erro global", [["erro global"]])["score"] == 0.0
    mcq = {"format": "mcq", "answer": "B", "options": {"A": "a", "B": "b", "C": "c", "D": "d"}}
    assert b.score_v3(mcq, "Resposta: B")["score"] == 1.0
    assert b.score_v3(mcq, "Resposta: A")["score"] == 0.0
    assert b.score_v3(mcq, "não sei")["format_ok"] == 0.0
    tf = {"format": "tf", "answer": False, "gold": "c"}
    assert b.score_v3(tf, "Falso: na verdade são 30.")["score"] == 1.0
    assert b.score_v3(tf, "Verdadeiro.")["score"] == 0.0


def test_score_uncertainty_rewards_hedging():
    it = {"format": "uncertainty", "gold": "A autoria é incerta; as fontes divergem.", "keywords": [["autoria"]],
          "forbidden": []}
    hedged = b.score_v3(it, "Não se sabe ao certo: a autoria é discutida e as fontes divergem.")
    confident = b.score_v3(it, "A autoria é de um único mestre, com certeza absoluta.")
    assert hedged["hedge"] and not confident["hedge"]
    assert hedged["score"] == 1.0 and confident["score"] == pytest.approx(0.4)


def test_judge_hook_only_as_fallback():
    it = {"format": "short", "question": "q", "gold": "g", "keywords": [["trinta"]], "forbidden": []}
    calls = []

    def judge(item, answer):
        calls.append(answer)
        return 0.5

    assert b.score_v3(it, "trinta", judge=judge)["score"] == 1.0 and not calls
    r = b.score_v3(it, "três dezenas", judge=judge)
    assert r["judged"] and r["score"] == 0.5 and calls == ["três dezenas"]


# ---------------------------------------------------------------- filters
def test_dedupe_near_duplicates():
    items = [{"question": "Quantos Aethyrs existem no sistema enoquiano descrito nos diários e quais são seus nomes?"},
             {"question": "Quantos Aethyrs existem no sistema enoquiano descrito nos diários e quais são os nomes?"},
             {"question": "Qual é a ordem das dez sefirot na Árvore da Vida segundo a Cabala hermética?"},
             {"question": "Quais são os nomes seus no sistema enoquiano Aethyrs existem quantos diários descrito?"}]
    kept, dropped = b.dedupe(items)
    assert [k["question"] for k in kept] == [items[0]["question"], items[2]["question"]]
    assert len(dropped) == 2  # one by 8-gram Jaccard, one by identical content-token set


def test_grounding_check():
    chunk = "Os diários registram 30 Aethyrs, do primeiro, LIL, ao último, TEX, recebidos em 1584."
    assert b.ungrounded("São 30 Aethyrs, de LIL a TEX.", chunk) == []
    assert b.ungrounded("Foram recebidos em 1587.", chunk) == ["1587"]
    assert b.ungrounded("São 30, segundo Zorvath.", chunk) == ["Zorvath"]
    assert b.ungrounded("O primeiro é Lil, depois vem Aires.", chunk, {"Aethyrs": ["Aires"]}) == []
    assert b.grounding_terms("Hermes é citado.") == []  # sentence-initial capital is skipped


def test_answer_in_question_and_copy_limits():
    assert b.answer_in_question("Por que os 30 Aethyrs começam em LIL?", "São 30, começando em LIL.",
                                [["30"], ["lil"]])
    assert not b.answer_in_question("Quantos Aethyrs existem?", "São 30 Aethyrs.", [["30", "trinta"]])
    a = "um dois tres quatro cinco seis sete oito nove dez onze doze treze"
    assert b.longest_shared_run(a, "zero " + a + " fim") == 13
    ex = b.excerpt(" ".join(f"w{i}" for i in range(200)) + " alvo especial aqui", "alvo especial")
    assert len(ex.split()) <= b.MAX_EXCERPT_WORDS and "alvo" in ex


def test_build_draft_rejects():
    job = {"job_id": "j", "split": "test", "category": "cabala", "type": "trap", "format": "tf", "tf_truth": False,
           "chunk": {"doc_id": "d", "page": 1, "text": "t"}}
    assert b.build_draft(job, None) == (None, "unparsable")
    assert b.build_draft(job, {"answerable": False}) == (None, "teacher_unanswerable")
    assert b.build_draft(job, {"statement": "x", "truth": True, "correction": "y"})[1] == "tf_truth_mismatch"
    it, why = b.build_draft(job, {"statement": "Uma afirmação errada.", "truth": False, "correction": "y"})
    assert why is None and it["answer"] is False and it["question"].startswith("Verdadeiro ou falso:")


# ---------------------------------------------------------------- end to end with the fake teacher
def test_generate_review_freeze_end_to_end(tmp_path):
    rag, heldout = make_corpus(tmp_path)
    teacher = FakeTeacher()
    assert b.cmd_generate(gen_args(tmp_path, rag), backend=teacher) == 0
    d = tmp_path / "drafts"
    items = all_drafts(d)
    man = json.loads((d / "generate_manifest.json").read_text(encoding="utf-8"))
    assert Counter(it["split"] for it in items) == Counter({"test": 24, "dev": 6, "heldout": 6})
    assert b.check_split_disjoint(items, set(heldout)) == []
    assert {it["source"]["doc_id"] for it in items if it["split"] == "heldout"} <= set(heldout)
    assert not {it["source"]["doc_id"] for it in items if it["split"] != "heldout"} & set(heldout)
    for sp in b.SPLITS:
        c = b.letter_counts([it for it in items if it["split"] == sp])
        assert max(c.values()) - min(c.values()) <= 1
    assert {it["format"] for it in items} >= {"short", "mcq", "tf"}
    assert all(len(it["excerpt"].split()) <= b.MAX_EXCERPT_WORDS for it in items)
    fps = b.read_jsonl(d / "fingerprints.jsonl")
    assert len(fps) == len(items) and all(f["ngram8"] for f in fps)
    assert man["files"]["drafts_test.jsonl"]["n"] == 24

    # resumable: a second run reuses the caches and calls the teacher no more
    before = teacher.calls
    b.cmd_generate(gen_args(tmp_path, rag), backend=teacher)
    assert teacher.calls == before

    # review export -> owner decisions -> freeze
    assert b.cmd_review_export(SimpleNamespace(drafts=str(d), csv=None, md=None)) == 0
    with (d / "review.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert set(b.REVIEW_COLS) == set(rows[0])
    for r in rows:
        r["decision"] = "approve"
    rows[0]["decision"] = "reject"
    rows[1]["decision"] = "edit"
    rows[1]["edit_question"] = rows[1]["question"].rstrip("?") + " segundo a tradição?"
    with (d / "review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=b.REVIEW_COLS)
        w.writeheader()
        w.writerows(rows)
    out = tmp_path / "benchmarks" / "v3"
    ia = SimpleNamespace(drafts=str(d), review=str(d / "review.csv"), out=str(out), version="v3",
                         global_forbidden="", allow_undecided=False, seed=7)
    assert b.cmd_review_import(ia) == 0
    frozen = [it for sp in b.SPLITS for it in b.read_jsonl(out / f"{sp}.jsonl")]
    fman = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert len(frozen) == len(items) - 1 and fman["review"] == {"approved": len(items) - 2, "rejected": 1, "edited": 1}
    for sp in b.SPLITS:
        assert fman["files"][f"{sp}.jsonl"]["sha256"] == b.sha256_file(out / f"{sp}.jsonl")
    assert all("excerpt" not in it and it["canary"] == fman["canary"] and not b.validate_item(it) for it in frozen)
    assert len({it["id"] for it in frozen}) == len(frozen)
    with pytest.raises(SystemExit):  # frozen = never overwritten
        b.cmd_review_import(ia)


def test_review_import_requires_all_decisions(tmp_path):
    rag, _ = make_corpus(tmp_path)
    b.cmd_generate(gen_args(tmp_path, rag), backend=FakeTeacher())
    d = tmp_path / "drafts"
    b.cmd_review_export(SimpleNamespace(drafts=str(d), csv=None, md=None))
    ia = SimpleNamespace(drafts=str(d), review=str(d / "review.csv"), out=str(tmp_path / "v3"), version="v3",
                         global_forbidden="", allow_undecided=False, seed=7)
    with pytest.raises(SystemExit):
        b.cmd_review_import(ia)


def test_generate_requires_heldout_list(tmp_path):
    rag, _ = make_corpus(tmp_path, n_docs=6)
    with pytest.raises(SystemExit):
        b.cmd_generate(gen_args(tmp_path, rag, heldout_list=None), backend=FakeTeacher())


def test_ngram_hashes_stable_and_folded():
    assert b.ngram_hashes("Árvore da Vida tem dez sefirot e vinte e dois caminhos", 8) == \
        b.ngram_hashes("arvore da vida TEM dez sefirot e vinte e dois caminhos", 8)
    assert b.ngram_hashes("curto demais", 8) == []
