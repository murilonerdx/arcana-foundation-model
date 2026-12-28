"""Train/eval decontamination (arcana.decontam). Synthetic text only, stdlib + pytest, deterministic.
Run: python -m pytest tests -q"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arcana import decontam as dc

# 16 tokens after normalization
Q_LONG = "Quantas portas simbólicas existem no castelo imaginário do exemplo sintético e qual é a primeira delas?"
Q_SIX = "Qual é a cor da porta?"  # 6 tokens: matched as one whole-question gram
Q_TINY = "O que é isso?"  # 4 tokens: too short to check
REF = "O castelo imaginário tem sete portas e a primeira delas"

BENCH = [
    {"id": "syn-001", "category": "teste", "type": "knowledge", "question": Q_LONG,
     "reference_points": [REF], "keywords": [["sete"]], "forbidden": [["nove portas"]]},
    {"id": "syn-002", "category": "teste", "type": "knowledge", "question": Q_SIX,
     "reference_points": ["azul"], "keywords": [["azul"]], "forbidden": []},
    {"id": "syn-003", "category": "teste", "type": "knowledge", "question": Q_TINY,
     "reference_points": [], "keywords": [], "forbidden": []},
]

LEAK_VERBATIM = {"id": "r1", "text": "Exercício de revisão. " + Q_LONG + " Resposta: sete portas."}
FACT_ONLY = {"id": "r2", "text": "O castelo imaginário tem sete portas e a primeira delas é a porta azul."}
LEAK_EDITED = {"id": "r3", "messages": [
    {"role": "user", "content": Q_LONG.replace(" do exemplo", " deste exemplo")},
    {"role": "assistant", "content": "São sete."}]}
UNRELATED = {"id": "r4", "question": "Qual é o número do exemplo?", "answer": "É o número sete."}
LEAK_SIX = {"id": "r5", "text": "Pergunta frequente: qual é a cor da porta azul do castelo?"}


def write_jsonl(path: Path, objs, extra_lines=()):
    with path.open("w", encoding="utf-8") as fh:
        for o in objs:
            fh.write(json.dumps(o, ensure_ascii=False) + "\n")
        for line in extra_lines:
            fh.write(line)
    return path


@pytest.fixture()
def files(tmp_path):
    bench = write_jsonl(tmp_path / "bench.jsonl", BENCH)
    train = write_jsonl(tmp_path / "train.jsonl",
                        [LEAK_VERBATIM, FACT_ONLY, LEAK_EDITED, UNRELATED, LEAK_SIX],
                        extra_lines=["\n", "{not json\n"])
    return bench, train


def test_module_does_not_import_embedder():
    assert "sentence_transformers" not in sys.modules


def test_normalize():
    assert dc.normalize("Olá,  Mundo!\nAção_x") == "ola mundo acao x"
    assert dc.normalize("Olá, Ação", strip_accents=False) == "olá ação"
    assert dc.tokens(Q_LONG)[:3] == ["quantas", "portas", "simbolicas"]
    assert len(dc.tokens(Q_LONG)) == 16


def test_record_text_autodetect():
    assert dc.record_text({"text": "abc"}) == "abc"
    assert dc.record_text(LEAK_EDITED).startswith("Quantas portas")
    assert "São sete." in dc.record_text(LEAK_EDITED)
    assert dc.record_text(UNRELATED) == "Qual é o número do exemplo?\nÉ o número sete."
    assert dc.record_text({"conversations": [{"from": "human", "value": "oi"}]}) == "oi"
    assert dc.record_text("not a dict") == ""


def test_longest_run():
    q = ["a", "b", "c", "d"]
    r = ["x", "a", "b", "c", "y"]
    assert dc.longest_run(q, r, [(1, 2)]) == (3, 1)
    assert dc.longest_run(q, r, []) == (0, -1)


def test_scan_record_edited_question_flags_ngram_not_lcs():
    idx = dc.EvalIndex(n=8)
    for it in BENCH:
        idx.add_item("bench.jsonl", it)
    hits, _ = dc.scan_record(dc.tokens(dc.record_text(LEAK_EDITED)), idx, 0.5, 12, 0.8)
    (h,) = hits
    assert h["coverage"] == pytest.approx(0.5)
    assert h["lcs"] == 8
    assert h["ngram"] is True and h["lcs_flag"] is False


def test_run_flags_question_leaks_and_keeps_facts(files):
    bench, train = files
    report, removed = dc.run([str(train)], [str(bench)])
    s = report["eval_sets"]["bench.jsonl"]
    assert s["items"] == 3 and s["too_short_questions"] == 1
    assert s["leaked_item_ids"] == ["syn-001", "syn-002"]
    assert s["records_flagged"] == {"ngram": 3, "lcs": 2, "embed": 0}
    assert s["answer_side_records"] == 1  # FACT_ONLY carries the reference point: reported, kept
    t = report["totals"]
    assert t["records_checked"] == 5 and t["unparsed_lines"] == 1
    assert t["removed"] == 3 and len(removed) == 3
    kept_lines = {k.rsplit(":", 1)[1] for k in removed}
    assert kept_lines == {"1", "3", "5"}
    for smp in report["samples"]:
        assert len(smp["snippet"]) <= dc.SNIPPET_CHARS
    assert {smp["record"] for smp in report["samples"]} == {"train.jsonl:r1", "train.jsonl:r3",
                                                           "train.jsonl:r5"}


def test_write_clean_keeps_other_lines_and_never_overwrites(files, tmp_path):
    bench, train = files
    _, removed = dc.run([str(train)], [str(bench)])
    out = tmp_path / "clean" / "train.clean.jsonl"
    written = dc.write_clean([str(train)], removed, str(out))
    assert written == {str(out): 4}  # r2, r4, blank line, unparsed line kept verbatim
    ids = [json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()
           if line.strip().startswith('{"')]
    assert ids == ["r2", "r4"]
    with pytest.raises(FileExistsError):
        dc.write_clean([str(train)], removed, str(out))
    with pytest.raises(FileExistsError):
        dc.write_clean([str(train)], removed, str(train))


def test_directory_input_and_cli(files, tmp_path):
    bench, _train = files
    d = tmp_path / "ds"
    d.mkdir()
    write_jsonl(d / "a.jsonl", [LEAK_VERBATIM, FACT_ONLY])
    write_jsonl(d / "b.jsonl", [UNRELATED])
    rep = tmp_path / "report.json"
    clean = tmp_path / "ds_clean"
    code = dc.main(["--train", str(d), "--eval", str(bench), "--out", str(rep),
                    "--write-clean", str(clean), "--fail-on-hits"])
    assert code == 1
    report = json.loads(rep.read_text(encoding="utf-8"))
    assert report["totals"]["removed"] == 1
    assert (clean / "a.jsonl").read_text(encoding="utf-8").count("\n") == 1
    assert (clean / "b.jsonl").read_text(encoding="utf-8").count("\n") == 1
    assert dc.main(["--train", str(d / "b.jsonl"), "--eval", str(bench),
                    "--out", str(tmp_path / "r2.json"), "--fail-on-hits"]) == 0


def test_rejects_n_larger_than_lcs(files):
    bench, train = files
    with pytest.raises(ValueError):
        dc.run([str(train)], [str(bench)], n=13, lcs_min=12)
