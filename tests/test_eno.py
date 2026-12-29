import json

from arcana.enocloze import build_items, correct
from arcana.enocorpus import _BYLINE2, _DOMAIN, _PHONE, cmd_tout

S1 = ("A Grande Tábua é dividida em quatro Torres de Vigia, cada uma regida por um Rei elemental chamado Bataivah "
      "no quadrante leste, segundo o manuscrito antigo.")
S2 = ("No quadrante leste governa Bataivah, e as quatro Torres de Vigia formam juntas a Grande Tábua usada pelos "
      "praticantes em rituais elaborados.")


def chunks():
    return [{"cid": "a", "doc_id": "d1", "text": S1}, {"cid": "b", "doc_id": "d2", "text": S2},
            {"cid": "c", "doc_id": "d3", "text": "Texto curto sem termos."}]


def test_items_follow_rules():
    items = build_items(chunks())
    assert items and all(x["subset"] in ("in", "out") and x["passage"].count("____") == 1 for x in items)
    assert all(x["answer"] not in x["passage"] for x in items)


def test_term_needs_two_docs():
    same_doc = [{"cid": "a", "doc_id": "d1", "text": S1}, {"cid": "b", "doc_id": "d1", "text": S2}]
    assert build_items(same_doc) == []


def test_correct():
    assert correct("Bataivah.", "Bataivah") and not correct("Outro", "Bataivah")


def test_cb4_cb5():
    assert _DOMAIN.sub("", "veja site.com.br agora").split() == ["veja", "agora"]
    assert _BYLINE2.search("apostila por Fulano Beltrano sobre anjos")


def test_tout_deletes_sentence_and_drops_leaks(tmp_path):
    corpus, cz, out = tmp_path / "c", tmp_path / "z", tmp_path / "o"
    corpus.mkdir()
    cz.mkdir()
    rows = [{"text": S1 + " Outra frase qualquer aqui.", "src": "cid:a", "kind": "raw_chunk"},
            {"text": S1, "src": "cid:b", "kind": "raw_chunk"}]   # an exact copy in another chunk: leak
    (corpus / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    for f in ("val.jsonl", "corpus_ids.jsonl"):
        (corpus / f).write_text("", encoding="utf-8")
    (corpus / "manifest.json").write_text("{}", encoding="utf-8")
    item = {"id": "x", "cid": "a", "doc": "d1", "split": "test", "subset": "out", "answer": "Bataivah",
            "passage": S1.replace("Bataivah", "____")}
    (cz / "cloze_test.jsonl").write_text(json.dumps(item) + "\n", encoding="utf-8")
    (cz / "cloze_dev.jsonl").write_text("", encoding="utf-8")

    class A:
        pass
    a = A()
    a.corpus, a.cloze_dir, a.out = str(corpus), str(cz), str(out)
    assert cmd_tout(a) == 0
    train = [json.loads(x) for x in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "Bataivah" not in train[0]["text"]
    assert (out / "cloze_test.jsonl").read_text(encoding="utf-8").strip() == ""   # leaked through chunk b


def test_cb6_phone_keeps_tables_and_years():
    assert _PHONE.search("contato whatsapp (11) 98765-4321 hoje")
    assert _PHONE.search("ligue +55 11 98765 4321")
    assert not _PHONE.search("tabela 1636 2345 7781 e os anos 1582-1589")
