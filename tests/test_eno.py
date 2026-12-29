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


def test_a2_rules():
    from arcana.enoa2 import clean_a2
    lex = {"BATAIVAH", "ORO"}
    body = "O grande rei BATAIVAH governa a Torre do Leste e seus seniores segundo a tabua. " * 2
    hdr = "Fulano Tal · Super Apostila de Magia Enochiana Prática completa 12\n" + body
    t, why, c = clean_a2(hdr, lex)
    assert why is None and "Super Apostila" not in t and c["R1_header"] == 1
    assert clean_a2("Manual prático completo · X\nSuper Apostila de Magia Enochiana", lex)[1] == "R1_title_page"
    t, why, _ = clean_a2("© Someone Name 2001 All rights reserved\n" + body, lex)
    assert why is None and "©" not in t
    t, why, _ = clean_a2("12/03/2021, 10:22 Pagina 3/18\n" + body, lex)
    assert why is None and "10:22" not in t
    assert clean_a2("12/03/2021, 10:22 1/18", lex)[1] == "R4_short"
    nums = " ".join(str(i) for i in range(60)) + " indice remissivo termos"
    assert clean_a2(nums, lex)[1] == "R5_digits"
    assert clean_a2(nums + " BATAIVAH", lex)[1] is None


def test_a3_rules():
    from arcana.enoa3 import clean_a3
    body = "A Torre de Vigia do Leste governa o ar e seus anjos menores segundo a Grande Tabua de Enoque. " * 2
    t, why, _ = clean_a3("Frater Alguem Nome escreve:\n" + body)
    assert why is None and "Frater" not in t and "Alguem" not in t
    t, _, _ = clean_a3("Segundo [autor] Silva, a chave abre.\n" + body)
    assert "[autor]" in t and "Silva" not in t
    t, _, _ = clean_a3("Traduzido por Fulano Tal\n" + body)
    assert "Fulano" not in t
    t, _, _ = clean_a3("Sobrenome, Nome. Titulo do Livro. 1994 Editora.\nISBN 978-0\n" + body)
    assert "Sobrenome" not in t and "ISBN" not in t
    t, _, _ = clean_a3(body + "<hr/><hr/><hr/>")
    assert "<hr" not in t
    assert clean_a3("Neste livro voce vai ver " + body)[1] == "R9b_advert"
    assert clean_a3("<hr/>" * 20 + " 12")[1] == "R4_short"


def test_a3b_fixes():
    from arcana.enoa3 import clean_a3
    body = "A Torre de Vigia do Leste governa o ar e seus anjos menores segundo a Grande Tabua de Enoque. " * 2
    for keep in ("Para compreender a chave, veja a compreensão do texto.", "Esta é a tradução da 1ª chave em português.",
                 "Nota do tradutor: a palavra significa luz."):
        t, why, _ = clean_a3(keep + "\n" + body)
        assert why is None and keep in t, keep
    for adv in ("Compre já este curso.", "Compre agora.", "Neste livro você vai ver."):
        assert clean_a3(adv + " " + body)[1] == "R9b_advert", adv
    for cred in ("Tradução: Fulano Tal", "Traduzido por Fulano Tal", "Translated by Some Name"):
        t, why, _ = clean_a3(cred + "\n" + body)
        assert why is None and "Fulano" not in t and "Some Name" not in t, cred
