"""Knowledge dataset for magia-ai (arcana.conhecimento). Synthetic fixtures only, no network, no corpus data.
Run: python -m pytest tests -q"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arcana.conhecimento import (  # noqa: E402
    CAMPOS, anos_de_morte, construir, converter, prova_dominio_publico, publicar, tradicao_de,
)

ANO = 2026
PD = {"sha256": "a" * 64, "rel_path": "https://archive.org/x", "title": "Liber PD", "author": "Dee, John, 1527-1608",
      "license": "public_domain", "license_basis": "us_published_1591<=1930", "source": "archive", "private": False,
      "language": "en", "url": "https://archive.org/x", "categories": ["ENOCHIANO"]}
WIKI = {"sha256": "b" * 64, "rel_path": "https://en.wikipedia.org/wiki/Y", "title": "Y", "author": None,
        "license": "cc_by_sa", "source": "wikipedia", "private": False, "language": "en", "categories": []}
CORPUS = {"sha256": "c" * 64, "rel_path": "Cursos/Cabala/livro.pdf", "title": "Livro", "author": "Agrippa, 1486-1535",
          "private": False, "language": "pt", "categories": ["OCULTISMO/CABALA", "HISTORIA/FILOSOFIA"]}
WEB_CLOSED = {"sha256": "d" * 64, "rel_path": "https://site/z", "title": "Z", "author": "Old, A., 1500-1560",
              "license": "copyrighted_unknown", "source": "archive", "private": False, "categories": []}
PRIV = {"sha256": "e" * 64, "rel_path": "Astral/Fulano/leitura.pdf", "title": "L", "private": True, "categories": []}
RIT = {"sha256": "f" * 64, "rel_path": "Astral/Rituais/r.md", "title": "R", "private": True, "categories": []}
CAT = {e["sha256"][:16]: e for e in (PD, WIKI, CORPUS, WEB_CLOSED, PRIV, RIT)}


def chunk(e, page=1, text="texto de exemplo com conteúdo suficiente"):
    return {"doc_id": e["sha256"][:16], "rel_path": e["rel_path"], "page": page, "text": text,
            "title": e.get("title"), "author": e.get("author"), "categories": e.get("categories", [])}


def test_public_domain_only_with_proof():
    assert prova_dominio_publico(PD, ANO)[0] is True
    assert prova_dominio_publico(WIKI, ANO)[0] is True  # open licence proven by the catalog (D7)
    assert prova_dominio_publico(CORPUS, ANO)[0] is False  # PDF-metadata author: never proof
    assert prova_dominio_publico(WEB_CLOSED, ANO)[0] is False  # explicit closed licence wins over a death year
    assert prova_dominio_publico({"source": "archive", "author": "Old, 1800-1900"}, ANO) == (True, "autor_falecido:1900<=1955")
    assert prova_dominio_publico({"source": "archive", "author": "Recent, 1900-1956"}, ANO)[0] is False  # 1956 > 1955
    assert prova_dominio_publico({"source": "archive", "author": "A, 1800-1850; B"}, ANO)[0] is False  # B unknown
    assert prova_dominio_publico({"source": "archive"}, ANO)[0] is False
    assert prova_dominio_publico({}, ANO)[0] is False


def test_death_years_parse_only_explicit_ranges():
    assert anos_de_morte("James, M. R., 1862-1936; Dee, John, 1527-1608") == [1936, 1608]
    assert anos_de_morte("Fulano") == [None]
    assert anos_de_morte(None) == []


def test_tradicao_only_from_the_fixed_map():
    assert tradicao_de(["ENOCHIANO/AETHYRS", "ENOCHIANO", "OCULTISMO/THELEMA"]) == "enoquiana"
    assert tradicao_de(["OCULTISMO/CABALA", "HISTORIA/FILOSOFIA"]) == "cabala"
    assert tradicao_de(["HISTORIA/FILOSOFIA", "NAO_CLASSIFICADO"]) is None
    assert tradicao_de(None) is None


def test_convert_layout_and_rules():
    chunks = [chunk(PD), chunk(PD), chunk(WIKI, page=2), chunk(CORPUS), chunk(PRIV), chunk(RIT),
              {**chunk(CORPUS), "doc_id": "0" * 16}]
    blocos, n = converter(chunks, CAT, ANO)
    assert n["privado"] == 2 and n["sem_catalogo"] == 1 and n["blocos"] == 4
    for b in blocos:
        assert set(CAMPOS) <= set(b)
    pd_b = [b for b in blocos if b["doc_id"] == PD["sha256"][:16]]
    assert len(pd_b) == 2 and pd_b[0]["bloco_id"] != pd_b[1]["bloco_id"]  # two chunks on one page
    assert pd_b[0]["dominio_publico"] is True and pd_b[0]["tradicao"] == "enoquiana" and pd_b[0]["tipo"] == "livro"
    cb = next(b for b in blocos if b["doc_id"] == CORPUS["sha256"][:16])
    assert cb["dominio_publico"] is False and cb["autor"] is None and cb["autor_fonte"] is None  # PDF-metadata authors dropped
    assert cb["tipo"] is None and "tipo" in cb["pendente_fonte"] and "dominio_publico" in cb["pendente_fonte"]
    wb = next(b for b in blocos if b["doc_id"] == WIKI["sha256"][:16])
    assert wb["autor"] is None and "autor" in wb["pendente_fonte"] and wb["licenca"] == "cc_by_sa"


def test_bloco_id_stable_and_duplicates():
    a, _ = converter([chunk(PD)], CAT, ANO)
    b, _ = converter([chunk(WIKI), chunk(PD)], CAT, ANO)
    assert a[0]["bloco_id"] == next(x for x in b if x["livro"] == "Liber PD")["bloco_id"]
    twin = {**PD, "sha256": "9" * 64}  # another copy of the same edition: same title, page, text
    other = {**PD, "sha256": "8" * 64}  # same title, different text
    cat = {**CAT, twin["sha256"][:16]: twin, other["sha256"][:16]: other}
    blocos, n = converter([chunk(PD), chunk(twin), chunk(other, text="outro texto diferente")], cat, ANO)
    assert n["duplicado"] == 1 and n["id_desambiguado"] == 1 and len({x["bloco_id"] for x in blocos}) == 2


def _write(tmp_path, chunks):
    cp = tmp_path / "chunks.jsonl"
    cp.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks), encoding="utf-8")
    cat = tmp_path / "catalog.jsonl"
    cat.write_text("".join(json.dumps(e) + "\n" for e in CAT.values()), encoding="utf-8")
    return str(cp), str(cat)


def test_build_writes_d23_layout(tmp_path):
    cp, cat = _write(tmp_path, [chunk(PD), chunk(CORPUS), chunk(PRIV)])
    out = tmp_path / "out"
    m = construir(cp, [cat, str(tmp_path / "missing.jsonl")], str(out), ano=ANO)
    assert m["contagem"]["blocos"] == 2 and m["privado"] is True
    assert (out / "blocos/dominio_publico/part-00000.jsonl").exists()
    assert (out / "blocos/protegido/part-00000.jsonl").exists()
    for t in ("entidades", "correspondencias", "rituais"):
        assert json.loads((out / f"estruturado/{t}.json").read_text(encoding="utf-8")) == []
    assert "PENDING" in (out / "estruturado/README.md").read_text(encoding="utf-8")
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "PRIVATE" in card and "dominio_publico=true" in card
    with pytest.raises(SystemExit):  # never overwrite an existing build
        construir(cp, [cat], str(out), ano=ANO)


def test_estruturado_only_copied(tmp_path):
    src = tmp_path / "kg"
    src.mkdir()
    (src / "entidades.jsonl").write_text(json.dumps({"nome": "X", "livro": "L"}) + "\n", encoding="utf-8")
    cp, cat = _write(tmp_path, [chunk(PD)])
    m = construir(cp, [cat], str(tmp_path / "o"), estruturado=str(src), ano=ANO)
    assert m["estruturado"] == {"entidades": 1, "correspondencias": 0, "rituais": 0}


class FakeApi:
    def __init__(self, private=True, files=()):
        self.private, self.files, self.uploaded, self.created = private, list(files), False, None

    def create_repo(self, repo, repo_type, private, exist_ok):
        self.created = (repo_type, private)

    def dataset_info(self, repo):
        return SimpleNamespace(private=self.private)

    def list_repo_files(self, repo, repo_type):
        return self.files

    def upload_folder(self, **kw):
        self.uploaded = True
        self.files = ["README.md", "manifest.json", "blocos/protegido/part-00000.jsonl"]


def test_publish_private_only(tmp_path):
    api = FakeApi()
    assert publicar(str(tmp_path), "org/ds", api=api) == "ok"
    assert api.created == ("dataset", True) and api.uploaded
    pub = FakeApi(private=False)
    with pytest.raises(SystemExit):
        publicar(str(tmp_path), "org/ds", api=pub)
    assert not pub.uploaded
    full = FakeApi(files=["blocos/protegido/part-00000.jsonl"])
    assert publicar(str(tmp_path), "org/ds", api=full) == "skip" and not full.uploaded
    assert publicar(str(tmp_path), "org/ds", api=full, nova_versao=True) == "ok" and full.uploaded
