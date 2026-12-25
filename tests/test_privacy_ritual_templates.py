"""Privacy gate for the private `Astral/` folder and its one opt-in sub-folder `Astral/Rituais`.
Synthetic paths and text only (no corpus data). Run: python -m pytest tests -q"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arcana.ritual_templates import PETITION, Scrubber, build_template  # noqa: E402
from arcana.subjects import classify_doc  # noqa: E402
from arcana.taxonomy import excluded, is_private, is_ritual_template  # noqa: E402

RIT = "Astral/Rituais/ritual da agua.md"
RIT_DEEP = "Cursos/Astral/Rituais/Protocolo/passo 1.pdf"
PERSON = "Astral/Fulano Ciclano/leitura.pdf"
PERSON_DEEP = "Cursos/Astral/Fulano Ciclano/leitura.pdf"


def test_ritual_folder_detected_at_any_depth():
    assert is_ritual_template(RIT) and is_ritual_template(RIT_DEEP)
    assert not is_ritual_template(PERSON) and not is_ritual_template("Rituais/x.md")
    assert not is_ritual_template("Astral/Rituais")  # the folder itself is not a file inside it


def test_default_everything_under_astral_is_private():
    for p in (RIT, RIT_DEEP, PERSON, PERSON_DEEP, "Astral/Sobre.txt"):
        assert is_private(p), p
        assert excluded(p), p
    assert not is_private("Cursos/Viagem Astral/livro.pdf")  # books, not readings


def test_opt_in_lifts_only_the_ritual_folder():
    assert not excluded(RIT, catalog_private=True, allow_ritual_templates=True)
    assert not excluded(RIT_DEEP, catalog_private=True, allow_ritual_templates=True)
    for p in (PERSON, PERSON_DEEP, "Astral/Sobre.txt", "Astral/Meu mapa astral/x.pdf"):
        assert excluded(p, catalog_private=True, allow_ritual_templates=True), p
    # a personal reading misplaced inside the ritual folder stays private even with the opt-in
    assert excluded("Astral/Rituais/Mapa Natal de alguem.pdf", True, True)
    # a doc the catalog marked private for another reason stays excluded
    assert excluded("Cursos/livro.pdf", catalog_private=True, allow_ritual_templates=True)


def test_scrubber_replaces_known_names_and_lists_them():
    sc = Scrubber({"Fulano", "Ciclano"})
    out = sc.scrub("Ritual para Fulano Ciclano, com vela azul. fulano deve vibrar IAD.", "x")
    assert "fulano" not in out.lower() and "ciclano" not in out.lower()
    assert "[PERSON_" in out and "IAD" in out and "vela azul" in out
    assert {r["kind"] for r in sc.review} >= {"known"}
    assert not sc.leaks(out)


def test_template_has_structure_but_no_names_or_personal_lines(tmp_path):
    md = tmp_path / "r.md"
    md.write_text(
        "# Evocação de HAGONEL — para Fulano\n"
        "## 0 — Preparação\n- Banho e vela branca, incenso de mirra.\n"
        "## 1 — Banimento\n- RPM e sinal do silêncio.\n"
        "## 2 — Chamadas\n- Chamada 1 e Chamada 2, vibrar BITOM.\n"
        "## 3 — Pedido\n- Que Fulano passe na prova sem ansiedade.\n"
        "## 4 — Despedida\n- Licença para partir.\n"
        "## Notas do teu mapa\n- Rahu na casa 12: não praticar à noite.\n"
        "- Dia: segunda (Lua), lua minguante.\n", encoding="utf-8")
    sc = Scrubber({"Fulano"})
    t = build_template(md, "Astral/Rituais/r.md", sc)
    blob = json.dumps(t, ensure_ascii=False).lower()
    assert "fulano" not in blob and "rahu" not in blob and "casa 12" not in blob
    assert t["doc_type"] == "ritual" and t["license"] == "private_ritual_template" and t["public"] is False
    fields = [s["field"] for s in t["sections"]]
    assert fields[:5] == ["preparation", "opening", "invocations", "main_operation", "license_to_depart"]
    pedido = next(s for s in t["sections"] if s["field"] == "main_operation")
    assert pedido["steps"] == [PETITION]
    assert "vela" in t["implements"] and "mirra" in t["implements"]
    assert "rpm" in t["signs_and_gestures"]
    assert any(c.startswith("chamada 1") for c in t["calls_referenced"])
    assert "source" in t and "rel_path" not in t and "r.md" not in blob


def test_subjects_need_enochian_context_for_calls():
    assert classify_doc("Cursos/Enochiano/LIVRO ENOCHIANO DAS CHAMADAS.pdf")["primary"] == "enochian/calls"
    hk = classify_doc("Keeping Her Keys an Introduction to Hekate.pdf")
    assert hk["primary"] == "theurgy/hekate" and "enochian/calls" not in hk["subjects"]
    assert classify_doc("Cursos/Astrologia/aula 3.pdf")["primary"].startswith("astrology/")
