"""Chunk-level domain and tradition classifier for cpt_k3 generator v2 (decision 2026-12-29T01:54:17Z).

The corpus category labels are keyword/book-level tags: in the D3 review 12 of 44 were wrong for their chunk (hair-care
recipes labelled ENOCHIANO/AETHYRS, folk spells labelled THELEMA, a novel labelled SIGILOS_ALFABETOS). They can neither
be shown to the teacher nor be used to measure tradition balance (D1). This module asks a model to read each selected
chunk and return {domain, tradition, confidence} against a FIXED taxonomy that is committed before the session.

  classify  - run the classifier over a selection file (augcpt2 --write-selection) -> domain_labels.jsonl, which
              augcpt2 reads with --domain-labels (drops non-domain chunks, supplies the D1 labels)
  sheet     - a blinded 60-chunk check sheet for the auditor (gate S-a: >= 51/60 traditions correct, <= 3 non-domain
              chunks among those marked in-domain). Private: holds source text, never committed.

The classifier is the teacher model reading its own domain, a known risk; S-a is what decides whether its labels are
trusted. Prompt only, temperature 0, no training.
"""
from __future__ import annotations

import argparse
import json
import random
import traceback
from collections import Counter
from pathlib import Path

from .e0 import read_jsonl
from .p0_judgecheck import parse_json

# Fixed taxonomy (committed before the session). Keys are what D1 balances on.
TAXONOMY = {
    "enochiano": "magia enoquiana: Dee e Kelley, chamadas/chaves, Aethyrs, Grande Tábua, torres de vigia, língua enoquiana",
    "cabala": "cabala judaica ou hermética: sefirot, Árvore da Vida, nomes divinos, Zohar, gematria",
    "hermetismo": "hermetismo: Corpus Hermeticum, Hermes Trismegisto, Tábua de Esmeralda, filosofia hermética",
    "alquimia": "alquimia: opus, pedra filosofal, operações alquímicas, simbolismo alquímico",
    "astrologia": "astrologia e magia astral/planetária: signos, planetas, horas planetárias, mansões lunares",
    "grimorios_goetia": "grimórios e goécia: Lemegeton, Clavícula, evocação de espíritos, selos de espíritos",
    "golden_dawn": "Golden Dawn e magia cerimonial ritual moderna: LBRP, graus da ordem, rituais da ordem",
    "thelema": "Thelema e Crowley: Liber AL, A∴A∴, O.T.O., magick thelêmica",
    "teurgia_neoplatonismo": "teurgia e neoplatonismo: Jâmblico, Proclo, oráculos caldeus, ascensão da alma",
    "tarot": "tarô e cartomancia: arcanos, tiragens, simbolismo das cartas",
    "projecao_astral": "projeção astral, corpo de luz, viagens visionárias, scrying",
    "tradicionalismo": "tradicionalismo/perenialismo: Guénon, Evola, Schuon, metafísica tradicional",
    "afro_brasileiras": "religiões e magias afro-brasileiras: umbanda, quimbanda, candomblé, orixás, exus, pontos riscados",
    "bruxaria_popular": "bruxaria tradicional, simpatias, magia popular e folclórica, ervas e banhos",
    "rosacruz_teosofia": "rosacrucianismo, teosofia, martinismo, maçonaria esotérica",
    "gnosticismo_mistica_crista": "gnosticismo, mística cristã, angelologia cristã, orações e exorcismos cristãos",
    "historia_estudos": "história e estudos acadêmicos do esoterismo e da magia (fontes, manuscritos, historiografia)",
    "outro_esoterico": "outro tema esotérico ou mágico que não cabe nas categorias acima",
}
NON_DOMAIN_HINT = ("ficção/romance, cosmética/receitas de beleza, culinária, manual técnico, texto jurídico, notícia, "
                   "gramática/linguística sem relação com magia, lixo de OCR, JSON ou marcação de software")

PROMPT = """Classifique o TRECHO abaixo. Leia o conteúdo, não o título do livro.

1. "dominio": true se o trecho trata de esoterismo, magia, religião esotérica ou sua história; false se for
   {non_domain}.
2. "tradicao": UMA chave da lista, a que melhor descreve o CONTEÚDO do trecho (não o livro de onde veio):
{taxonomy}
   Se "dominio" for false, use "nenhuma".
3. "confianca": número de 0 a 1.

TRECHO:
\"\"\"
{text}
\"\"\"

Responda só com um JSON numa linha: {{"dominio": true, "tradicao": "chave", "confianca": 0.0}}"""


def build_prompt(text: str) -> str:
    tax = "\n".join(f'   - "{k}": {v}' for k, v in TAXONOMY.items())
    return PROMPT.format(non_domain=NON_DOMAIN_HINT, taxonomy=tax, text=text[:3500])


def parse_label(raw: str) -> dict:
    """Fail closed: anything unreadable is treated as non-domain, so it can never enter training unlabelled."""
    v = parse_json(raw) or {}
    dom, trad = v.get("dominio"), v.get("tradicao")
    if not isinstance(dom, bool):
        return {"domain": False, "tradition": "nenhuma", "confidence": 0.0, "parsed": False}
    if dom and trad not in TAXONOMY:
        return {"domain": False, "tradition": "nenhuma", "confidence": 0.0, "parsed": False}
    try:
        conf = max(0.0, min(1.0, float(v.get("confianca", 0.0))))
    except (TypeError, ValueError):
        conf = 0.0
    return {"domain": dom, "tradition": trad if dom else "nenhuma", "confidence": conf, "parsed": True}


def cmd_classify(a) -> int:
    from .sftgen import VLLMBackend

    rows = read_jsonl(Path(a.selection))
    be = VLLMBackend(a.model, max_model_len=6144, gpu_mem=0.90)
    outs = be.generate([build_prompt(r["text"]) for r in rows], max_tokens=48, temperature=0.0)
    labs = [{"cid": r["cid"], "doc_id": r.get("doc_id"), **parse_label(t)} for r, t in zip(rows, outs)]
    Path(a.out).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in labs), encoding="utf-8")
    dom = [x for x in labs if x["domain"]]
    print("K3_CLASSIFY " + json.dumps({"n": len(labs), "domain": len(dom), "non_domain": len(labs) - len(dom),
                                       "unparsed": sum(not x["parsed"] for x in labs),
                                       "traditions": dict(Counter(x["tradition"] for x in dom).most_common())},
                                      ensure_ascii=False), flush=True)
    return 0


def cmd_sheet(a) -> int:
    rows = {r["cid"]: r for r in read_jsonl(Path(a.selection))}
    labs = [x for x in read_jsonl(Path(a.labels)) if x["cid"] in rows]
    rnd = random.Random(a.seed)
    pick = rnd.sample(labs, min(a.n, len(labs)))
    sheet = [{"item": f"S-{i:03d}", "label_domain": x["domain"], "label_tradition": x["tradition"],
              "text": " ".join(rows[x["cid"]]["text"].split())} for i, x in enumerate(pick)]
    Path(a.out).write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in sheet), encoding="utf-8")
    print("K3_CLASSIFY_SHEET " + json.dumps({"n": len(sheet)}), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("classify")
    c.add_argument("--selection", required=True, help="augcpt2 --write-selection output")
    c.add_argument("--out", required=True)
    c.add_argument("--model", default="mistralai/Mistral-Small-3.2-24B-Instruct-2506")
    s = sub.add_parser("sheet")
    s.add_argument("--selection", required=True)
    s.add_argument("--labels", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=60)
    s.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    try:
        return {"classify": cmd_classify, "sheet": cmd_sheet}[a.cmd](a)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print(f"K3_CLASSIFY_FAILED {a.cmd}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
