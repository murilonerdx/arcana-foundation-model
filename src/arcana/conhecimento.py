"""Knowledge dataset for magia-ai (`CONHECIMENTO_HF`, a PRIVATE Hugging Face dataset) from the existing RAG chunks.

    python -m arcana.conhecimento --chunks /content/rag_chunks/chunks.jsonl \
        --catalog "$N/02_INVENTORY/catalog.jsonl,/content/drive/MyDrive/ASTARON_RAW/02_WEB_HARVEST/catalog.jsonl" \
        --out /content/conhecimento --repo arcana-foundation/magia-dataset-conhecimento

Layout written to --out (magia-ai decision D23, consumed by `make ingest` there):
    blocos/dominio_publico/part-00000.jsonl   blocks whose public-domain status the catalog PROVES
    blocos/protegido/part-00000.jsonl         every other block (dominio_publico=false)
    estruturado/{entidades,correspondencias,rituais}.json   copied from --estruturado only; else empty lists
    estruturado/README.md, README.md (dataset card), manifest.json

Each block line: livro, autor, pagina, tradicao, tipo, dominio_publico, texto, bloco_id (the magia-ai payload) plus
provenance: doc_id, licenca, licenca_base, autor_fonte, tradicao_fonte, idioma, url, pendente_fonte.

Owner's hard rules (never relaxed here):
  * metadata is never invented: a field the catalog/chunk does not carry stays null and is listed in `pendente_fonte`;
  * `dominio_publico` is true ONLY when the catalog proves it (see `prova_dominio_publico`), else false;
  * `tradicao` comes only from the catalog's taxonomy categories through the fixed map `TRADICAO_POR_CATEGORIA`,
    `tipo` only from the catalog's `source` through `TIPO_POR_FONTE`; anything else is null;
  * private documents and the `Astral/Rituais` ritual templates never enter (re-checked here with the same gate as rag);
  * the upload goes to a PRIVATE dataset repo only (created private, asserted private before AND after the upload);
    an existing repo that already holds blocks is not overwritten unless --nova-versao is given.
No model, no GPU: CPU and stdlib only (huggingface_hub just for the upload).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from .taxonomy import excluded, is_ritual_template

CAMPOS = ("livro", "autor", "pagina", "tradicao", "tipo", "dominio_publico", "texto", "bloco_id")
TABELAS = ("entidades", "correspondencias", "rituais")
SHARD = 5000

# catalog `license` values that prove free use. Per magia-ai D7, an open licence proven by the catalog counts like the
# public domain (the original `licenca` is kept on the block, e.g. CC BY-SA still requires attribution).
LICENCAS_LIVRES = {"public_domain", "pd", "cc0", "cc_by", "cc_by_sa", "cc_by_4.0", "cc_by_sa_4.0"}
# catalog `license` values that say the text is NOT free (an explicit statement wins over a parsed death year)
LICENCAS_FECHADAS = {"copyrighted_unknown", "copyrighted", "all_rights_reserved", "private_ritual_template"}

# taxonomy category (arcana.taxonomy.RULES) -> tradicao. Order = priority when a doc has several categories:
# the most specific tradition first. Categories not listed (HISTORIA/*, CIENCIA/*, MAGIA_CERIMONIAL, SIGILOS,
# PROJECAO_ASTRAL, NAO_CLASSIFICADO) do not name a tradition, so they give null.
TRADICAO_POR_CATEGORIA: tuple[tuple[str, str], ...] = (
    ("ENOCHIANO", "enoquiana"),
    ("OCULTISMO/GOETIA", "goetia"),
    ("OCULTISMO/HEKATE", "hekate"),
    ("OCULTISMO/THELEMA", "thelema"),
    ("OCULTISMO/GOLDEN_DAWN", "golden_dawn"),
    ("OCULTISMO/CABALA", "cabala"),
    ("OCULTISMO/ALQUIMIA", "alquimia"),
    ("OCULTISMO/TEURGIA", "teurgia"),
    ("OCULTISMO/HERMETISMO", "hermetismo"),
    ("OCULTISMO/GRIMORIOS", "grimorios"),
    ("OCULTISMO/ASTROLOGIA", "astrologia"),
    ("OCULTISMO/TRADICIONALISMO", "tradicionalismo"),
)
# catalog `source` (web harvest) -> tipo. Corpus books carry no source, so their tipo stays null.
TIPO_POR_FONTE = {"wikipedia": "artigo_enciclopedia", "wikisource": "livro", "archive": "livro", "wellcome": "livro",
                  "sacred_texts": "pagina_web", "crawl_esotericarchives": "pagina_web",
                  "crawl_daemons": "pagina_web", "crawl_enochian_org": "pagina_web"}
_VIDA = re.compile(r"\b(\d{3,4})\s*[-–]\s*(\d{3,4})\b")  # catalog author strings like "Dee, John, 1527-1608"


def ler_catalogos(caminhos: list[str]) -> dict[str, dict]:
    """doc_id (sha256[:16], the key rag.build uses) -> catalog entry. Missing files are skipped."""
    cat: dict[str, dict] = {}
    for c in caminhos:
        p = Path(c)
        if not c or not p.exists():
            continue
        for linha in p.open(encoding="utf-8"):
            if not linha.strip():
                continue
            e = json.loads(linha)
            if e.get("sha256"):
                cat[e["sha256"][:16]] = e
    return cat


def anos_de_morte(autor: str | None) -> list[int | None]:
    """One death year per author ("A, 1862-1936; B" -> [1936, None]). Only explicit birth-death ranges count."""
    if not autor:
        return []
    out = []
    for parte in re.split(r";", autor):
        if not parte.strip():
            continue
        m = _VIDA.search(parte)
        out.append(int(m.group(2)) if m and int(m.group(2)) >= int(m.group(1)) else None)
    return out


def prova_dominio_publico(e: dict, ano: int) -> tuple[bool, str | None]:
    """(dominio_publico, evidence). True only with proof in the catalog entry:
      1. an explicit free licence field (`license` in LICENCAS_LIVRES), or
      2. no explicit closed licence AND every author has a known death year <= ano - 71 (life + 70 years), with the
         author taken from a curated catalog (web harvest: `source` set). Corpus PDFs never qualify this way: their
         `author` is unverified PDF metadata and the edition/translator is unknown (a modern translation of an old
         author is protected).
    Anything else (no data, doubt, an explicit copyrighted/unknown licence) -> False."""
    lic = (e.get("license") or "").strip().lower() or None
    if lic in LICENCAS_LIVRES:
        return True, f"license:{lic}"
    if lic in LICENCAS_FECHADAS or not e.get("source"):
        return False, None
    mortes = anos_de_morte(e.get("author"))
    if mortes and all(m is not None and m <= ano - 71 for m in mortes):
        return True, f"autor_falecido:{max(mortes)}<={ano - 71}"
    return False, None


def tradicao_de(categorias: list[str] | None) -> str | None:
    cats = set(categorias or [])
    for cat, trad in TRADICAO_POR_CATEGORIA:
        if cat in cats:
            return trad
    return None


def _bloco_id(*partes) -> str:
    return hashlib.sha1("|".join(str(p) for p in partes).encode("utf-8")).hexdigest()


def converter(chunks: Iterable[dict], cat: dict[str, dict], ano: int) -> tuple[list[dict], Counter]:
    """Chunks (rag/chunks.jsonl records) -> magia-ai blocks. Pure: no I/O, no network."""
    n = Counter()
    blocos: list[dict] = []
    por_pagina: Counter = Counter()  # (doc_id, page) -> next chunk index on that page
    vistos: dict[str, tuple[str, str]] = {}  # bloco_id -> (doc_id, sha1(texto))
    for c in chunks:
        n["chunks"] += 1
        doc_id, rel = c.get("doc_id"), c.get("rel_path") or ""
        e = cat.get(doc_id or "")
        texto = (c.get("text") or "").strip()
        if e is None:
            n["sem_catalogo"] += 1
            continue
        rel = rel or e.get("rel_path", "")
        if c.get("ritual_template") or is_ritual_template(rel) or excluded(rel, e.get("private", True)):
            n["privado"] += 1
            continue
        if not texto:
            n["sem_texto"] += 1
            continue
        livro = (c.get("title") or e.get("title") or "").strip() or None
        if not livro:  # magia-ai requires livro; a nameless block cannot be cited
            n["sem_livro"] += 1
            continue
        pagina = c.get("page")
        idx = por_pagina[(doc_id, pagina)]
        por_pagina[(doc_id, pagina)] += 1
        bid = _bloco_id(livro, pagina, idx)
        h = hashlib.sha1(texto.encode("utf-8")).hexdigest()
        if bid in vistos:
            if vistos[bid][1] == h:  # the same text under the same title/page: another copy of the same edition
                n["duplicado"] += 1
                continue
            bid = _bloco_id(livro, pagina, idx, doc_id)  # same title, different document: disambiguate by doc
            n["id_desambiguado"] += 1
        vistos[bid] = (doc_id, h)
        autor = (c.get("author") or e.get("author") or None)
        if autor and not e.get("source"):
            # PDF metadata "author" is unverified and often holds the uploader's name (personal data): drop it.
            autor = None
        dp, prova = prova_dominio_publico(e, ano)
        trad = tradicao_de(c.get("categories") or e.get("categories"))
        tipo = TIPO_POR_FONTE.get(e.get("source") or "")
        b = {"bloco_id": bid, "livro": livro, "autor": autor, "pagina": pagina, "tradicao": trad, "tipo": tipo,
             "dominio_publico": dp, "texto": texto,
             "doc_id": doc_id, "licenca": e.get("license"), "licenca_base": prova or e.get("license_basis"),
             "autor_fonte": "catalogo_web" if autor else None,
             "tradicao_fonte": "categorias_taxonomia" if trad else None,
             "idioma": e.get("language") if e.get("language") not in (None, "unk") else None,
             "url": e.get("url")}
        b["pendente_fonte"] = [k for k in ("autor", "pagina", "tradicao", "tipo", "idioma") if b.get(k) is None]
        if not dp:
            b["pendente_fonte"].append("dominio_publico")
        blocos.append(b)
        n["blocos"] += 1
        n["dominio_publico" if dp else "protegido"] += 1
    return blocos, n


def _escrever_blocos(blocos: list[dict], out: Path) -> dict[str, int]:
    arquivos: dict[str, int] = {}
    for grupo in ("dominio_publico", "protegido"):
        sel = [b for b in blocos if b["dominio_publico"] == (grupo == "dominio_publico")]
        for i in range(0, len(sel), SHARD):
            rel = f"blocos/{grupo}/part-{i // SHARD:05d}.jsonl"
            p = out / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("w", encoding="utf-8") as f:
                for b in sel[i:i + SHARD]:
                    f.write(json.dumps(b, ensure_ascii=False) + "\n")
            arquivos[rel] = len(sel[i:i + SHARD])
    return arquivos


def _escrever_estruturado(out: Path, origem: str | None) -> dict[str, int]:
    """Copies entidades/correspondencias/rituais only from an existing structured source; never generates them."""
    dest = out / "estruturado"
    dest.mkdir(parents=True, exist_ok=True)
    contagem: dict[str, int] = {}
    src = Path(origem) if origem else None
    for t in TABELAS:
        dados = None
        for ext in ("json", "jsonl"):
            p = src / f"{t}.{ext}" if src else None
            if p and p.is_file():
                txt = p.read_text(encoding="utf-8")
                dados = json.loads(txt) if ext == "json" else [json.loads(l) for l in txt.splitlines() if l.strip()]
                if isinstance(dados, dict):
                    dados = dados.get(t, [])
                if not isinstance(dados, list):
                    raise ValueError(f"{p}: expected a list of objects")
                break
        dados = dados or []
        (dest / f"{t}.json").write_text(json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8")
        contagem[t] = len(dados)
    estado = ("copied from an existing structured source" if any(contagem.values())
              else "PENDING: no structured data exists yet in the ARCANA repo/Drive; these files are empty lists")
    (dest / "README.md").write_text(
        "# estruturado/\n\n"
        f"Status: {estado}.\n\n"
        "Expected by magia-ai `ingestao/carregar_pg.py`: `entidades.json`, `correspondencias.json`, `rituais.json`\n"
        "(lists of objects with their source `livro`/`autor`/`pagina` and `dominio_publico`).\n"
        "Rule: entries are only ever copied from curated structured data with a cited source; nothing here is\n"
        "generated or inferred. A ritual from a protected work must carry a real `resumo`, never a copy (D8).\n\n"
        f"Counts: {json.dumps(contagem)}\n", encoding="utf-8")
    return contagem


def _cartao(n: Counter, est: dict[str, int], arquivos: dict[str, int], fontes: dict) -> str:
    return f"""---
pretty_name: magia-ai knowledge (private)
license: other
language: [pt, en]
tags: [private, rag]
---
# magia-dataset-conhecimento (PRIVATE)

**This dataset is private and must stay private.** It contains passages of copyrighted books. It is produced by
`arcana.conhecimento` (ARCANA repo) and consumed only by magia-ai `make ingest` (Qdrant `blocos` + Postgres).

## Provenance
- Blocks = the ARCANA RAG chunks (`12_RAG/chunks.jsonl`, one page per chunk, private documents already excluded and
  re-checked here) joined with the ARCANA inventory and web-harvest catalogs.
- Inputs: {json.dumps(fontes, ensure_ascii=False)}

## Content rule
- `dominio_publico=true` only when the catalog proves it: an explicit free licence field (public domain / CC0 /
  CC BY / CC BY-SA, kept in `licenca`) or, for curated web-catalog entries without an explicit closed licence, every
  author with a known death year <= current year - 71 (corpus PDFs never qualify this way). Everything
  else is `false` (doubt = protected). magia-ai shows non-admin users only short excerpts of protected blocks (D8).
- No metadata is invented: unknown fields are null and listed in `pendente_fonte`. `tradicao` comes only from the
  catalog's taxonomy categories (fixed map), `tipo` only from the catalog's source (fixed map).
- Authors from unverified PDF metadata are dropped (they often hold uploader names); `autor_fonte=catalogo_web` marks catalogued authors.
- `bloco_id` = sha1(livro|pagina|index of the chunk on that page) (+ doc_id when two documents share a title).

## Counts
- blocks: {n['blocos']} (public domain {n['dominio_publico']}, protected {n['protegido']})
- skipped: no catalog entry {n['sem_catalogo']}, private/ritual template {n['privado']}, duplicate copy
  {n['duplicado']}, no title {n['sem_livro']}, empty {n['sem_texto']}
- estruturado: {json.dumps(est)}
- files: {len(arquivos)}
"""


def construir(chunks_path: str, catalogos: list[str], out: str, estruturado: str | None = None,
              ano: int | None = None) -> dict:
    ano = ano or _dt.datetime.now(_dt.timezone.utc).year
    o = Path(out)
    if o.exists() and any(o.iterdir()):
        raise SystemExit(f"{o} is not empty: refusing to overwrite a dataset build")
    o.mkdir(parents=True, exist_ok=True)
    cat = ler_catalogos(catalogos)

    def _ler():
        with open(chunks_path, encoding="utf-8") as f:
            for linha in f:
                if linha.strip():
                    yield json.loads(linha)

    blocos, n = converter(_ler(), cat, ano)
    arquivos = _escrever_blocos(blocos, o)
    est = _escrever_estruturado(o, estruturado)
    h = hashlib.sha256()
    with open(chunks_path, "rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    fontes = {"chunks_sha256": h.hexdigest(), "catalog_entries": len(cat), "ano_referencia": ano,
              "catalogos": [Path(c).name for c in catalogos if c and Path(c).exists()]}
    (o / "README.md").write_text(_cartao(n, est, arquivos, fontes), encoding="utf-8")
    manifest = {"contagem": dict(n), "estruturado": est, "arquivos": arquivos, "fontes": fontes,
                "gerado_em": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "privado": True}
    (o / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


def publicar(out: str, repo: str, token: str | None = None, nova_versao: bool = False, api=None) -> str:
    """Uploads --out to a PRIVATE dataset repo. Never public: create private, assert private before and after."""
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(repo).private:
        raise SystemExit(f"{repo} exists and is NOT private: refusing to upload")
    existentes = [f for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith("blocos/")]
    if existentes and not nova_versao:
        print(f"CONHECIMENTO_SKIP_EXISTS {repo} already has {len(existentes)} block files (use --nova-versao)")
        return "skip"
    api.upload_folder(folder_path=out, repo_id=repo, repo_type="dataset",
                      commit_message="knowledge dataset from ARCANA RAG chunks (arcana.conhecimento)")
    if not api.dataset_info(repo).private:
        raise SystemExit(f"{repo} is not private after upload")
    files = set(api.list_repo_files(repo, repo_type="dataset"))
    assert "manifest.json" in files and any(f.startswith("blocos/") for f in files), "upload incomplete"
    return "ok"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chunks", required=True, help="rag chunks.jsonl")
    ap.add_argument("--catalog", required=True, help="comma-separated catalog.jsonl files")
    ap.add_argument("--out", required=True, help="local build dir (must be empty / new)")
    ap.add_argument("--estruturado", default=None, help="dir with existing entidades/correspondencias/rituais json(l)")
    ap.add_argument("--repo", default=None, help="private HF dataset repo id; omit to build only")
    ap.add_argument("--nova-versao", action="store_true", help="upload even if the repo already holds blocks")
    ap.add_argument("--ano", type=int, default=None, help="reference year for the life+70 rule (default: today)")
    a = ap.parse_args(argv)
    m = construir(a.chunks, a.catalog.split(","), a.out, a.estruturado, a.ano)
    print(json.dumps(m["contagem"], ensure_ascii=False))
    if not a.repo:
        print("CONHECIMENTO_BUILT", m["contagem"].get("blocos", 0), "(not uploaded: no --repo)")
        return 0
    import os
    if publicar(a.out, a.repo, token=os.environ.get("HF_TOKEN"), nova_versao=a.nova_versao) == "ok":
        print("CONHECIMENTO_OK", m["contagem"].get("blocos", 0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
