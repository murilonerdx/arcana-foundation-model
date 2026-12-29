"""ENO-CLOZE: deterministic fact-insertion ruler for the Enochian specialist (no LLM writes or judges it).

Items are built mechanically from the TRAINING chunks of a raw-text corpus: one sentence of 12-40 words that holds a
rare domain term (a capitalised non-initial word of >= 4 letters, or a number of >= 2 digits) seen in >= 2 corpus
chunks; the term is blanked and the answer is the term verbatim. Scored by normalised match on greedy output. Dev/test
split by document. It measures whether CPT put the corpus' facts into the weights (G1); transfer is measured elsewhere.

  build  corpus dir (train.jsonl + val.jsonl + corpus_ids.jsonl) -> cloze_dev.jsonl, cloze_test.jsonl, cloze_sheet
  gen    vLLM greedy answers for --base (and --adapter) -> <out>/<name>.jsonl
  score  exact-match scores for every answer file in --out
  stats  arm minus base on cloze test (doc-clustered paired bootstrap), headroom on base
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

INSTR = ("Complete a lacuna ____ com a palavra ou o número exato que falta no trecho. "
         "Responda apenas com a resposta, sem explicação. / Fill the blank ____ with the exact missing word or "
         "number. Answer with the answer only.")
_SENT = re.compile(r"(?<=[.!?;])\s+")
_TERM = re.compile(r"\b(?:[A-ZÁÉÍÓÚÂÊÔÃÕÇ][A-Za-zÁÉÍÓÚÂÊÔÃÕÇáéíóúâêôãõç'-]{3,}|\d{2,})\b")
STOP = {"Deus", "Senhor", "Lord", "God", "Then", "This", "That", "There", "These", "When", "Where", "What", "With",
        "From", "Para", "Como", "Quando", "Este", "Esta", "Isso", "Mas", "Porque", "Also", "They", "Their", "Which",
        "Capítulo", "Chapter", "Page", "Página", "Figura", "Figure", "Table", "Tabela"}


def read_jsonl(p) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(p, rows) -> None:
    with Path(p).open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.casefold())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w\s]", " ", s).split())


def correct(answer: str, gold: str) -> bool:
    """Normalised gold equals the output, or the output's first line starts with it (one term, a few words max)."""
    a = norm((answer or "").strip().split("\n")[0])
    g = norm(gold)
    return bool(g) and (a == g or a.startswith(g + " ") and len(a.split()) <= len(g.split()) + 3)


def split_of(doc: str, seed: int) -> str:
    return "dev" if int(hashlib.sha256(f"{seed}:{doc}".encode()).hexdigest(), 16) % 2 == 0 else "test"


_HEADER = re.compile(r"(?:\b(?:p|pp|pág|pag|page|cap|chap|chapter|capítulo|seção|section|fig|fl|fol)\.?|§)\s*$",
                     re.IGNORECASE)


def subset_of(item_id: str, seed: int) -> str:
    return "in" if int(hashlib.sha256(f"{seed}:subset:{item_id}".encode()).hexdigest(), 16) % 2 == 0 else "out"


def build_items(chunks: list[dict], seed: int = 42, private: set[str] | None = None, per_doc: int = 5) -> list[dict]:
    """chunks: {cid, doc_id, text}. Line-25 rules: term in >= 2 chunks of >= 2 docs, once in its sentence, not a
    STOP or private-list word, numbers >= 2 digits not page/section headers; one item per chunk; <= per_doc items per
    document and split; T-in/T-out subset by item hash."""
    private = {p.casefold() for p in (private or set())}
    df, docs_of = Counter(), {}
    for c in chunks:
        terms = set(_TERM.findall(c["text"]))
        df.update(terms)
        for t in terms:
            docs_of.setdefault(t, set()).add(c["doc_id"])
    n = len(chunks)
    items, per = [], Counter()
    for c in chunks:
        sp = split_of(c["doc_id"], seed)
        if per[(c["doc_id"], sp)] >= per_doc:
            continue
        rnd = random.Random(f"{seed}:{c['cid']}")
        cands = []
        for s in _SENT.split(c["text"]):
            w = s.split()
            if not 12 <= len(w) <= 40:
                continue
            for m in _TERM.finditer(s):
                t, pre = m.group(0), s[:m.start()]
                if t in STOP or t.casefold() in private or m.start() == 0:
                    continue
                if pre.rstrip().endswith((".", "!", "?", ":")):
                    continue
                if t.isdigit() and _HEADER.search(pre):
                    continue
                if not 2 <= df[t] <= max(2, int(0.2 * n)) or len(docs_of[t]) < 2 or s.count(t) != 1:
                    continue
                cands.append((s, t, m.start()))
        if not cands:
            continue
        s, t, i = rnd.choice(cands)
        iid = "cz-" + hashlib.sha1(f"{c['cid']}|{t}".encode()).hexdigest()[:12]
        per[(c["doc_id"], sp)] += 1
        items.append({"id": iid, "cid": c["cid"], "doc": c["doc_id"], "split": sp, "subset": subset_of(iid, seed),
                      "answer": t, "passage": s[:i] + "____" + s[i + len(t):]})
    return items


def cmd_build(a) -> int:
    out = Path(a.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: never overwrite")
    out.mkdir(parents=True, exist_ok=True)
    corpus = Path(a.corpus)
    doc_of = {r["cid"]: r["doc_id"] for r in read_jsonl(corpus / "corpus_ids.jsonl")}
    chunks = [{"cid": r["src"].split(":", 1)[1], "doc_id": doc_of[r["src"].split(":", 1)[1]], "text": r["text"]}
              for r in read_jsonl(corpus / "train.jsonl") if r.get("kind") == "raw_chunk"]
    private = set()
    if a.private_names and Path(a.private_names).exists():
        private = {x.strip() for x in Path(a.private_names).read_text(encoding="utf-8").splitlines()
                   if x.strip() and not x.startswith("#")}
    items = build_items(chunks, a.seed, private, per_doc=a.per_doc)
    for sp in ("dev", "test"):
        write_jsonl(out / f"cloze_{sp}.jsonl", [x for x in items if x["split"] == sp])
    write_jsonl(out / "cloze_all_test.jsonl", [x for x in items if x["split"] == "test"])
    rep = {"chunks": len(chunks), "items": len(items),
           **{f"{sp}_{sub}": sum(x["split"] == sp and x["subset"] == sub for x in items)
              for sp in ("dev", "test") for sub in ("in", "out")},
           "test_docs": len({x["doc"] for x in items if x["split"] == "test"}),
           "numeric_answers": sum(x["answer"].isdigit() for x in items), "seed": a.seed,
           "per_doc": a.per_doc, "ruler_version": 1 if a.per_doc == 5 else 2}
    (out / "cloze_manifest.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("ENOCLOZE_BUILD " + json.dumps(rep), flush=True)
    return 0


def cmd_sheet(a) -> int:
    """Validity sheet: per-subset random test items, blind (no model output), item key CZ-nnn."""
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwrite")
    test = read_jsonl(Path(a.cloze_dir) / "cloze_test.jsonl")
    rnd, pick = random.Random(a.seed), []
    for sub in ("in", "out"):
        xs = [x for x in test if x["subset"] == sub]
        pick += rnd.sample(xs, min(a.per_subset, len(xs)))
    rnd.shuffle(pick)
    write_jsonl(out, [{"item": f"CZ-{k:03d}", "id": x["id"], "passage": x["passage"], "answer": x["answer"]}
                      for k, x in enumerate(pick)])
    print(f"ENOCLOZE_SHEET {len(pick)}", flush=True)
    return 0


def cmd_filter(a) -> int:
    """Drop items an audit file marks invalid ({id, verdict: valid|invalid})."""
    bad = {x["id"] for x in read_jsonl(a.audit) if x.get("verdict") == "invalid"}
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwrite")
    rows = [x for x in read_jsonl(a.items) if x["id"] not in bad]
    write_jsonl(out, rows)
    print("ENOCLOZE_FILTER " + json.dumps({"kept": len(rows), "dropped": len(bad)}), flush=True)
    return 0


def cmd_gen(a) -> int:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.name}.jsonl"
    if f.exists():
        raise SystemExit(f"{f} exists: never overwrite")
    items = [x for p in a.items for x in read_jsonl(p)]
    kw = {"enable_lora": True, "max_lora_rank": a.max_lora_rank, "max_loras": 1} if a.adapter else {}
    llm = LLM(model=a.base, revision=a.base_revision, max_model_len=2048, gpu_memory_utilization=0.85, **kw)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": f"{INSTR}\n\n{x['passage']}"}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) for x in items]
    req = LoRARequest(a.name, 1, a.adapter) if a.adapter else None
    res = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=16), lora_request=req)
    write_jsonl(f, [{"id": x["id"], "split": x["split"], "doc": x["doc"], "model": a.name,
                     "answer": r.outputs[0].text} for x, r in zip(items, res)])
    print(f"ENOCLOZE_GEN {f.name} n={len(items)}", flush=True)
    return 0


def scores(out: Path, name: str, gold: dict) -> dict:
    return {r["id"]: float(correct(r["answer"], gold[r["id"]]["answer"]))
            for r in read_jsonl(out / f"{name}.jsonl") if r["id"] in gold}


def cmd_stats(a) -> int:
    from .p0_judgecheck import cboot
    gold = {x["id"]: x for p in a.items for x in read_jsonl(p)}
    out = Path(a.out)
    base = scores(out, a.base_name, gold)
    rep = {"rule_headroom": "base exact match on cloze test <= 0.50, else no training"}
    for sub in ("in", "out"):
        t = [i for i in base if gold[i]["split"] == "test" and gold[i]["subset"] == sub]
        rep[f"base_test_{sub}_em"] = round(sum(base[i] for i in t) / max(1, len(t)), 4)
        rep[f"n_test_{sub}"] = len(t)
    rep["headroom_pass"] = rep["base_test_in_em"] <= 0.50 and rep["base_test_out_em"] <= 0.50
    if a.arm_name:
        arm = scores(out, a.arm_name, gold)
        doc = {i: gold[i]["doc"] for i in gold}
        for sp in ("dev", "test"):
            for sub in ("in", "out"):
                d = {i: arm[i] - base[i] for i in arm if i in base and gold[i]["split"] == sp
                     and gold[i]["subset"] == sub}
                rep[f"{sp}_{sub}_gain"] = cboot(d, doc) if d else {"n": 0}

        def ok(r, floor):
            ci = r.get("ci95_doc_cluster")
            return bool(ci and ci[0] > 0 and r["mean"] >= floor)
        rep["G1a_pass"] = ok(rep["test_in_gain"], 0.10)   # line 25: CI lower bound > 0 AND point >= +0.10
        rep["G1b_pass"] = ok(rep["test_out_gain"], 0.03)  # line 25: CI lower bound > 0 AND point >= +0.03
    (out / f"cloze_stats_{a.arm_name or 'base'}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("ENOCLOZE_STATS " + json.dumps(rep), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--corpus", required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--private-names", default=None)
    b.add_argument("--per-doc", type=int, default=5, help="5 = ruler v1; 30 = ruler v2 (decisions.jsonl line 27)")
    sh = sub.add_parser("sheet")
    sh.add_argument("--cloze-dir", required=True, help="final cloze dir (after enocorpus tout)")
    sh.add_argument("--out", required=True)
    sh.add_argument("--per-subset", type=int, default=30)
    sh.add_argument("--seed", type=int, default=42)
    f = sub.add_parser("filter")
    f.add_argument("--items", required=True)
    f.add_argument("--audit", required=True)
    f.add_argument("--out", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--items", nargs="+", required=True)
    g.add_argument("--base", default="Qwen/Qwen3-4B")
    g.add_argument("--base-revision", required=True)
    g.add_argument("--adapter", default=None)
    g.add_argument("--max-lora-rank", type=int, default=64)
    g.add_argument("--name", required=True)
    g.add_argument("--out", required=True)
    s = sub.add_parser("stats")
    s.add_argument("--items", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--base-name", default="base")
    s.add_argument("--arm-name", default=None)
    a = ap.parse_args(argv)
    return {"build": cmd_build, "sheet": cmd_sheet, "filter": cmd_filter, "gen": cmd_gen, "stats": cmd_stats}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
