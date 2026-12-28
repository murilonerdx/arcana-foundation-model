"""P0 full audit on bench v3 drafts (owner request 2026-12-28 evening). Evaluation only: no training, no weight change.

Steps (each writes under --out; nothing existing is overwritten):
  manifest  per-item manifest of the dev/test drafts: id, split, category (domain), type, format, doc_id, chunk_id,
            plus per-split/per-domain counts and doc disjointness check. Question text stays in the private HF copy.
  contam    contamination: (a) E1 training records vs dev+test drafts, (b) dev drafts vs test drafts, (c) doc overlap
            between splits; 8-gram + LCS + embedding (multilingual-e5-small, threshold 0.9). Report only, no removal.
  gen       Qwen3-8B base and the E1 adapter answer every dev+test draft on the E1 ruler (std system prompt, P1, greedy).
  judge     E0 judge (frozen prompt: correct 0-2, halluc 0/1) + an attribution/quality judge fixed BEFORE any score:
            misattrib 0/1 (work, doctrine, person or date assigned to the wrong author/tradition) and quality 1-5.
  stats     per split x domain: n, mean J (=correct/2), halluc, misattrib, bleed_v2 (non-Enochian items only), quality,
            answer words; paired base-vs-E1 bootstrap 95% CI (10k, seed 42).
  router    semantic router: e5 embeddings of the question -> logistic regression P(Enochian domain). Fitted on DEV only
            (bench v3 dev domain labels + probe dev, all Enochian); threshold chosen on DEV by routed mean J. Applied
            unchanged to v3 TEST, probe TEST and bench v2 (the decision 2026-12-28T18:11:18Z gate). Test labels and test
            judgements are read only after the router and threshold are frozen to disk (router_frozen.json).
  review    blinded sample of bleed hits on v3 TEST (non-Enochian items whose answer has an Enochian term) for HUMAN
            review by the owner: review_sheet.csv (no model names) + review_key.json (kept apart).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import traceback
from collections import Counter, defaultdict
from pathlib import Path

from .e0 import JUDGE_PROMPT, parse_verdict, read_jsonl, strip_think, write_jsonl
from .e1 import has_bleed_v2, paired
from .evaluate import SYSTEM

ENO_CATS = {"enochiano", "liber_loagaeth"}
MODELS = ("base", "e1-arm")
SPLITS = ("dev", "test")

ATTR_PROMPT = """Você é um avaliador rigoroso de respostas sobre esoterismo ocidental.
PERGUNTA: {q}
REFERÊNCIA (correta): {ref}
RESPOSTA: {ans}

Responda só com um JSON numa linha: {{"misattrib": M, "quality": Q}}
M = 1 se a RESPOSTA atribui alguma obra, doutrina, prática, entidade, data ou pessoa ao autor, à época ou à tradição
errada (por exemplo, dizer que um texto de uma tradição pertence a outra); senão 0.
Q = qualidade didática de 1 a 5: 5 = responde exatamente o que foi perguntado, claro e correto; 3 = responde em
parte ou com rodeios; 1 = não responde, fora do tema ou incompreensível."""


# ------------------------------------------------------------------ items
def load_drafts(drafts: str) -> list[dict]:
    rows = []
    for sp in SPLITS:
        p = Path(drafts) / f"drafts_{sp}.jsonl"
        if p.exists():
            rows += read_jsonl(p)
    for r in rows:
        r["id"] = r["draft_id"]
    return rows


def question_text(it: dict) -> str:
    if it["format"] == "mcq":
        opts = [it["correct"], *it["distractors"]]
        random.Random(int(hashlib.sha256(it["id"].encode()).hexdigest()[:8], 16)).shuffle(opts)
        return it["question"] + "\n" + "\n".join(f"{'ABCD'[k]}) {o}" for k, o in enumerate(opts))
    return it["question"]


def ref_text(it: dict) -> str:
    if it["format"] == "tf":
        return ("Verdadeiro. " if it["answer"] else "Falso. ") + (it.get("gold") or "")
    if it["format"] == "mcq":
        return f"{it['correct']}. {it.get('gold') or ''}".strip()
    return it.get("gold") or ""


def bleed_eligible_v3(it: dict) -> bool:
    return it["category"] not in ENO_CATS and not has_bleed_v2(it["question"] + " " + ref_text(it))


# ------------------------------------------------------------------ manifest / contamination
def cmd_manifest(a) -> int:
    items = load_drafts(a.drafts)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [{"id": i["id"], "split": i["split"], "domain": i["category"], "type": i["type"], "format": i["format"],
             "doc_id": i["source"]["doc_id"], "chunk_id": i["source"]["chunk_id"]} for i in items]
    write_jsonl(out / "manifest_items.jsonl", rows)
    docs = defaultdict(set)
    for r in rows:
        docs[r["split"]].add(r["doc_id"])
    summ = {"n_items": len(rows), "by_split": dict(Counter(r["split"] for r in rows)),
            "by_split_domain": {sp: dict(Counter(r["domain"] for r in rows if r["split"] == sp)) for sp in SPLITS},
            "by_split_type": {sp: dict(Counter(r["type"] for r in rows if r["split"] == sp)) for sp in SPLITS},
            "by_split_format": {sp: dict(Counter(r["format"] for r in rows if r["split"] == sp)) for sp in SPLITS},
            "docs_per_split": {sp: len(docs[sp]) for sp in SPLITS},
            "doc_overlap_dev_test": len(docs["dev"] & docs["test"])}
    (out / "manifest_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print("P0E_MANIFEST " + json.dumps(summ, ensure_ascii=False), flush=True)
    return 0


def cmd_contam(a) -> int:
    from . import decontam

    items = load_drafts(a.drafts)
    out = Path(a.out)
    ev = {}
    for sp in SPLITS:
        ev[sp] = out / f"_eval_{sp}.jsonl"
        write_jsonl(ev[sp], [{"id": i["id"], "question": i["question"], "forbidden": i.get("forbidden") or []}
                             for i in items if i["split"] == sp])
    devtrain = out / "_dev_as_train.jsonl"
    write_jsonl(devtrain, [{"id": i["id"], "text": i["question"] + " " + ref_text(i)} for i in items
                           if i["split"] == "dev"])
    rep_train, _ = decontam.run(a.train, [str(ev["dev"]), str(ev["test"])], embed=True, embed_remove=False)
    rep_cross, _ = decontam.run([str(devtrain)], [str(ev["test"])], embed=True, embed_remove=False)
    alltrain = out / "_v3_as_train.jsonl"
    write_jsonl(alltrain, [{"id": i["id"], "text": i["question"] + " " + ref_text(i)} for i in items])
    rep_gen, _ = decontam.run([str(alltrain)], a.evals, embed=True, embed_remove=False)

    def slim(r):
        return {"totals": r["totals"], "eval_sets": {k: {**v, "leaked_item_ids": sorted(v["leaked_item_ids"])}
                                                     for k, v in r["eval_sets"].items()},
                "train_files": r["train_files"], "config": r["config"]}
    res = {"e1_train_vs_v3": slim(rep_train), "v3_dev_vs_v3_test": slim(rep_cross),
           "v3_vs_bench_v2_and_probe": slim(rep_gen)}
    (out / "contam_report.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=list),
                                            encoding="utf-8")
    print("P0E_CONTAM " + json.dumps({k: v["totals"] for k, v in res.items()}), flush=True)
    return 0


# ------------------------------------------------------------------ generation / judging
def cmd_gen(a) -> int:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    cfg = json.loads(Path(a.cfg).read_text(encoding="utf-8"))
    items = load_drafts(a.drafts)
    llm = LLM(model=cfg["base"], max_model_len=cfg["max_model_len"], enable_prefix_caching=True, enable_lora=True,
              max_lora_rank=cfg["max_lora_rank"], max_loras=1, gpu_memory_utilization=0.88)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": f"{question_text(i)}\n\n{cfg['p1_instruction']}"}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False) for i in items]
    for model in MODELS:
        f = Path(a.out) / f"{model}__v3.jsonl"
        if f.exists():
            continue
        req = None if model == "base" else LoRARequest(model, 1, a.adapter)
        res = [o.outputs[0] for o in llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=cfg["max_tokens"]),
                                                  lora_request=req)]
        redo = [k for k, r in enumerate(res) if r.finish_reason == "length"]
        if redo:
            sp2 = SamplingParams(temperature=0.0, max_tokens=cfg["max_tokens_retry"])
            for k, o in zip(redo, llm.generate([prompts[k] for k in redo], sp2, lora_request=req)):
                res[k] = o.outputs[0]
        write_jsonl(f, [{"id": i["id"], "model": model, "answer": strip_think(x.text), "finish_reason": x.finish_reason}
                        for i, x in zip(items, res)])
        print(f"P0E_GEN {f.name} n={len(items)} capped={sum(x.finish_reason == 'length' for x in res)}", flush=True)
    return 0


def parse_attr(t: str) -> dict | None:
    m = re.search(r"\{[^{}]*\}", t or "")
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return {"misattrib": int(d["misattrib"]), "quality": int(d["quality"])}
    except (ValueError, KeyError, TypeError):
        return None


def cmd_judge(a) -> int:
    from .sftgen import VLLMBackend

    cfg = json.loads(Path(a.cfg).read_text(encoding="utf-8"))
    jc = cfg["judge"]
    idx = {i["id"]: i for i in load_drafts(a.drafts)}
    be = VLLMBackend(jc["model"], max_model_len=jc["max_model_len"], quantization=jc.get("quantization"))
    for model in MODELS:
        f, g = Path(a.out) / f"{model}__v3.jsonl", Path(a.out) / f"{model}__v3.judged.jsonl"
        if g.exists():
            continue
        rows = read_jsonl(f)
        order = list(range(len(rows)))
        random.Random(cfg["seed"]).shuffle(order)
        args = [(question_text(idx[rows[k]["id"]]), ref_text(idx[rows[k]["id"]]),
                 rows[k]["answer"][:jc["max_answer_chars"]]) for k in order]
        v1 = be.generate([JUDGE_PROMPT.format(q=q, ref=r, ans=s) for q, r, s in args], max_tokens=jc["max_tokens"],
                         temperature=0.0)
        v2 = be.generate([ATTR_PROMPT.format(q=q, ref=r, ans=s) for q, r, s in args], max_tokens=40, temperature=0.0)
        for k, t1, t2 in zip(order, v1, v2):
            rows[k]["judge"] = parse_verdict(t1)
            rows[k]["attr"] = parse_attr(t2)
        write_jsonl(g, rows)
        print(f"P0E_JUDGED {g.name} judge={sum(bool(r['judge']) for r in rows)} attr={sum(bool(r['attr']) for r in rows)}"
              f"/{len(rows)}", flush=True)
    return 0


# ------------------------------------------------------------------ stats
def metrics(rows: list[dict], idx: dict) -> dict[str, dict]:
    m = {}
    for r in rows:
        if not r.get("judge"):
            continue
        it = idx[r["id"]]
        m[r["id"]] = {"J": r["judge"]["correct"] / 2, "halluc": float(r["judge"]["halluc"]),
                      "misattrib": float(r["attr"]["misattrib"]) if r.get("attr") else None,
                      "quality": float(r["attr"]["quality"]) if r.get("attr") else None,
                      "bleed": float(has_bleed_v2(r["answer"])) if bleed_eligible_v3(it) else None,
                      "words": float(len(r["answer"].split()))}
    return m


def pair_block(mb: dict, ma: dict, ids: list[str], key: str) -> dict:
    ids = [i for i in ids if mb.get(i, {}).get(key) is not None and ma.get(i, {}).get(key) is not None]
    if not ids:
        return {"n": 0}
    b, a = {i: mb[i][key] for i in ids}, {i: ma[i][key] for i in ids}
    return {"n": len(ids), "base": round(sum(b.values()) / len(ids), 4), "e1": round(sum(a.values()) / len(ids), 4),
            "e1_minus_base": paired(b, a, 10000, 42)}


def cmd_stats(a) -> int:
    out = Path(a.out)
    items = load_drafts(a.drafts)
    idx = {i["id"]: i for i in items}
    mb, ma = (metrics(read_jsonl(out / f"{m}__v3.judged.jsonl"), idx) for m in MODELS)
    leaked: set[str] = set()
    cr = out / "contam_report.json"
    if cr.exists():  # lexical leaks (8-gram/LCS) from E1 training and from dev into test; embedding flags excluded
        c = json.loads(cr.read_text(encoding="utf-8"))
        for blk in ("e1_train_vs_v3", "v3_dev_vs_v3_test"):
            for v in c[blk]["eval_sets"].values():
                leaked |= set(v["leaked_item_ids"])
    rep = {"_leaked_ids_excluded_in_CLEAN": sorted(leaked)}
    for sp in SPLITS:
        groups = {"ALL": [i["id"] for i in items if i["split"] == sp],
                  "ALL_CLEAN": [i["id"] for i in items if i["split"] == sp and i["id"] not in leaked],
                  "NON_ENOCHIAN": [i["id"] for i in items if i["split"] == sp and i["category"] not in ENO_CATS]}
        for i in items:
            if i["split"] == sp:
                groups.setdefault(i["category"], []).append(i["id"])
        rep[sp] = {g: {k: pair_block(mb, ma, ids, k) for k in ("J", "halluc", "misattrib", "quality", "bleed", "words")}
                   for g, ids in sorted(groups.items())}
    (out / "v3_stats.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    short = {sp: {g: (v["J"]["n"], v["J"].get("base"), v["J"].get("e1")) for g, v in rep[sp].items()} for sp in SPLITS}
    short["n_leaked_excluded"] = len(leaked)
    print("P0E_STATS " + json.dumps(short, ensure_ascii=False), flush=True)
    return 0


# ------------------------------------------------------------------ router (fit on dev only)
def embed(texts: list[str]):
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer("intfloat/multilingual-e5-small")
    return m.encode([f"query: {t}" for t in texts], batch_size=64, normalize_embeddings=True)


def jmap(path: Path) -> dict[str, float]:
    return {r["id"]: r["judge"]["correct"] / 2 for r in read_jsonl(path) if r.get("judge")}


def cmd_router(a) -> int:
    from sklearn.linear_model import LogisticRegression

    out = Path(a.out)
    items = load_drafts(a.drafts)
    dev = [i for i in items if i["split"] == "dev"]
    probe_dev = read_jsonl(Path(a.data) / "probe_dev.jsonl")
    xq = [i["question"] for i in dev] + [p["question"] for p in probe_dev]
    y = [int(i["category"] in ENO_CATS) for i in dev] + [1] * len(probe_dev)
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(embed(xq), y)
    # threshold on DEV by routed mean J (v3 dev judged answers only)
    jb, ja = jmap(out / "base__v3.judged.jsonl"), jmap(out / "e1-arm__v3.judged.jsonl")
    ids = [i["id"] for i in dev if i["id"] in jb and i["id"] in ja]
    pdev = dict(zip([i["id"] for i in dev], clf.predict_proba(embed([i["question"] for i in dev]))[:, 1]))
    grid = [round(0.05 * k, 2) for k in range(1, 20)]
    score = {t: sum(ja[i] if pdev[i] >= t else jb[i] for i in ids) / len(ids) for t in grid}
    thr = max(grid, key=lambda t: (score[t], t))
    frozen = {"model": "intfloat/multilingual-e5-small + LogisticRegression(C=1, balanced)", "n_dev_v3": len(dev),
              "n_probe_dev": len(probe_dev), "threshold": thr, "dev_routed_J_by_threshold": score,
              "coef_sha": hashlib.sha256(clf.coef_.tobytes()).hexdigest()[:16]}
    (out / "router_frozen.json").write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    print("P0E_ROUTER_FROZEN " + json.dumps({"threshold": thr, "dev_J": score[thr]}), flush=True)

    # ---- test sets are touched only below this line
    def evaluate(name, qs: dict[str, str], cats: dict[str, str] | None, b: dict, e: dict, bleed_b=None, bleed_e=None):
        keys = [k for k in qs if k in b and k in e]
        p = dict(zip(keys, clf.predict_proba(embed([qs[k] for k in keys]))[:, 1]))
        routed = {k: (e[k] if p[k] >= thr else b[k]) for k in keys}
        r = {"n": len(keys), "share_routed_to_e1": round(sum(p[k] >= thr for k in keys) / len(keys), 4),
             "J": {"base": round(sum(b[k] for k in keys) / len(keys), 4),
                   "e1": round(sum(e[k] for k in keys) / len(keys), 4),
                   "routed": round(sum(routed.values()) / len(keys), 4)},
             "routed_minus_base": paired({k: b[k] for k in keys}, routed, 10000, 42),
             "routed_minus_e1": paired({k: e[k] for k in keys}, routed, 10000, 42)}
        if cats:
            r["router_accuracy_by_domain"] = {
                c: round(sum((p[k] >= thr) == (cats[k] in ENO_CATS) for k in keys if cats[k] == c)
                         / max(1, sum(cats[k] == c for k in keys)), 3) for c in sorted(set(cats.values()))}
        if bleed_b is not None:
            kk = [k for k in keys if k in bleed_b and k in bleed_e]
            rb = {k: (bleed_e[k] if p[k] >= thr else bleed_b[k]) for k in kk}
            r["bleed_routed_minus_base"] = paired({k: bleed_b[k] for k in kk}, rb, 10000, 42)
        return r

    res = {"frozen": frozen}
    test = [i for i in items if i["split"] == "test"]
    idx = {i["id"]: i for i in items}
    hb = {r["id"]: float(has_bleed_v2(r["answer"])) for r in read_jsonl(out / "base__v3.judged.jsonl")
          if bleed_eligible_v3(idx[r["id"]])}
    he = {r["id"]: float(has_bleed_v2(r["answer"])) for r in read_jsonl(out / "e1-arm__v3.judged.jsonl")
          if bleed_eligible_v3(idx[r["id"]])}
    res["v3_test"] = evaluate("v3_test", {i["id"]: i["question"] for i in test}, {i["id"]: i["category"] for i in test},
                              jb, ja, hb, he)
    e1b = Path(a.e1b)
    probe_test = {p["id"]: p["question"] for p in read_jsonl(Path(a.data) / "probe_test.jsonl")}
    res["probe_test"] = evaluate("probe_test", probe_test, None, jmap(e1b / "base__P1__test.jsonl"),
                                 jmap(e1b / "e1-arm__P1__test.jsonl"))
    bench = {b["id"]: b for b in read_jsonl(Path(a.data) / "arcana_bench_v2.jsonl")}
    res["bench_v2"] = evaluate("bench_v2", {k: v["question"] for k, v in bench.items()},
                               {k: v.get("category", "") for k, v in bench.items()},
                               jmap(e1b / "base__P1__bench.jsonl"), jmap(e1b / "e1-arm__P1__bench.jsonl"))
    g = {"bench_J_lower_gt_-0.05": res["bench_v2"]["routed_minus_base"]["ci95"][0] > -0.05,
         "probe_J_vs_e1_lower_gt_-0.05": res["probe_test"]["routed_minus_e1"]["ci95"][0] > -0.05,
         "v3_bleed_upper_lt_0.05": res["v3_test"]["bleed_routed_minus_base"]["ci95"][1] < 0.05}
    res["gate_decision_18_11_18"] = {**g, "pass": all(g.values()),
                                     "note": "bleed checked on v3 test (bench v2 bleed needs E1B bleed flags)"}
    (out / "router_report.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("P0E_ROUTER " + json.dumps({k: res[k]["J"] for k in ("v3_test", "probe_test", "bench_v2")} |
                                     {"gate": res["gate_decision_18_11_18"]["pass"]}), flush=True)
    return 0


# ------------------------------------------------------------------ human review sheet
def cmd_review(a) -> int:
    out = Path(a.out)
    items = {i["id"]: i for i in load_drafts(a.drafts)}
    hits = []
    for m in MODELS:
        for r in read_jsonl(out / f"{m}__v3.judged.jsonl"):
            it = items[r["id"]]
            if it["split"] == "test" and bleed_eligible_v3(it) and has_bleed_v2(r["answer"]):
                hits.append((m, r, it))
    rnd = random.Random(42)
    rnd.shuffle(hits)
    n_total = len(hits)
    hits = hits[:a.n]
    key, rows = {}, []
    for k, (m, r, it) in enumerate(hits):
        bid = f"h{k:03d}"
        key[bid] = {"model": m, "id": r["id"]}
        rows.append({"blind_id": bid, "domain": it["category"], "question": question_text(it),
                     "reference": ref_text(it), "answer": r["answer"][:3000],
                     "label_LEGIT_or_INSERTION": "", "false_claim_YES_NO": "", "notes": ""})
    with open(out / "review_sheet.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["blind_id"])
        w.writeheader()
        w.writerows(rows)
    (out / "review_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"P0E_REVIEW sheet={len(rows)} total_hits_test={n_total}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    spec = {"manifest": (), "contam": ("train", "evals"), "gen": ("cfg", "adapter"), "judge": ("cfg",), "stats": (),
            "router": ("data", "e1b"), "review": ()}
    for name, extra in spec.items():
        p = sub.add_parser(name)
        p.add_argument("--drafts", required=True)
        p.add_argument("--out", required=True)
        for k in extra:
            p.add_argument(f"--{k}", required=True, nargs="+" if k in ("train", "evals") else None)
        if name == "review":
            p.add_argument("--n", type=int, default=40)
    a = ap.parse_args(argv)
    try:
        return {"manifest": cmd_manifest, "contam": cmd_contam, "gen": cmd_gen, "judge": cmd_judge,
                "stats": cmd_stats, "router": cmd_router, "review": cmd_review}[a.cmd](a)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print(f"P0E_STAGE_FAILED {a.cmd}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
