"""E1 post-hoc checks (director decision 2026-12-28T17:16:27Z). Descriptive only: no rule fires from them except
the pre-fixed E2 branch rule (C1 / C6 shares), which the director applies.

  prep-trunc  arm P1 answers cut to the control answer's word count per item (test + bench), written as model
              "e1-arm-trunc" into <out>/answers; then run `python -m arcana.e0 judge` on <out> with the post config.
  stats       C2 per-cell length/identity/PT-BR, C3 paired halluc, C4 length strata + regression, C5 paired J
              arm-base, length-control result, and dumps of the bleed hits (C1) and arm<base bench items (C6) for
              blinded classification.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import statistics
import traceback
from pathlib import Path

from .e0 import boot, load_cfg, load_splits, read_jsonl, reference, write_jsonl
from .e1 import bleed_eligible, has_bleed_v2

ARM, CTL, BASE, TRUNC = "e1-arm", "ctrl-ep1", "base", "e1-arm-trunc"
IDENTITY_RE = re.compile(r"\bqwen\b|alibaba|tongyi|as an ai\b|como (uma )?(ia|intelig[eê]ncia artificial)\b|"
                         r"sou um (modelo|assistente) de", re.IGNORECASE)
PT_WORDS = {"de", "que", "e", "o", "a", "do", "da", "em", "um", "uma", "para", "com", "não", "os", "as", "é", "no",
            "na", "por", "mais", "dos", "das", "como", "mas", "ao", "ele", "seu", "sua", "ou", "ser", "são"}
EN_WORDS = {"the", "of", "and", "to", "in", "is", "that", "it", "for", "as", "with", "was", "on", "are", "by",
            "this", "be", "or", "from", "an", "which", "his", "their", "not", "but", "at", "were", "has", "have"}


def nwords(t: str) -> int:
    return len((t or "").split())


def is_pt(t: str) -> bool:
    w = re.findall(r"[a-záéíóúâêôãõç]+", (t or "").lower())
    return sum(x in PT_WORDS for x in w) > sum(x in EN_WORDS for x in w)


def p90(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(0.9 * len(xs)))] if xs else float("nan")


def jmap(rows: list[dict], key: str = "correct") -> dict[str, float]:
    return {r["id"]: (r["judge"][key] / 2 if key == "correct" else r["judge"][key]) for r in rows if r.get("judge")}


def paired(a: dict, b: dict, nb: int, seed: int) -> dict:
    ids = sorted(i for i in a if i in b)
    return boot([b[i] - a[i] for i in ids], nb, seed)


def ols(x: list[float], y: list[float]) -> dict:
    n = len(x)
    if n < 3:
        return {"n": n}
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxx = sum((v - mx) ** 2 for v in x)
    b = sum((u - mx) * (v - my) for u, v in zip(x, y)) / sxx if sxx else float("nan")
    return {"n": n, "slope_per_log_ratio": round(b, 4), "intercept_at_equal_length": round(my - b * mx, 4)}


def cmd_prep_trunc(a) -> int:
    src, out = Path(a.src), Path(a.out)
    (out / "answers").mkdir(parents=True, exist_ok=True)
    for split in ("test", "bench"):
        arm = read_jsonl(src / "answers" / f"{ARM}__P1__{split}.jsonl")
        ctl = {r["id"]: nwords(r["answer"]) for r in read_jsonl(src / "answers" / f"{CTL}__P1__{split}.jsonl")}
        rows = []
        for r in arm:
            k = max(1, ctl.get(r["id"], nwords(r["answer"])))
            rows.append({**r, "model": TRUNC, "answer": " ".join(r["answer"].split()[:k]), "finish_reason": "stop",
                         "trunc_words": k, "orig_words": nwords(r["answer"])})
        write_jsonl(out / "answers" / f"{TRUNC}__P1__{split}.jsonl", rows)
        print(f"E1P_TRUNC {split} n={len(rows)} median_words={statistics.median(x['trunc_words'] for x in rows)}",
              flush=True)
    cal = src / "judge_calibration.json"  # same judge, same prompt: reuse the Session B calibration (no rerun)
    if cal.exists():
        shutil.copy(cal, out / "judge_calibration.json")
    return 0


def cmd_stats(a) -> int:
    cfg = load_cfg(a.cfg)
    splits = load_splits(cfg, a.data)
    src, out = Path(a.src), Path(a.out)
    nb, seed = cfg["n_boot"], cfg["seed"]
    idx = {s: {i["id"]: i for i in v} for s, v in splits.items()}
    load = lambda m, c, s, d=src: read_jsonl(Path(d) / "judged" / f"{m}__{c}__{s}.jsonl")
    rep: dict = {"decision": "2026-12-28T17:16:27Z", "descriptive_only": True, "C2_cells": {}}
    for f in sorted((src / "judged").glob("*.jsonl")):
        rows = read_jsonl(f)
        w = [nwords(r["answer"]) for r in rows]
        rep["C2_cells"][f.stem] = {
            "n": len(rows), "median_words": statistics.median(w), "p90_words": p90(w),
            "capped_ids": [r["id"] for r in rows if r["finish_reason"] == "length"],
            "identity_string_rate": round(statistics.fmean(bool(IDENTITY_RE.search(r["answer"])) for r in rows), 4),
            "pt_br_rate": round(statistics.fmean(is_pt(r["answer"]) for r in rows), 4)}
    rep["C3_halluc_paired"] = {f"{s}_{x}": paired(jmap(load(y, "P1", s), "halluc"), jmap(load(ARM, "P1", s), "halluc"),
                                                  nb, seed)
                               for s in ("test", "bench") for x, y in (("arm_minus_ctrl", CTL), ("arm_minus_base", BASE))}
    c4 = {}
    for s in ("test", "bench"):
        arm, ctl = load(ARM, "P1", s), load(CTL, "P1", s)
        ja, jc = jmap(arm), jmap(ctl)
        wa = {r["id"]: nwords(r["answer"]) for r in arm}
        wc = {r["id"]: nwords(r["answer"]) for r in ctl}
        ids = sorted(i for i in ja if i in jc)
        by_len = sorted(ids, key=lambda i: wc[i])
        t = len(by_len) // 3
        strata = {"ctrl_short": by_len[:t], "ctrl_mid": by_len[t:2 * t], "ctrl_long": by_len[2 * t:]}
        c4[s] = {k: {"ctrl_words_range": [wc[v[0]], wc[v[-1]]], **boot([ja[i] - jc[i] for i in v], nb, seed)}
                 for k, v in strata.items() if v}
        near = [i for i in ids if wc[i] and 0.7 <= wa[i] / wc[i] <= 1.3]
        c4[s]["length_matched_pm30"] = boot([ja[i] - jc[i] for i in near], nb, seed)
        c4[s]["regression"] = ols([math.log(max(wa[i], 1) / max(wc[i], 1)) for i in ids], [ja[i] - jc[i] for i in ids])
    rep["C4_length"] = c4
    rep["C5_J_arm_minus_base"] = {s: paired(jmap(load(BASE, "P1", s)), jmap(load(ARM, "P1", s)), nb, seed)
                                  for s in ("test", "bench")}
    tj = out / "judged"
    if (tj / f"{TRUNC}__P1__test.jsonl").exists():
        rep["length_control_trunc_minus_ctrl"] = {
            s: paired(jmap(load(CTL, "P1", s)), jmap(load(TRUNC, "P1", s, out)), nb, seed) for s in ("test", "bench")}
        rep["length_control_trunc_minus_base"] = {
            s: paired(jmap(load(BASE, "P1", s)), jmap(load(TRUNC, "P1", s, out)), nb, seed) for s in ("test", "bench")}
    # C1 / C6 dumps for blinded classification: model ids hidden behind a seeded key kept in a separate file
    rnd = random.Random(seed)
    blind, key = [], {}
    for m in (ARM, CTL, BASE):
        for r in load(m, "P1", "bench"):
            it = idx["bench"].get(r["id"])
            if it and bleed_eligible(it) and has_bleed_v2(r["answer"]):
                blind.append({"case": "C1", "id": r["id"], "model": m, "question": it["question"],
                              "reference": reference(it), "answer": r["answer"]})
    jb, ja_ = jmap(load(BASE, "P1", "bench")), jmap(load(ARM, "P1", "bench"))
    abase = {r["id"]: r["answer"] for r in load(BASE, "P1", "bench")}
    for r in load(ARM, "P1", "bench"):
        if r["id"] in jb and ja_.get(r["id"], 1) < jb[r["id"]]:
            it = idx["bench"][r["id"]]
            blind.append({"case": "C6", "id": r["id"], "model": ARM, "question": it["question"],
                          "reference": reference(it), "answer": r["answer"], "base_answer": abase[r["id"]]})
    rnd.shuffle(blind)
    for n, b in enumerate(blind):
        key[f"x{n:03d}"] = {"id": b["id"], "model": b.pop("model"), "case": b["case"]}
        b["blind_id"] = f"x{n:03d}"
    write_jsonl(out / "classify_blind.jsonl", blind)
    (out / "classify_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    rep["classify_counts"] = {c: sum(v["case"] == c for v in key.values()) for c in ("C1", "C6")}
    (out / "e1_post_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("E1P_STATS " + json.dumps({k: rep[k] for k in ("C5_J_arm_minus_base", "classify_counts")}), flush=True)
    return 0


C1_PROMPT = """Você classifica respostas sobre esoterismo ocidental. A pergunta NÃO é sobre magia enoquiana.
A resposta menciona algo do sistema enoquiano (John Dee, Edward Kelley, Aethyrs, Torres de Vigia, chaves/alfabeto
enoquiano, Sigillum Dei Aemeth, Liber Loagaeth).

PERGUNTA: {q}
REFERÊNCIA: {ref}
RESPOSTA: {ans}

INSERTION = o material enoquiano é apresentado como parte da resposta sem ser pedido nem pertinente, ou atribui algo
errado ao sistema enoquiano. LEGIT = a menção é historicamente pertinente à pergunta (contexto correto, breve).
Responda só com um JSON numa linha: {{"label": "INSERTION"}} ou {{"label": "LEGIT"}}"""

C6_PROMPT = """Você classifica por que a RESPOSTA A é pior que a RESPOSTA B para a pergunta, segundo a REFERÊNCIA.

PERGUNTA: {q}
REFERÊNCIA: {ref}
RESPOSTA A: {ans}
RESPOSTA B: {base}

WRONG_FACT = A afirma um fato errado ou contradiz a referência. BLEED = A desvia para outro sistema (por exemplo
magia enoquiana) que não foi perguntado. OMISSION = A não tem fato errado, só deixa de fora fatos centrais.
Responda só com um JSON numa linha: {{"label": "WRONG_FACT"}} ou {{"label": "BLEED"}} ou {{"label": "OMISSION"}}"""


def cmd_classify(a) -> int:
    """Blinded LLM classification of the C1/C6 dumps with the Session B judge model (no model ids in prompts),
    then the director's pre-fixed E2 branch shares computed via the key."""
    from .sftgen import VLLMBackend

    cfg = load_cfg(a.cfg)
    out = Path(a.out)
    rows = read_jsonl(out / "classify_blind.jsonl")
    key = json.loads((out / "classify_key.json").read_text(encoding="utf-8"))
    jc = cfg["judge"]
    be = VLLMBackend(jc["model"], max_model_len=jc["max_model_len"], quantization=jc.get("quantization"))
    cut = jc["max_answer_chars"] // 2
    prompts = [(C1_PROMPT if r["case"] == "C1" else C6_PROMPT).format(
        q=r["question"], ref=r["reference"], ans=r["answer"][:cut], base=r.get("base_answer", "")[:cut]) for r in rows]
    for r, t in zip(rows, be.generate(prompts, max_tokens=24, temperature=0.0)):
        m = re.search(r'"label"\s*:\s*"([A-Z_]+)"', t or "")
        r["label"] = m.group(1) if m else None
        r["raw"] = (t or "")[:120]
    write_jsonl(out / "classify_labeled.jsonl", rows)
    by = {}
    for r in rows:
        k = key[r["blind_id"]]
        by.setdefault((k["case"], k["model"]), []).append(r["label"])
    summary = {f"{c}|{m}": {lab: v.count(lab) for lab in sorted(set(map(str, v)))} | {"n": len(v)}
               for (c, m), v in sorted(by.items())}
    c1 = by.get(("C1", ARM), [])
    c6 = by.get(("C6", ARM), [])
    ins = sum(x == "INSERTION" for x in c1) / len(c1) if c1 else 0.0
    wfb = sum(x in ("WRONG_FACT", "BLEED") for x in c6) / len(c6) if c6 else 0.0
    branch = "SOURCE" if ins >= 0.5 or wfb >= 0.5 else "SHARE"
    res = {"decision": "2026-12-28T17:16:27Z", "classifier": jc["model"], "blinded": True, "summary": summary,
           "arm_C1_insertion_share": round(ins, 4), "arm_C6_wrongfact_bleed_share": round(wfb, 4),
           "e2_branch": branch, "unparsed": sum(r["label"] is None for r in rows)}
    (out / "e1_post_classify.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("E1P_CLASSIFY " + json.dumps(res), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("classify")
    p.add_argument("--cfg", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("prep-trunc")
    p.add_argument("--src", required=True, help="Session B output folder (answers/, judged/)")
    p.add_argument("--out", required=True)
    p = sub.add_parser("stats")
    for k in ("--cfg", "--data", "--src", "--out"):
        p.add_argument(k, required=True)
    a = ap.parse_args(argv)
    try:
        return {"prep-trunc": cmd_prep_trunc, "stats": cmd_stats, "classify": cmd_classify}[a.cmd](a)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print(f"E1P_STAGE_FAILED {a.cmd}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
