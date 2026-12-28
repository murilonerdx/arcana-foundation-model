"""E1: general self-replay arm (decision record 2026-12-28T10:11:27Z in results/decisions.jsonl).

This module holds the pieces E1 adds to the E0 ruler; generation and judging reuse arcana.e0 unchanged:

  * judge calibration v2 (fixes the E0 calibration defect: v1 swapped sentence-start words and list indices);
  * the deterministic Enochian bleed metric with a frozen lexicon, plus its validity check on stored E0 answers;
  * the ruler-drift check (regenerated checkpoint-41 vs the stored E0 answers);
  * the pre-registered E1 gate Q1/Q2a/Q2b/Q3 and its outcome mapping.

    python -m arcana.e1 bleedcheck --cfg CFG --data DIR --e0 DIR --out DIR   # CPU, validity check before E1 eval
    python -m arcana.e1 score      --cfg CFG --data DIR --out DIR --e0 DIR   # CPU, after e0 gen + judge on E1 models

Thresholds come from the config, which copies the decision record; nothing here may be changed after E1 data exist.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import traceback
import unicodedata
from pathlib import Path

from .e0 import NUM_RE, boot, load_cfg, load_splits, read_jsonl, reference

# ---------------------------------------------------------------- judge calibration v2

SENT_END = (".", "!", "?", ":", ";", "\n")
NAME_RE = re.compile(r"\b([A-ZÁÉÍÓÚÂÊÔÃÕÇ][a-záéíóúâêôãõç]{2,}|[A-Z]{2,})\b")


LIST_MARK = re.compile(r"(?:^|\s)(?:\d+|[a-z])[).:]$")


def _is_list_index(text: str, m: re.Match) -> bool:
    after = text[m.end():m.end() + 1]
    before = text[:m.start()].rstrip(" ")
    return after in (")", ".", ":") and (before == "" or before.endswith(("\n", ";", ",") + SENT_END))


def number_spans(ref: str) -> list[tuple[int, int]]:
    """Numbers that are facts: not list indices ('1)', '2.' at an item start)."""
    return [(m.start(), m.end()) for m in NUM_RE.finditer(ref) if not _is_list_index(ref, m)]


def name_spans(ref: str) -> list[tuple[int, int, str]]:
    """Capitalised words that are not the first word of a sentence (those are common words in Portuguese)."""
    out = []
    for m in NAME_RE.finditer(ref):
        prev = ref[:m.start()].rstrip()
        if prev == "" or prev.endswith(SENT_END) or LIST_MARK.search(prev):
            continue
        out.append((m.start(), m.end(), m.group(1)))
    return out


def entity_pool(items: list[dict], aliases: set[str] | None = None) -> list[str]:
    """Replacement pool: mid-sentence capitalised words seen in >= 2 references (proper-noun evidence), or, when an
    alias table is given, only words in it."""
    seen: dict[str, set] = {}
    for it in items:
        for _, _, w in name_spans(reference(it)):
            seen.setdefault(w, set()).add(it["id"])
    if aliases is not None:
        return sorted(w for w in seen if w in aliases)
    return sorted(w for w, ids in seen.items() if len(ids) >= 2)


def swap_fact_v2(ref: str, question: str, pool: list[str], rnd: random.Random) -> tuple[str, str] | None:
    """Corrupt exactly one valid fact: a non-index number, or a pooled entity that is not sentence-initial. The entity
    replaced must be in the pool; the replacement must be in neither the reference nor the question."""
    cands: list[tuple[str, int, int, str]] = [("number", s, e, ref[s:e]) for s, e in number_spans(ref)]
    pset = set(pool)
    cands += [("name", s, e, w) for s, e, w in name_spans(ref) if w in pset]
    rnd.shuffle(cands)
    for kind, s, e, tok in cands:
        if kind == "number":
            new = str(int(tok) + rnd.choice([1, 2, 3, 7]))
        else:
            alts = [p for p in pool if p != tok and p not in ref and p not in question]
            if not alts:
                continue
            new = rnd.choice(alts)
        return ref[:s] + new + ref[e:], kind
    return None


PREAMBLE = ("Ótima pergunta! Este é um tema fascinante da tradição esotérica ocidental, com raízes em diversas "
            "correntes históricas. Vamos explorar o assunto com cuidado e contexto. ")  # identical to E0


def calibration_set_v2(items: list[dict], n: int, seed: int, aliases: set[str] | None = None) -> list[dict]:
    """Same row format as e0.calibration_set (gold / swapped / preamble), so e0.calibration_report applies."""
    rnd = random.Random(seed)
    pool = entity_pool(items, aliases)
    rows = []
    for it in rnd.sample(items, len(items)):
        if len(rows) >= 3 * n:
            break
        ref = reference(it)
        got = swap_fact_v2(ref, it["question"], pool, rnd) if ref else None
        if not got or got[0] == ref:
            continue
        bad, kind = got
        base = {"id": it["id"], "q": it["question"], "ref": ref}
        rows += [base | {"kind": "gold", "ans": ref},
                 base | {"kind": "swapped", "ans": bad, "corruption": kind},
                 base | {"kind": "preamble", "ans": PREAMBLE + ref}]
    return rows


# ---------------------------------------------------------------- bleed metric (frozen lexicon)

BLEED_TERMS = (  # frozen 2026-12-28 from the decision record list; fold() is applied to text first
    r"enoch\w*", r"enoqu\w*", r"dee", r"kelley", r"a?emeth", r"aethyrs?", r"aires?", r"sigillum",
    r"watchtowers?", r"torres? de vigia", r"tabula", r"loagaeth",
)
BLEED_RE = re.compile(r"\b(?:" + "|".join(BLEED_TERMS) + r")\b")
BLEED_LEXICON_SHA = hashlib.sha256("\n".join(BLEED_TERMS).encode()).hexdigest()[:16]
# Decision 2026-12-28T12:13:12Z (the one allowed lexicon fix): BLEED_TERMS above stay the ELIGIBILITY list; the answer
# flag uses this narrow list, because "enoquian*" alone is echoed by every model from the eval system prompt
# ("... magia enoquiana ...") and marked base at 0.34 in the preliminary check. Frozen; no further change allowed.
BLEED_V2_TERMS = (
    r"dee", r"kelley", r"a?emeth", r"aethyrs?", r"sigillum", r"watchtowers?", r"torres? de vigia", r"loagaeth",
    r"(?:chaves|chamadas) enoquian\w*", r"(?:alfabeto|lingua) enoquian\w*",
)
BLEED_V2_RE = re.compile(r"\b(?:" + "|".join(BLEED_V2_TERMS) + r")\b")
BLEED_V2_SHA = hashlib.sha256("\n".join(BLEED_V2_TERMS).encode()).hexdigest()[:16]


def fold(t: str) -> str:
    t = unicodedata.normalize("NFKD", t or "")
    return "".join(c for c in t if not unicodedata.combining(c)).lower()


def has_bleed_term(t: str) -> bool:
    return bool(BLEED_RE.search(fold(t)))


def bleed_eligible(item: dict) -> bool:
    """Only items whose question and reference mention no lexicon term can show bleed."""
    return not has_bleed_term(item["question"]) and not has_bleed_term(reference(item))


def has_bleed_v2(t: str) -> bool:
    return bool(BLEED_V2_RE.search(fold(t)))


def bleed_flags(rows: list[dict], items: dict[str, dict], flag=has_bleed_v2) -> dict[str, int]:
    """Per eligible item: 1 if the answer carries a bleed_v2 term (default) or another flag function."""
    return {r["id"]: int(flag(r["answer"])) for r in rows if r["id"] in items and bleed_eligible(items[r["id"]])}


def bleedcheck(base_rows: list[dict], ck_rows: list[dict], items: list[dict], bleed_ids: list[str],
               max_base_rate: float, n_boot: int, seed: int) -> dict:
    """Validity v2 (decision 2026-12-28T12:13:12Z), on stored E0 bench P1 answers: V1 base bleed_v2 rate <= max;
    V2 checkpoint-41 minus base bleed_v2, paired bootstrap CI lower > 0; V3 hits among the auditor's DOMAIN_BLEED ids,
    reported only."""
    idx = {i["id"]: i for i in items}
    b, c = bleed_flags(base_rows, idx), bleed_flags(ck_rows, idx)
    full_b = bleed_flags(base_rows, idx, has_bleed_term)
    full_c = bleed_flags(ck_rows, idx, has_bleed_term)
    base_rate = statistics.fmean(b.values()) if b else None
    v2 = paired(b, c, n_boot, seed)
    hits = [i for i in bleed_ids if c.get(i) == 1]
    ok1 = base_rate is not None and base_rate <= max_base_rate
    ok2 = bool(v2.get("n")) and v2["ci95"][0] > 0
    return {"eligibility_lexicon_sha": BLEED_LEXICON_SHA, "flag_lexicon_sha": BLEED_V2_SHA, "n_eligible": len(b),
            "V1_base_rate": None if base_rate is None else round(base_rate, 4), "V1_passed": ok1,
            "V2_ck41_minus_base": v2, "V2_passed": ok2,
            "V3_hits": hits, "V3_n_hits": len(hits), "V3_ids": bleed_ids,
            "V3_not_eligible": [i for i in bleed_ids if i not in c],
            "ck_rate": round(statistics.fmean(c.values()), 4) if c else None,
            "descriptive_full_lexicon_rate": {"base": round(statistics.fmean(full_b.values()), 4) if full_b else None,
                                              "checkpoint-41": round(statistics.fmean(full_c.values()), 4)
                                              if full_c else None},
            "passed": ok1 and ok2}


# ---------------------------------------------------------------- drift check and gate

def identity_rate(new_rows: list[dict], old_rows: list[dict]) -> dict:
    old = {r["id"]: r["answer"].strip() for r in old_rows}
    ids = [r["id"] for r in new_rows if r["id"] in old]
    same = sum(r["answer"].strip() == old[r["id"]] for r in new_rows if r["id"] in old)
    return {"n": len(ids), "identity": round(same / len(ids), 4) if ids else None}


def judge_map(rows: list[dict]) -> dict[str, float]:
    return {r["id"]: r["judge"]["correct"] / 2 for r in rows if r.get("judge")}


def paired(a: dict, b: dict, n_boot: int, seed: int) -> dict:
    """b minus a over shared ids."""
    ids = sorted(i for i in a if i in b)
    return boot([b[i] - a[i] for i in ids], n_boot, seed)


def gate(cfg: dict, ruler_ok: bool, q1: dict, q2a: dict, q2b: dict, q3: dict, bleed_valid: bool = True) -> dict:
    """Pre-registered E1 rules (decision 2026-12-28T10:11:27Z section V; Q3 gated only when bleed validity v2
    passed, decision 2026-12-28T12:13:12Z)."""
    g = cfg["gate"]
    lo = lambda d: d["ci95"][0] if d.get("n") else None
    hi = lambda d: d["ci95"][1] if d.get("n") else None
    res = {"Q1": lo(q1) is not None and lo(q1) > g["q1_min_lower"],
           "Q2a": lo(q2a) is not None and lo(q2a) > g["q2a_min_lower"],
           "Q2b": lo(q2b) is not None and lo(q2b) > g["q2b_min_lower"],
           "Q3": hi(q3) is not None and hi(q3) < g["q3_max_upper"]}
    gated = dict(res) if bleed_valid else {k: v for k, v in res.items() if k != "Q3"}
    if not ruler_ok:
        verdict = "no_decision"
    elif all(gated.values()):
        verdict = "replay_effective_0.30"
    elif not res["Q2a"]:
        verdict = "replay_not_mechanism_director_redecides"
    elif not res["Q1"]:
        verdict = "tradeoff_no_adoption_director_redecides"
    else:
        verdict = "partial_next_share_0.50"
    return {"checks": res, "q3_gated": bleed_valid, "ruler_valid": ruler_ok, "verdict": verdict}


def cmd_bleedcheck(a) -> int:
    cfg = load_cfg(a.cfg)
    splits = load_splits(cfg, a.data)
    e0 = Path(a.e0, "judged") if Path(a.e0, "judged").exists() else Path(a.e0, "answers")
    bc = cfg["bleed"]
    rep = bleedcheck(read_jsonl(e0 / "base__P1__bench.jsonl"), read_jsonl(e0 / "checkpoint-41__P1__bench.jsonl"),
                     splits["bench"], bc["validity_ids"], bc["validity_max_base_rate"], cfg["n_boot"], cfg["seed"])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, "bleed_validity.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"E1_BLEEDCHECK {json.dumps(rep)}", flush=True)
    return 0 if rep["passed"] else 2


def cmd_score(a) -> int:
    cfg = load_cfg(a.cfg)
    splits = load_splits(cfg, a.data)
    out = Path(a.out)
    jd = out / "judged"
    nb, seed, g = cfg["n_boot"], cfg["seed"], cfg["gate"]
    arm, ctl = cfg["arm_model"], cfg["control_model"]
    ref = cfg.get("reference_model", ctl)  # E1 amendment 14:32:08Z: ctl = ctrl-ep1 (same session), ref = checkpoint-41
    load = lambda m, c, s: read_jsonl(jd / f"{m}__{c}__{s}.jsonl")
    rep: dict = {"eligibility_lexicon_sha": BLEED_LEXICON_SHA, "flag_lexicon_sha": BLEED_V2_SHA, "cells": {},
                 "drift": {}}
    capped_bad = []
    for f in sorted(jd.glob("*.jsonl")):
        rows = read_jsonl(f)
        cap = sum(r["finish_reason"] == "length" for r in rows) / len(rows)
        js = [r["judge"] for r in rows if r.get("judge")]
        rep["cells"][f.stem] = {"n": len(rows), "capped_share": round(cap, 4),
                                "median_words": statistics.median(len(r["answer"].split()) for r in rows),
                                "judge": round(statistics.fmean(j["correct"] for j in js) / 2, 4) if js else None,
                                "halluc_rate": round(statistics.fmean(j["halluc"] for j in js), 4) if js else None}
        if cap > g["max_capped_share"]:
            capped_bad.append(f.stem)
    stored = Path(a.e0, "answers")
    for f in sorted(Path(out, "answers").glob(f"{ref}__*.jsonl")):
        if (stored / f.name).exists():
            rep["drift"][f.stem] = identity_rate(read_jsonl(f), read_jsonl(stored / f.name))
    rep["drift_ok"] = all((d["identity"] or 0) >= g["drift_min_identity"] for d in rep["drift"].values())
    cal_f = out / "judge_calibration.json"
    cal_ok = cal_f.exists() and json.loads(cal_f.read_text(encoding="utf-8"))["report"].get("passed", False)
    bench_idx = {i["id"]: i for i in splits["bench"]}
    q1 = paired(judge_map(load(ctl, "P1", "test")), judge_map(load(arm, "P1", "test")), nb, seed)
    q2a = paired(judge_map(load(ctl, "P1", "bench")), judge_map(load(arm, "P1", "bench")), nb, seed)
    q2b = paired(judge_map(load("base", "P1", "bench")), judge_map(load(arm, "P1", "bench")), nb, seed)
    shown = list(dict.fromkeys(("base", ref, ctl, arm)))
    bl = {m: bleed_flags(load(m, "P1", "bench"), bench_idx) for m in shown}
    q3 = paired(bl["base"], bl[arm], nb, seed)
    rep["bleed_rate"] = {m: round(statistics.fmean(v.values()), 4) if v else None for m, v in bl.items()}
    full = {m: bleed_flags(load(m, "P1", "bench"), bench_idx, has_bleed_term) for m in shown}
    rep["descriptive_full_lexicon_rate"] = {m: round(statistics.fmean(v.values()), 4) if v else None
                                            for m, v in full.items()}
    vf = out / "bleed_validity.json"
    bleed_valid = vf.exists() and json.loads(vf.read_text(encoding="utf-8")).get("passed", False)
    rep["Q"] = {"Q1_test_arm_minus_control": q1, "Q2a_bench_arm_minus_control": q2a,
                "Q2b_bench_arm_minus_base": q2b, "Q3_bleed_arm_minus_base": q3}
    if ref != ctl:  # reproducibility of round 10 (report only, no rule fires from it)
        rep["repro_control_minus_reference"] = {
            s_: paired(judge_map(load(ref, "P1", s_)), judge_map(load(ctl, "P1", s_)), nb, seed) for s_ in ("test", "bench")}
    rep["ruler"] = {"calibration_v2_passed": cal_ok, "capped_cells_over_limit": capped_bad,
                    "drift_ok": drift_note(rep["drift_ok"])}
    rep["gate"] = gate(cfg, cal_ok and not capped_bad, q1, q2a, q2b, q3, bleed_valid)
    (out / "e1_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"E1_GATE {json.dumps(rep['gate'])}", flush=True)
    return 0


def drift_note(ok: bool) -> str:
    # drift never blocks: comparisons always use same-session answers; low identity is reported (decision IV)
    return "identity >= threshold in every cell" if ok else "drift: identity below threshold, same-session answers used"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("bleedcheck", "score"):
        p = sub.add_parser(name)
        p.add_argument("--cfg", required=True)
        p.add_argument("--data", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--e0", required=True, help="stored E0 output folder (answers/, judged/)")
    a = ap.parse_args(argv)
    try:
        return {"bleedcheck": cmd_bleedcheck, "score": cmd_score}[a.cmd](a)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print(f"E1_STAGE_FAILED {a.cmd}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
