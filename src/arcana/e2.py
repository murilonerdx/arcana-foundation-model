"""E2 SOURCE branch (decision records 2026-12-28T17:16:27Z and 17:36:00Z in results/decisions.jsonl).

Single variable vs the E1 arm (probe_eno_rp30): the SOURCE of the replay. Share fixed at 0.30 and 556,965 replay
tokens; up to half of them become base self-answers to non-Enochian ESOTERIC prompts from the same oasst2 pool; the
rest are the E1 general replay records in their original order. Everything else identical to E1.

    python -m arcana.e2 domain --evals B D T --general rp30/train.jsonl --copy-sources v1/train.jsonl \
        --base unsloth/Qwen3-8B --base-revision SHA --out DIR          # GPU: generate + filter + decontam
    python -m arcana.e2 mix --src probe_eno_v1 --general rp30/train.jsonl --domain DIR/domain.jsonl \
        --out probe_eno_rp30src [--hub-repo arcana-foundation/probe_eno_rp30src]      # CPU
    python -m arcana.e2 score --cfg E2.json --data D --out O                           # CPU, gate G1-G4

domain pool: oasst2 first-turn prompts (pt-BR, en; 8-400 words; not code-only) not already used as E1 general
replay. Kept iff (TERMS matches the prompt or the answer) AND neither prompt nor answer carries an Enochian
eligibility term (arcana.e1.BLEED_TERMS) AND the answer is not capped/empty AND passes the copy check (<=12-word run
vs the round-10 data) AND prompt+answer pass 8-gram + LCS + embedding decontamination against bench v2 and probe
dev/test (all flags removed). If fewer than 100k domain tokens survive: stop (director re-decides).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import traceback
from pathlib import Path

from .e0 import load_cfg, load_splits, read_jsonl
from .e1 import bleed_flags, has_bleed_term, judge_map, paired
from .replay import TERMS
from .selfreplay import (
    assert_oasst_licence,
    build_mix,
    copy_ok,
    first_turn_prompts,
    is_code_only,
    make_record,
    ngram_hashes,
    order_prompts,
    write_jsonl,
)

TARGET_TOKENS = 556965
DOMAIN_MAX_SHARE = 0.5
DOMAIN_MIN_TOKENS = 100_000
TOL = 0.02


def domain_prompt_ok(text: str) -> bool:
    n = len(text.split())
    return 8 <= n <= 400 and not is_code_only(text)


def domain_keep(prompt: str, answer: str, capped: bool, src_grams: set[int]) -> str:
    if capped:
        return "capped"
    if not answer:
        return "empty"
    if not (TERMS.search(prompt) or TERMS.search(answer)):
        return "not_domain"
    if has_bleed_term(prompt) or has_bleed_term(answer):
        return "enochian"
    if not copy_ok(answer, src_grams):
        return "copy"
    return "kept"


def take_until(records: list[dict], target: int) -> tuple[list[dict], int]:
    out, total = [], 0
    for r in records:
        if total >= target:
            break
        out.append(r)
        total += r["n_tokens"]
    return out, total


def cmd_domain(a) -> int:
    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    from . import decontam

    rev = assert_oasst_licence()
    rows = []
    for split in ("train", "validation"):
        rows += list(load_dataset("OpenAssistant/oasst2", split=split, revision=rev))
    used = {r.get("oasst_id") for r in read_jsonl(a.general) if r.get("kind") == "replay_selfchat"}
    cand = [p for p in first_turn_prompts(rows) if p["id"] not in used and domain_prompt_ok(p["prompt"])]
    prompts = order_prompts(cand, a.seed)
    print(f"E2_DOMAIN_PROMPTS oasst2={rev} candidates={len(prompts)} excluded_general={len(used)}", flush=True)
    src_grams = ngram_hashes(r.get("text", "") for f in a.copy_sources for r in read_jsonl(f))
    llm = LLM(model=a.base, revision=a.base_revision, max_model_len=4096, enable_prefix_caching=True,
              gpu_memory_utilization=0.90, max_num_seqs=256)
    tok = llm.get_tokenizer()
    rendered = [tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) for p in prompts]
    outs = llm.generate(rendered, SamplingParams(temperature=0.0, max_tokens=a.max_tokens))
    stats: dict[str, int] = {}
    kept = []
    for p, o in zip(prompts, outs):
        r = o.outputs[0]
        ans = re.sub(r"<think>.*?</think>", "", r.text, flags=re.DOTALL).strip()
        why = domain_keep(p["prompt"], ans, r.finish_reason == "length", src_grams)
        stats[why] = stats.get(why, 0) + 1
        if why != "kept":
            continue
        msgs = [{"role": "user", "content": p["prompt"]}, {"role": "assistant", "content": ans}]
        n = len(tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False,
                                            enable_thinking=False))["input_ids"])
        kept.append(make_record(p, ans, n) | {"kind": "replay_selfchat_domain"})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "domain_candidates_text.jsonl"
    write_jsonl(tmp, [{"id": r["oasst_id"], "text": r["messages"][0]["content"] + "\n" + r["messages"][1]["content"]}
                      for r in kept])
    report, removed = decontam.run([str(tmp)], a.evals, embed=True, embed_remove=True)
    bad = {int(k.rsplit(":", 1)[1]) for k in removed}
    clean = [r for i, r in enumerate(kept, start=1) if i not in bad]
    write_jsonl(out / "domain.jsonl", clean)
    meta = {"oasst2_revision": rev, "base": a.base, "base_revision": a.base_revision, "temperature": 0.0,
            "max_tokens": a.max_tokens, "candidates": len(prompts), "filter": stats,
            "decontam_totals": report["totals"], "decontam_removed": len(bad), "records": len(clean),
            "tokens": sum(r["n_tokens"] for r in clean),
            "by_lang": {lg: sum(r["lang"] == lg for r in clean) for lg in ("pt-BR", "en")}}
    (out / "domain_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"E2_DOMAIN_DONE {json.dumps(meta)}", flush=True)
    return 0


def cmd_mix(a) -> int:
    domain = read_jsonl(a.domain)
    general = [r for r in read_jsonl(a.general) if r.get("kind") == "replay_selfchat"]
    if not all("n_tokens" in r for r in general):
        raise SystemExit("E2_GENERAL_NO_TOKENS: general records need n_tokens (use the E1 replay.jsonl)")
    dsel, dtok = take_until(domain, int(TARGET_TOKENS * DOMAIN_MAX_SHARE))
    if dtok < DOMAIN_MIN_TOKENS:
        print(f"E2_DOMAIN_SHORT tokens={dtok} < {DOMAIN_MIN_TOKENS} (director re-decides)", flush=True)
        return 6
    gsel, gtok = take_until(general, TARGET_TOKENS - dtok)
    total = dtok + gtok
    if not (1 - TOL) * TARGET_TOKENS <= total <= (1 + TOL) * TARGET_TOKENS:
        raise SystemExit(f"E2_BUDGET_MISS tokens={total} target={TARGET_TOKENS}")
    man = build_mix(Path(a.src), dsel + gsel, Path(a.out))
    man |= {"e2_decision": "2026-12-28T17:36:00Z", "domain_records": len(dsel), "domain_tokens": dtok,
            "general_records": len(gsel), "general_tokens": gtok, "domain_token_share_of_replay": round(dtok / total, 4)}
    meta = Path(a.domain).with_name("domain_meta.json")
    if meta.exists():
        man["domain_meta"] = json.loads(meta.read_text(encoding="utf-8"))
    Path(a.out, "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"E2_MIX {json.dumps({k: v for k, v in man.items() if k != 'domain_meta'})}", flush=True)
    if a.hub_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        if api.repo_exists(a.hub_repo, repo_type="dataset"):
            raise SystemExit(f"E2_REPO_EXISTS {a.hub_repo} (new versions get new names)")
        api.create_repo(a.hub_repo, repo_type="dataset", private=True)
        if not api.repo_info(a.hub_repo, repo_type="dataset").private:
            raise SystemExit(f"E2_NOT_PRIVATE {a.hub_repo}: refusing to upload")
        info = api.upload_folder(repo_id=a.hub_repo, repo_type="dataset", folder_path=a.out,
                                 commit_message="E2 SOURCE: probe_eno_v1 + 0.30 replay (domain + general self-answers)")
        print(f"E2_PUSHED {a.hub_repo} {info.oid}", flush=True)
    return 0


def e2_gate(g: dict, ruler_ok: bool, g1: dict, g2: dict, g3: dict, g4: dict) -> dict:
    ok = {"G1": g1.get("ci95", [-9, -9])[0] > g["g1_min_lower"], "G2": g2.get("ci95", [-9, -9])[0] > g["g2_min_lower"],
          "G3": g3.get("ci95", [9, 9])[1] < g["g3_max_upper"], "G4": g4.get("ci95", [-9, -9])[0] > g["g4_min_lower"]}
    if not ruler_ok:
        verdict = "no_decision"
    elif not ok["G1"]:
        verdict = "trade_off_do_not_adopt"
    elif not (ok["G2"] and ok["G3"]):
        verdict = "do_not_adopt_director_re_decides"
    elif not ok["G4"]:
        verdict = "adopt_as_harmless_director_re_decides"
    else:
        verdict = "adopt_then_long_renderings"
    return {"checks": ok, "ruler_valid": ruler_ok, "verdict": verdict}


def cmd_score(a) -> int:
    cfg = load_cfg(a.cfg)
    splits = load_splits(cfg, a.data)
    out = Path(a.out)
    jd = out / "judged"
    nb, seed, g = cfg["n_boot"], cfg["seed"], cfg["gate"]
    arm, ctl = cfg["arm_model"], cfg["control_model"]
    load = lambda m, s: read_jsonl(jd / f"{m}__P1__{s}.jsonl")
    rep: dict = {"cells": {}}
    capped_bad = []
    for f in sorted(jd.glob("*.jsonl")):
        rows = read_jsonl(f)
        cap = sum(r["finish_reason"] == "length" for r in rows) / len(rows)
        js = [r["judge"] for r in rows if r.get("judge")]
        rep["cells"][f.stem] = {"n": len(rows), "capped_share": round(cap, 4),
                                "median_words": statistics.median(len(r["answer"].split()) for r in rows),
                                "judge": round(statistics.fmean(j["correct"] for j in js) / 2, 4) if js else None,
                                "halluc_rate": round(statistics.fmean(j["halluc"] for j in js), 4) if js else None}
        # decision 17:16:27Z section 5: from E2 on, the cap rule applies to the cells that enter a gate (P1)
        if "__P1__" in f.stem and f.stem.split("__")[0] in (arm, ctl, "base") and cap > g["max_capped_share"]:
            capped_bad.append(f.stem)
    cal_f = out / "judge_calibration.json"
    cal = json.loads(cal_f.read_text(encoding="utf-8"))["report"] if cal_f.exists() else {}
    cal_ok = (cal.get("gold_vs_swapped_accuracy", 0) >= g["calib_min_accuracy"]
              and cal.get("preamble_flip_rate", 1) <= g["calib_max_flip"])
    bench_idx = {i["id"]: i for i in splits["bench"]}
    g1 = paired(judge_map(load(ctl, "test")), judge_map(load(arm, "test")), nb, seed)
    g2 = paired(judge_map(load("base", "bench")), judge_map(load(arm, "bench")), nb, seed)
    bl = {m: bleed_flags(load(m, "bench"), bench_idx) for m in ("base", ctl, arm)}
    g3 = paired(bl["base"], bl[arm], nb, seed)
    g4 = paired(judge_map(load(ctl, "bench")), judge_map(load(arm, "bench")), nb, seed)
    rep["bleed_rate"] = {m: round(statistics.fmean(v.values()), 4) if v else None for m, v in bl.items()}
    rep["G"] = {"G1_probe_test_arm_minus_rp30": g1, "G2_bench_arm_minus_base": g2,
                "G3_bleed_arm_minus_base": g3, "G4_bench_arm_minus_rp30": g4}
    rep["descriptive"] = {"probe_test_arm_minus_base": paired(judge_map(load("base", "test")),
                                                              judge_map(load(arm, "test")), nb, seed)}
    rep["ruler"] = {"calibration": cal, "calibration_ok": cal_ok, "gate_cells_capped_over_limit": capped_bad}
    rep["gate"] = e2_gate(g, cal_ok and not capped_bad, g1, g2, g3, g4)
    (out / "e2_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"E2_GATE {json.dumps(rep['gate'])}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("domain")
    p.add_argument("--evals", nargs="+", required=True)
    p.add_argument("--general", required=True, help="E1 replay.jsonl (general records used, excluded here)")
    p.add_argument("--copy-sources", nargs="+", required=True)
    p.add_argument("--base", default="unsloth/Qwen3-8B")
    p.add_argument("--base-revision", required=True)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    p = sub.add_parser("mix")
    for k in ("--src", "--general", "--domain", "--out"):
        p.add_argument(k, required=True)
    p.add_argument("--hub-repo")
    p = sub.add_parser("score")
    for k in ("--cfg", "--data", "--out"):
        p.add_argument(k, required=True)
    a = ap.parse_args(argv)
    try:
        return {"domain": cmd_domain, "mix": cmd_mix, "score": cmd_score}[a.cmd](a)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print(f"E2_STAGE_FAILED {a.cmd}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
