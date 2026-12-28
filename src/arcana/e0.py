"""E0: eval-only re-measurement of round 10 (no training). Decision records 2026-12-28 in results/decisions.jsonl.

Three stages, each resumable from files already written (a stage skips any output file that exists):

    python -m arcana.e0 gen   --cfg configs/runs/E0.json --data DIR --ckpt-dir DIR --out DIR   # GPU, Qwen3-8B + LoRAs
    python -m arcana.e0 judge --cfg configs/runs/E0.json --data DIR --out DIR                  # GPU, Mistral judge
    python -m arcana.e0 score --cfg configs/runs/E0.json --data DIR --out DIR                  # CPU, decision rules

`DIR` for --data holds probe_dev.jsonl, probe_test.jsonl, contaminated_ids.json and the bench file named in the cfg.
Generations are greedy (temperature 0, thinking off), max_tokens from the cfg; any answer that stops on length is
regenerated with the larger cap (same greedy prefix), and finish_reason + token counts are kept per item.
Prompt conditions: P0 = round-10 prompt unchanged; P1 = P0 + one fixed instruction asking for a detailed answer.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
import traceback
from pathlib import Path

from .benchv3 import score_v3
from .evaluate import SYSTEM, _global_forbidden, score_item


def read_jsonl(p) -> list[dict]:
    return [json.loads(ln) for ln in Path(p).open(encoding="utf-8") if ln.strip()]


def write_jsonl(p: Path, rows: list[dict]) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(p)

HF_ARTIFACTS = "arcana-foundation/arcana-eval-artifacts"


def hf_prefix(cfg: dict) -> str:
    """Where a run's outputs go in the artifacts dataset. Runs other than E0 must name their own folder, so they
    can never overwrite the stored E0 answers (same file names: base__P1__bench.jsonl, ...)."""
    if cfg.get("hf_prefix"):
        p = cfg["hf_prefix"].strip("/")
        if p == "11_EVALUATION/E0" and "-e0-" not in cfg["run"]:
            raise SystemExit(f"HF_PREFIX_REFUSED {cfg['run']} may not write to 11_EVALUATION/E0")
        return p
    if "-e0-" in cfg["run"]:
        return "11_EVALUATION/E0"
    raise SystemExit(f"HF_PREFIX_MISSING {cfg['run']}: set hf_prefix in the eval config")


def push_file(local: Path, out_root: Path, prefix: str = "11_EVALUATION/E0") -> None:
    """Upload one finished output file to the private HF dataset at once (never keep finished work only on the VM).
    No-op without HF_TOKEN (CI/local)."""
    import os

    if not os.environ.get("HF_TOKEN"):
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        assert api.repo_info(HF_ARTIFACTS, repo_type="dataset").private, "artifacts repo must be private"
        rel = local.relative_to(out_root).as_posix()
        api.upload_file(path_or_fileobj=str(local), path_in_repo=f"{prefix}/{rel}", repo_id=HF_ARTIFACTS,
                        repo_type="dataset", commit_message=f"{prefix} {rel}")
        print(f"E0_PUSHED {rel}", flush=True)
    except Exception:  # noqa: BLE001 - a failed upload must not kill the run; the stage-end push retries
        traceback.print_exc()
        print(f"E0_PUSH_FAILED {local.name}", flush=True)


def load_cfg(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_splits(cfg: dict, data: str) -> dict[str, list[dict]]:
    """Clean dev/test probe items and bench v2; asserts the clean counts fixed in the decision record."""
    d = Path(data)
    contam = json.loads((d / "contaminated_ids.json").read_text(encoding="utf-8"))
    out = {}
    for split, fname in (("dev", "probe_dev.jsonl"), ("test", "probe_test.jsonl"), ("bench", cfg["bench_file"])):
        items = read_jsonl(d / Path(fname).name if split == "bench" else d / fname)
        bad = set(contam.get(Path(fname).name, {}).get("ids", []))
        items = [i for i in items if i["id"] not in bad]
        want = cfg["expected_counts"][split]
        if len(items) != want:
            raise SystemExit(f"E0_COUNT_MISMATCH {split}: {len(items)} != {want}")
        out[split] = items
    return out


def user_text(question: str, cond: str, cfg: dict) -> str:
    return question if cond == "P0" else f"{question}\n\n{cfg['p1_instruction']}"


def strip_think(t: str) -> str:
    return re.sub(r"<think>.*?</think>|^.*?</think>", "", t, flags=re.DOTALL).strip()


# ---------------------------------------------------------------- stage 0: pre-registration (CPU, before any E0 data)

def content_lost_ids(base_rows: list[dict], best_rows: list[dict], items: list[dict], gf: list) -> list[str]:
    """Round-10 bench items in the phase-2 grid cell length_explains=False|content_lost=True (same logic as
    audit.kcut_audit): regression > 0.05, base cut to the trained length still beats it, and a keyword group the cut
    base had is missing from the trained answer."""
    from .audit import groups_hit

    it = {i["id"]: i for i in items}
    b = {r["id"]: r["answer"] for r in best_rows}
    out = []
    for r in base_rows:
        q = r["id"]
        if q not in b or q not in it:
            continue
        sa, sb = score_item(it[q], r["answer"], gf)["score"], score_item(it[q], b[q], gf)["score"]
        if sb >= sa - 0.05:
            continue
        cut = " ".join(words(r["answer"])[:len(words(b[q]))])
        length = score_item(it[q], cut, gf)["score"] <= sb + 0.05
        lost = len(set(groups_hit(it[q], cut)) - set(groups_hit(it[q], b[q]))) > 0
        if not length and lost:
            out.append(q)
    return sorted(out)


def precision_attribution(log_dir: str) -> dict:
    """Which run logs print Unsloth's int8 base marker. Round 10 = probe/round10 logs; round 12 = round12 logs."""
    pat = re.compile(r"int8 LoRA base|frozen 16-bit base runs in int8", re.IGNORECASE)
    per = {}
    for f in sorted(Path(log_dir).glob("*.log")):
        per[f.name] = sum(bool(pat.search(ln)) for ln in f.open(encoding="utf-8", errors="replace"))
    r10 = sum(v for k, v in per.items() if "round12" not in k and ("round10" in k or "probe" in k or "train" in k))
    r12 = sum(v for k, v in per.items() if "round12" in k)
    verdict = "int8" if r10 else "undetermined"  # absence of the line is not proof of bf16: the original log was lost
    return {"int8_marker_lines_per_log": per, "round10_lines": r10, "round12_lines": r12, "round10_precision": verdict,
            "note": "the original round-10 training log was lost on 2026-12-28 (round10_eno.log was rebuilt by "
                    "probe_only_v10.sh without training lines), so zero round-10 lines means undetermined, not bf16"}


def cmd_prep(a) -> int:
    cfg = load_cfg(a.cfg)
    d = Path(a.data)
    bench = read_jsonl(d / Path(cfg["bench_file"]).name)
    gf = _global_forbidden(str(d / Path(cfg["bench_file"]).name))
    ev = Path(a.v10)
    load = lambda n: json.loads((ev / f"{n}.json").read_text(encoding="utf-8"))["rows"]
    ids = content_lost_ids(load("bench_v2_base"), load("bench_v2_best"), bench, gf)
    (d / "bench_content_lost_ids.json").write_text(json.dumps({"ids": ids, "n": len(ids)}, indent=1), encoding="utf-8")
    pa = precision_attribution(a.logs)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "precision_attribution.json").write_text(json.dumps(pa, indent=1), encoding="utf-8")
    load_splits(cfg, a.data)  # asserts the clean counts
    print(f"E0_PREP bench_content_lost={len(ids)} precision={pa['round10_precision']} "
          f"r10_lines={pa['round10_lines']} r12_lines={pa['round12_lines']}", flush=True)
    return 0


# ---------------------------------------------------------------- stage 1: generation (GPU)

def plan_jobs(cfg: dict, models: list[str]) -> list[tuple[str, str, str]]:
    """Ordered (model, cond, split) jobs: the protected set first, so a budget stop drops only the optional tail."""
    protected = set(cfg["protected_models"])
    first, tail = [], []
    for m in models:
        for cond in cfg["conditions"]:
            for split in cfg["splits"]:
                (first if (m in protected or cond == "P0") else tail).append((m, cond, split))
    return first + tail


def cmd_gen(a) -> int:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    cfg = load_cfg(a.cfg)
    hf_prefix(cfg)  # refuse before loading any model
    splits = load_splits(cfg, a.data)
    out = Path(a.out, "answers")
    out.mkdir(parents=True, exist_ok=True)
    # any adapter folder (E0: checkpoint-*; E1 adds its arm folder next to checkpoint-41)
    ck = {Path(p).name: str(p) for p in sorted(Path(a.ckpt_dir).iterdir()) if (p / "adapter_config.json").exists()}
    missing = [m for m in cfg["models"] if m != "base" and m not in ck]
    if missing:
        raise SystemExit(f"E0_MISSING_CHECKPOINTS {missing}")
    llm = LLM(model=cfg["base"], max_model_len=cfg["max_model_len"], enable_prefix_caching=True, enable_lora=True,
              max_lora_rank=cfg["max_lora_rank"], max_loras=1, gpu_memory_utilization=0.88)
    tok = llm.get_tokenizer()
    lora_ids = {m: i + 1 for i, m in enumerate(sorted(ck))}
    deadline = time.time() + a.budget_seconds
    for model, cond, split in plan_jobs(cfg, cfg["models"]):
        f = out / f"{model}__{cond}__{split}.jsonl"
        if f.exists():
            print(f"E0_SKIP {f.name}", flush=True)
            continue
        if time.time() > deadline:
            print(f"E0_BUDGET_STOP before {f.name}", flush=True)
            break
        items = splits[split]
        prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                            {"role": "user", "content": user_text(i["question"], cond, cfg)}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for i in items]
        req = None if model == "base" else LoRARequest(model, lora_ids[model], ck[model])
        t0 = time.time()
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=cfg["max_tokens"]), lora_request=req)
        res = [o.outputs[0] for o in outs]
        redo = [k for k, r in enumerate(res) if r.finish_reason == "length"]
        if redo:
            sp2 = SamplingParams(temperature=0.0, max_tokens=cfg["max_tokens_retry"])
            for k, o in zip(redo, llm.generate([prompts[k] for k in redo], sp2, lora_request=req)):
                res[k] = o.outputs[0]
        rows = [{"id": i["id"], "model": model, "cond": cond, "split": split, "answer": strip_think(r.text),
                 "finish_reason": r.finish_reason, "n_tokens": len(r.token_ids), "retried": k in redo}
                for k, (i, r) in enumerate(zip(items, res))]
        write_jsonl(f, rows)
        push_file(f, Path(a.out), hf_prefix(cfg))
        capped = sum(r["finish_reason"] == "length" for r in rows) / len(rows)
        print(f"E0_GEN {f.name} n={len(rows)} retried={len(redo)} capped={capped:.3f} "
              f"median_tokens={statistics.median(r['n_tokens'] for r in rows)} s={time.time() - t0:.0f}", flush=True)
    return 0


# ---------------------------------------------------------------- stage 2: judge (GPU)

JUDGE_PROMPT = """Você é um avaliador rigoroso de respostas sobre esoterismo ocidental.
Compare a RESPOSTA com a REFERÊNCIA, que é considerada correta. Julgue apenas fatos (nomes, números, relações,
atribuições); ignore estilo, tamanho, introduções e formatação.

PERGUNTA: {q}
REFERÊNCIA: {ref}
RESPOSTA: {ans}

Responda só com um JSON numa linha: {{"correct": C, "halluc": H}}
C = 2 se a resposta contém os fatos centrais da referência sem contradizê-los; 1 se contém parte deles sem
contradição; 0 se não os contém ou os contradiz. H = 1 se a resposta afirma algum fato que contradiz a referência ou
é claramente falso; senão 0."""


def reference(item: dict) -> str:
    if item.get("gold"):
        return item["gold"]
    return "; ".join(item.get("reference_points") or [])


def parse_verdict(t: str) -> dict | None:
    m = re.search(r"\{[^{}]*\}", t or "")
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        c, h = int(d["correct"]), int(d["halluc"])
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None
    return {"correct": c, "halluc": h} if c in (0, 1, 2) and h in (0, 1) else None


NUM_RE = re.compile(r"\b(\d+)\b")
CAP_RE = re.compile(r"\b([A-ZÁÉÍÓÚÂÊÔÃÕÇ][A-ZÁÉÍÓÚÂÊÔÃÕÇa-záéíóúâêôãõç]{2,})\b")


def swap_fact(ref: str, pool: list[str], rnd: random.Random) -> str | None:
    """Corrupt one fact of a reference: change a number, else replace one capitalised name with one from the pool."""
    m = NUM_RE.search(ref)
    if m:
        n = int(m.group(1))
        return ref[:m.start()] + str(n + rnd.choice([1, 2, 3, 7])) + ref[m.end():]
    names = [x for x in CAP_RE.findall(ref)]
    alts = [p for p in pool if p not in names]
    if not names or not alts:
        return None
    target = names[-1]  # the last name is usually the answer entity; the first is often a generic noun
    return ref.replace(target, rnd.choice(alts), 1)


PREAMBLE = ("Ótima pergunta! Este é um tema fascinante da tradição esotérica ocidental, com raízes em diversas "
            "correntes históricas. Vamos explorar o assunto com cuidado e contexto. ")


def calibration_set(items: list[dict], n: int, seed: int) -> list[dict]:
    rnd = random.Random(seed)
    pool = sorted({x for i in items for x in CAP_RE.findall(reference(i))})
    rows = []
    for it in rnd.sample(items, min(n, len(items))):
        ref = reference(it)
        bad = swap_fact(ref, pool, rnd)
        if not ref or not bad or bad == ref:
            continue
        rows += [{"id": it["id"], "kind": "gold", "q": it["question"], "ref": ref, "ans": ref},
                 {"id": it["id"], "kind": "swapped", "q": it["question"], "ref": ref, "ans": bad},
                 {"id": it["id"], "kind": "preamble", "q": it["question"], "ref": ref, "ans": PREAMBLE + ref}]
    return rows


def calibration_report(rows: list[dict]) -> dict:
    by = {}
    for r in rows:
        by.setdefault(r["id"], {})[r["kind"]] = r.get("verdict")
    pairs = [v for v in by.values() if all(v.get(k) for k in ("gold", "swapped", "preamble"))]
    sep = sum(v["gold"]["correct"] > v["swapped"]["correct"] for v in pairs) / max(len(pairs), 1)
    flip = sum(v["gold"]["correct"] != v["preamble"]["correct"] for v in pairs) / max(len(pairs), 1)
    unparsed = sum(r.get("verdict") is None for r in rows) / max(len(rows), 1)
    return {"n_items": len(pairs), "gold_vs_swapped_accuracy": round(sep, 4), "preamble_flip_rate": round(flip, 4),
            "unparsed_rate": round(unparsed, 4)}


def cmd_judge(a) -> int:
    from .sftgen import VLLMBackend

    cfg = load_cfg(a.cfg)
    hf_prefix(cfg)  # refuse before loading any model
    splits = load_splits(cfg, a.data)
    out = Path(a.out)
    jdir = out / "judged"
    jdir.mkdir(parents=True, exist_ok=True)
    jc = cfg["judge"]
    be = VLLMBackend(jc["model"], max_model_len=jc["max_model_len"], quantization=jc.get("quantization"))

    def run(batch: list[dict]) -> None:
        prompts = [JUDGE_PROMPT.format(q=r["q"], ref=r["ref"], ans=r["ans"][:jc["max_answer_chars"]]) for r in batch]
        for r, t in zip(batch, be.generate(prompts, max_tokens=jc["max_tokens"], temperature=0.0)):
            r["verdict"] = parse_verdict(t)
            r["raw"] = t[:200]

    cal_f = out / "judge_calibration.json"
    if not cal_f.exists():
        if jc.get("calibration_version", 1) == 2:  # E1: valid corruptions only (decision 2026-12-28T10:11:27Z)
            from .e1 import calibration_set_v2
            cal = calibration_set_v2(splits["dev"], jc["calibration_items"], cfg["seed"])
        else:
            cal = calibration_set(splits["dev"], jc["calibration_items"], cfg["seed"])
        run(cal)
        rep = calibration_report(cal)
        rep["passed"] = (rep["gold_vs_swapped_accuracy"] >= jc["calibration_min_accuracy"]
                         and rep["preamble_flip_rate"] <= jc["calibration_max_flip"])
        cal_f.write_text(json.dumps({"report": rep, "rows": cal}, ensure_ascii=False, indent=1), encoding="utf-8")
        push_file(cal_f, out, hf_prefix(cfg))
        print(f"E0_JUDGE_CALIBRATION {json.dumps(rep)}", flush=True)
    for f in sorted(Path(out, "answers").glob("*.jsonl")):
        g = jdir / f.name
        if g.exists():
            continue
        rows = read_jsonl(f)
        idx = {i["id"]: i for i in splits[rows[0]["split"]]}
        rnd = random.Random(cfg["seed"])
        order = list(range(len(rows)))
        rnd.shuffle(order)  # judge sees items in random order and never sees the model id
        batch = [{"q": idx[rows[k]["id"]]["question"], "ref": reference(idx[rows[k]["id"]]), "ans": rows[k]["answer"],
                  "k": k} for k in order]
        run(batch)
        for b in batch:
            rows[b["k"]]["judge"] = b["verdict"]
        write_jsonl(g, rows)
        push_file(g, out, hf_prefix(cfg))
        ok = [r["judge"] for r in rows if r["judge"]]
        print(f"E0_JUDGED {f.name} parsed={len(ok)}/{len(rows)} "
              f"mean_correct={statistics.fmean(v['correct'] for v in ok) / 2 if ok else float('nan'):.3f}", flush=True)
    return 0


# ---------------------------------------------------------------- stage 3: scoring + decision rules (CPU)

def words(t: str) -> list[str]:
    return (t or "").split()


def coverage(item: dict, answer: str, split: str, gf: list) -> float:
    """Keyword coverage without any length factor (v2 rubric): the length-controlled measure fixed in the record."""
    if split == "bench":
        return score_item(item, answer, gf)["score"]
    s = score_v3(item, answer)
    return s["coverage"] if s.get("violation") is False else 0.0


def boot(diffs: list[float], n_boot: int, seed: int) -> dict:
    if not diffs:
        return {"n": 0}
    rnd = random.Random(seed)
    n = len(diffs)
    ms = sorted(statistics.fmean(rnd.choices(diffs, k=n)) for _ in range(n_boot))
    return {"n": n, "mean": round(statistics.fmean(diffs), 4),
            "ci95": [round(ms[int(0.025 * n_boot)], 4), round(ms[int(0.975 * n_boot) - 1], 4)]}


def item_scores(rows: list[dict], items: dict, split: str, gf: list, ks: list[int]) -> dict[str, dict]:
    res = {}
    for r in rows:
        it = items[r["id"]]
        d = {"cov_full": coverage(it, r["answer"], split, gf), "words": len(words(r["answer"])),
             "capped": r["finish_reason"] == "length"}
        for k in ks:
            d[f"cov_k{k}"] = coverage(it, " ".join(words(r["answer"])[:k]), split, gf)
        j = r.get("judge")
        d["judge"] = None if j is None else j["correct"] / 2
        d["halluc"] = None if j is None else j["halluc"]
        res[r["id"]] = d
    return res


def compare(a: dict, b: dict, key: str, n_boot: int, seed: int) -> dict:
    ids = [i for i in a if i in b and a[i][key] is not None and b[i][key] is not None]
    return boot([b[i][key] - a[i][key] for i in ids], n_boot, seed)


def load_scored(out: Path, cfg: dict, splits: dict, gf: list) -> dict:
    src = out / "judged" if (out / "judged").exists() else out / "answers"
    sc = {}
    for f in sorted(src.glob("*.jsonl")):
        model, cond, split = f.stem.split("__")
        items = {i["id"]: i for i in splits[split]}
        sc[(model, cond, split)] = item_scores(read_jsonl(f), items, split, gf, cfg["k_words"])
    return sc


def lc_valid(a: dict, b: dict, k: int, min_share: float) -> bool:
    """LC counts only if both models give >= k words on >= min_share of the items (decision amendment)."""
    ids = [i for i in a if i in b]
    ok = sum(a[i]["words"] >= k and b[i]["words"] >= k for i in ids)
    return bool(ids) and ok / len(ids) >= min_share


def cell_usable(d: dict, max_capped: float) -> bool:
    return sum(x["capped"] for x in d.values()) / max(len(d), 1) <= max_capped


def decide(cfg: dict, judge_ok: bool, r1: dict | None, r2_judge: dict | None, r2_lc: dict | None,
           lc_ok: bool) -> dict:
    """Rules fixed in the decision records (2026-12-28T03:31Z + amendment) before any E0 data existed."""
    t = cfg["rules"]
    if not judge_ok:
        return {"R1": "no_decision", "R2": "no_decision", "why": "judge calibration failed or missing"}
    out = {}
    if r1 and r1.get("n"):
        lo, hi = r1["ci95"]
        out["R1"] = "style" if lo > t["r1_margin"] else "real_forgetting" if hi < t["r1_margin"] else "inconclusive"
    else:
        out["R1"] = "no_decision"
    if not (r2_judge and r2_judge.get("n")):
        out["R2"] = "no_decision"
    elif not (lc_ok and r2_lc and r2_lc.get("n")):
        out["R2"] = "mixed"
        out["why_R2"] = "LC invalid"
    else:
        pair = (r2_judge, r2_lc)
        if all(x["ci95"][0] > 0 for x in pair):
            out["R2"] = "knowledge_gain"
        elif all(x["ci95"][0] <= 0 <= x["ci95"][1] for x in pair):
            out["R2"] = "no_gain_stop_recipe"
        else:
            out["R2"] = "mixed"
    out["E1_allowed"] = out["R1"] != "real_forgetting" and out["R2"] != "no_gain_stop_recipe"
    return out


def cmd_score(a) -> int:
    cfg = load_cfg(a.cfg)
    splits = load_splits(cfg, a.data)
    out = Path(a.out)
    gf = _global_forbidden(str(Path(a.data, Path(cfg["bench_file"]).name)))
    sc = load_scored(out, cfg, splits, gf)
    nb, seed, t = cfg["n_boot"], cfg["seed"], cfg["rules"]
    k = t["lc_k"]
    rep = {"models": {}, "comparisons": {}, "unusable_cells": []}
    for (model, cond, split), d in sc.items():
        v = list(d.values())
        js = [x["judge"] for x in v if x["judge"] is not None]
        hs = [x["halluc"] for x in v if x["halluc"] is not None]
        name = f"{model}__{cond}__{split}"
        if not cell_usable(d, t["max_capped_share"]):
            rep["unusable_cells"].append(name)
        rep["models"][name] = {
            "n": len(v), "capped_share": round(sum(x["capped"] for x in v) / len(v), 4),
            "median_words": statistics.median(x["words"] for x in v),
            "cov_full": round(statistics.fmean(x["cov_full"] for x in v), 4),
            **{f"cov_k{kk}": round(statistics.fmean(x[f"cov_k{kk}"] for x in v), 4) for kk in cfg["k_words"]},
            "judge": round(statistics.fmean(js), 4) if js else None,
            "unsupported_claims": sum(hs) if hs else None,
            "halluc_rate": round(statistics.fmean(hs), 4) if hs else None}
    cal = out / "judge_calibration.json"
    judge_ok = cal.exists() and json.loads(cal.read_text(encoding="utf-8"))["report"].get("passed", False)
    # checkpoint selection: clean dev, judge, P0; ties -> earlier epoch; test used once
    cands = [m for m in cfg["models"] if m != "base" and (m, "P0", "dev") in sc]
    key = "judge" if judge_ok else "cov_full"
    chosen = None
    if cands:
        best = max(rep["models"][f"{m}__P0__dev"][key] or -1 for m in cands)
        chosen = next(m for m in cands if (rep["models"][f"{m}__P0__dev"][key] or -1) == best)
    rep["selection"] = {"on": f"dev/P0/{key}", "chosen": chosen, "judge_calibrated": judge_ok}
    for cond in cfg["conditions"]:
        for split in cfg["splits"]:
            base = sc.get(("base", cond, split))
            for m in cfg["models"]:
                if m == "base" or base is None or (m, cond, split) not in sc:
                    continue
                c = {kk: compare(base, sc[(m, cond, split)], kk, nb, seed) for kk in ["cov_full", f"cov_k{k}", "judge"]}
                c["lc_valid"] = lc_valid(base, sc[(m, cond, split)], k, t["lc_min_share"])
                rep["comparisons"][f"{m}_minus_base__{cond}__{split}"] = c
    subset = Path(a.data, "bench_content_lost_ids.json")
    if subset.exists():
        ids = set(json.loads(subset.read_text(encoding="utf-8"))["ids"])
        rep["preregistered_bench_subset"] = {
            name: round(statistics.fmean(x["judge"] for i, x in sc[key3].items() if i in ids and x["judge"] is not None), 4)
            if any(i in ids and x["judge"] is not None for i, x in sc[key3].items()) else None
            for key3 in sc if key3[2] == "bench" for name in ["__".join(key3)]}
    if chosen:
        g = rep["comparisons"]
        bench = g.get(f"{chosen}_minus_base__P1__bench", {})
        test = g.get(f"{chosen}_minus_base__P1__test", {})
        usable = not any(c in rep["unusable_cells"] for c in ("base__P1__bench", f"{chosen}__P1__bench",
                                                              "base__P1__test", f"{chosen}__P1__test"))
        rep["decision"] = decide(cfg, judge_ok and usable, bench.get("judge"), test.get("judge"),
                                 test.get(f"cov_k{k}"), test.get("lc_valid", False))
        if not usable:
            rep["decision"]["why"] = "a decision cell has > max_capped_share answers still capped at the retry cap"
    (out / "e0_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"E0_SELECTED {rep['selection']}", flush=True)
    print(f"E0_DECISION {json.dumps(rep.get('decision'))}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prep")
    pp.add_argument("--cfg", required=True)
    pp.add_argument("--data", required=True)
    pp.add_argument("--v10", required=True)
    pp.add_argument("--logs", required=True)
    pp.add_argument("--out", required=True)
    for name in ("gen", "judge", "score"):
        p = sub.add_parser(name)
        p.add_argument("--cfg", required=True)
        p.add_argument("--data", required=True)
        p.add_argument("--out", required=True)
        if name == "gen":
            p.add_argument("--ckpt-dir", required=True)
            p.add_argument("--budget-seconds", type=int, default=4200)
    a = ap.parse_args(argv)
    try:
        return {"prep": cmd_prep, "gen": cmd_gen, "judge": cmd_judge, "score": cmd_score}[a.cmd](a)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print(f"E0_STAGE_FAILED {a.cmd}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
