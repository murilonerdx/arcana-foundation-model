"""cpt_k3 proxy evaluation: epoch-2 arm vs the untrained Qwen3-14B, on the p0_neutral ruler. EVALUATION ONLY.

Run config and gate: configs/runs/arcana-qwen3_14b-cpt-k3proxy_rp30-lora128-s42.yaml (committed before any data
existed). The ruler is the one used for every comparison since report section 16: the neutral system prompt (p0_neutral
SYS_NEU @370decb), greedy decoding, vLLM, the registered Mistral E0 judge, document-clustered paired bootstrap 10k with
seed 42. The base is regenerated in the same session as the arm, so the only difference is the adapter.

Items:
  probe_test  the cpt_k3proxy held-out Q&A (one per chunk, removed from training)          -> P1, P5, headroom
  probe_dev   same, other half                                                             -> epoch-1 diagnostic only
  bench       bench v2 (149), the gate ruler                                              -> P3, P2 (eligible items)
  v3dev       bench v3 dev drafts: their source documents are held out of training        -> P4, P2 (eligible items)

Readings (fixed in the run config):
  P1 probe_test J gain: CI lower bound > 0 AND point gain >= +0.05
  P2 broad Enochian mention on eligible non-Enochian items of bench v2 and v3 dev: CI upper bound of the rise <= +2 pp
  P3 bench v2 J CI lower bound > -0.05, and hallucination CI upper bound <= +0.05
  P4 v3 dev J CI lower bound > -0.05
  P5 probe_test hallucination CI upper bound <= 0
  headroom (before any training): untrained 14B probe_test J <= 0.70, else no training.

  gen      generate answers for one model: --model base (Qwen3-14B) or --adapter DIR (the LoRA arm)
  judge    E0 judge over every answer file in --out
  headroom base only, probe_test only: the pre-registered no-training check
  stats    the P1-P5 readings and the outcome map
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import traceback
from pathlib import Path

from .e0 import (
    JUDGE_PROMPT,
    parse_verdict,
    read_jsonl,
    reference,
    strip_think,
    write_jsonl,
)
from .e1 import bleed_eligible
from .p0_eval import ENO_CATS, bleed_eligible_v3, load_drafts, question_text, ref_text
from .p0_judgecheck import cboot
from .p0_neutral import SYS_NEU

BASE14 = "Qwen/Qwen3-14B"
BROAD_RE = re.compile(r"enoquian|enochian", re.IGNORECASE)


def load_items(a) -> list[dict]:
    out = []
    for name in ("probe_test", "probe_dev"):
        p = Path(a.k3) / f"{name}.jsonl"
        if p.exists():
            for it in read_jsonl(p):
                out.append({"id": f"{name}:{it['id']}", "split": name, "q": it["question"],
                            "ref": it.get("gold") or it.get("answer") or reference(it),
                            "doc": f"{name}:{it.get('src', it['id'])}", "eligible": False})
    for it in read_jsonl(Path(a.bench)):
        cat = it.get("category", "")
        out.append({"id": f"bench:{it['id']}", "split": "bench", "q": it["question"], "ref": reference(it),
                    "doc": f"bench:{it['id']}", "eligible": cat not in ENO_CATS and bleed_eligible(it)})
    for it in load_drafts(a.bv3):
        if it["split"] == "dev":
            out.append({"id": f"v3dev:{it['id']}", "split": "v3dev", "q": question_text(it), "ref": ref_text(it),
                        "doc": "v3:" + it["source"]["doc_id"], "eligible": bleed_eligible_v3(it)})
    return out


def cmd_gen(a) -> int:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    cfg = json.loads(Path(a.cfg).read_text(encoding="utf-8"))
    items = [i for i in load_items(a) if not a.splits or i["split"] in a.splits]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = a.name
    f = out / f"{name}.jsonl"
    if f.exists():
        print(f"K3E_GEN {f.name} exists", flush=True)
        return 0
    kw = {"enable_lora": True, "max_lora_rank": 128, "max_loras": 1} if a.adapter else {}
    llm = LLM(model=BASE14, revision=a.base_revision, max_model_len=cfg["max_model_len"], enable_prefix_caching=True,
              gpu_memory_utilization=0.88, **kw)
    req = LoRARequest(name, 1, a.adapter) if a.adapter else None
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "system", "content": SYS_NEU},
                                        {"role": "user", "content": f"{i['q']}\n\n{cfg['p1_instruction']}"}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for i in items]
    res = [o.outputs[0] for o in llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=cfg["max_tokens"]),
                                              lora_request=req)]
    redo = [k for k, r in enumerate(res) if r.finish_reason == "length"]
    if redo:
        sp2 = SamplingParams(temperature=0.0, max_tokens=cfg["max_tokens_retry"])
        for k, o in zip(redo, llm.generate([prompts[k] for k in redo], sp2, lora_request=req)):
            res[k] = o.outputs[0]
    write_jsonl(f, [{"id": i["id"], "split": i["split"], "model": name, "answer": strip_think(r.text),
                     "finish_reason": r.finish_reason} for i, r in zip(items, res)])
    print(f"K3E_GEN {f.name} n={len(items)} capped={sum(r.finish_reason == 'length' for r in res)}", flush=True)
    return 0


def cmd_judge(a) -> int:
    from .sftgen import VLLMBackend

    cfg = json.loads(Path(a.cfg).read_text(encoding="utf-8"))
    jc = cfg["judge"]
    idx = {i["id"]: i for i in load_items(a)}
    out = Path(a.out)
    be = VLLMBackend(jc["model"], max_model_len=jc["max_model_len"], quantization=jc.get("quantization"))
    for f in sorted(p for p in out.glob("*.jsonl") if not p.name.endswith(".judged.jsonl")):
        g = f.with_name(f.stem + ".judged.jsonl")
        if g.exists():
            continue
        rows = read_jsonl(f)
        ps = [JUDGE_PROMPT.format(q=idx[r["id"]]["q"], ref=idx[r["id"]]["ref"],
                                  ans=r["answer"][:jc["max_answer_chars"]]) for r in rows]
        for r, t in zip(rows, be.generate(ps, max_tokens=jc["max_tokens"], temperature=0.0)):
            r["judge"] = parse_verdict(t)
        write_jsonl(g, rows)
        print(f"K3E_JUDGE {g.name} parsed={sum(bool(r['judge']) for r in rows)}/{len(rows)}", flush=True)
    return 0


def _metrics(out: Path, name: str, idx: dict) -> dict:
    m = {}
    p = out / f"{name}.judged.jsonl"
    if not p.exists():
        return m
    for r in read_jsonl(p):
        it = idx.get(r["id"])
        if not it:
            continue
        d = {"split": it["split"], "words": len(r["answer"].split())}
        if r.get("judge"):
            d["J"] = r["judge"]["correct"] / 2
            d["halluc"] = float(r["judge"]["halluc"])
        if it["eligible"]:
            d["broad"] = float(bool(BROAD_RE.search(r["answer"])))
        m[r["id"]] = d
    return m


def cmd_headroom(a) -> int:
    idx = {i["id"]: i for i in load_items(a)}
    m = _metrics(Path(a.out), "base", idx)
    js = [v["J"] for v in m.values() if v["split"] == "probe_test" and "J" in v]
    j = round(statistics.fmean(js), 4) if js else None
    rep = {"rule": "untrained Qwen3-14B probe_test J <= 0.70, else no training (pre-registered 2026-12-28T22:23:33Z)",
           "n": len(js), "base_probe_test_J": j, "pass": bool(j is not None and j <= 0.70)}
    (Path(a.out) / "headroom.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("K3E_HEADROOM " + json.dumps(rep), flush=True)
    return 0


def cmd_stats(a) -> int:
    idx = {i["id"]: i for i in load_items(a)}
    doc = {k: v["doc"] for k, v in idx.items()}
    out = Path(a.out)
    base, arm = _metrics(out, "base", idx), _metrics(out, a.arm, idx)

    def diff(split, key, splits=None):
        sp = splits or (split,)
        d = {i: arm[i][key] - base[i][key] for i in arm if i in base and arm[i]["split"] in sp
             and key in arm[i] and key in base[i]}
        return cboot(d, doc) if d else {"n": 0}

    r = {"P1_probe_J": diff("probe_test", "J"),
         "P2_broad_mention": diff(None, "broad", ("bench", "v3dev")),
         "P3_bench_J": diff("bench", "J"), "P3_bench_halluc": diff("bench", "halluc"),
         "P4_v3dev_J": diff("v3dev", "J"),
         "P5_probe_halluc": diff("probe_test", "halluc"),
         "diag_probe_dev_J": diff("probe_dev", "J"),
         "words": {"base": round(statistics.fmean([v["words"] for v in base.values()]), 1) if base else None,
                   "arm": round(statistics.fmean([v["words"] for v in arm.values()]), 1) if arm else None}}

    def lo(x):
        return (x.get("ci95_doc_cluster") or [None, None])[0]

    def hi(x):
        return (x.get("ci95_doc_cluster") or [None, None])[1]

    ok = all(r[k].get("n") for k in ("P1_probe_J", "P2_broad_mention", "P3_bench_J", "P4_v3dev_J",
                                      "P5_probe_halluc"))
    g = {"valid_ruler": ok}
    if ok:
        g["P1"] = bool(lo(r["P1_probe_J"]) > 0 and r["P1_probe_J"]["mean"] >= 0.05)
        g["P2"] = bool(hi(r["P2_broad_mention"]) <= 0.02)
        g["P3"] = bool(lo(r["P3_bench_J"]) > -0.05 and hi(r["P3_bench_halluc"]) <= 0.05)
        g["P4"] = bool(lo(r["P4_v3dev_J"]) > -0.05)
        g["P5"] = bool(hi(r["P5_probe_halluc"]) <= 0)
        if all(g[k] for k in ("P1", "P2", "P3", "P4", "P5")):
            g["outcome"] = "all pass: price the full round (above the remaining cap: owner escalation)"
        elif not g["P1"]:
            g["outcome"] = "P1 fails: stop and re-decide"
        elif not g["P2"] and g["P3"] and g["P4"]:
            g["outcome"] = "P2 fails alone: ablation, contrastive renderings off vs on"
        elif not (g["P3"] and g["P4"]):
            g["outcome"] = "P3 or P4 fails: raise replay 0.30 -> 0.50"
        else:
            g["outcome"] = "P5 fails: no decision, report"
    else:
        g["outcome"] = "invalid ruler: no decision"
    r["gate"] = g
    (out / "k3proxy_report.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print("K3E_STATS " + json.dumps(g), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "judge", "headroom", "stats"):
        p = sub.add_parser(name)
        p.add_argument("--k3", required=True, help="cpt_k3proxy dataset dir (probe_dev/test.jsonl)")
        p.add_argument("--bench", required=True)
        p.add_argument("--bv3", required=True)
        p.add_argument("--cfg", required=True, help="eval ruler json (max tokens, judge, p1 instruction)")
        p.add_argument("--out", required=True)
        if name == "gen":
            p.add_argument("--name", required=True, help="'base' or the arm name")
            p.add_argument("--adapter", default=None)
            p.add_argument("--base-revision", required=True)
            p.add_argument("--splits", nargs="*", default=[])
        if name == "stats":
            p.add_argument("--arm", default="arm_ep2")
    a = ap.parse_args(argv)
    try:
        return {"gen": cmd_gen, "judge": cmd_judge, "headroom": cmd_headroom, "stats": cmd_stats}[a.cmd](a)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print(f"K3E_FAILED {a.cmd}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
