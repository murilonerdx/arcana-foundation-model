"""P0.3 paraphrase probe (decision 2026-12-28T18:11:18Z). Diagnostic, not a gate. No training.

Question: is the E1 probe gain knowledge or memorised wording? The teacher rewrites each probe-test question (same
asked fact, new wording and order, no answer in it); base and the E1 adapter answer the paraphrases on the E1 ruler
(standard system prompt, P1, greedy); the E0 judge scores them against the unchanged reference.

Pre-fixed reading (before any paraphrase score): transfer = (E1-base on paraphrases) / (E1-base on originals), both
paired over the same items. Report the paired CIs; transfer < 0.5 with the paraphrase CI lower bound <= 0 reads as
"gain mostly tied to wording".

    python -m arcana.paraprobe para  --cfg C --data D --out O          # GPU teacher
    python -m arcana.paraprobe gen   --cfg C --data D --adapter A --out O
    python -m arcana.paraprobe judge --cfg C --data D --out O
    python -m arcana.paraprobe stats --cfg C --data D --orig E1B/judged --out O
"""
from __future__ import annotations

import argparse
import json
import random
import re
import traceback
from pathlib import Path

from .e0 import (
    JUDGE_PROMPT,
    load_cfg,
    load_splits,
    parse_verdict,
    read_jsonl,
    reference,
    strip_think,
    write_jsonl,
)
from .e1 import fold, judge_map, paired
from .evaluate import SYSTEM

PARA_PROMPT = """Reescreva a pergunta abaixo em português do Brasil com outras palavras e outra ordem de frase.
Regras: pergunte exatamente o mesmo fato; não acrescente nem retire informação; não inclua a resposta; mantenha os
nomes próprios técnicos como estão. Responda só com a nova pergunta, numa linha.

PERGUNTA: {q}"""


def words(t: str) -> set[str]:
    return set(re.findall(r"\w+", fold(t)))


def valid_para(orig: str, para: str, ref: str) -> str:
    if not para or len(para.split()) < 4:
        return "empty"
    if fold(para).strip() == fold(orig).strip():
        return "identical"
    ow, pw = words(orig), words(para)
    if len(ow & pw) / max(len(ow | pw), 1) > 0.8:
        return "too_close"
    leak = [w for w in words(ref) - ow if len(w) > 4 and w in pw]
    if len(leak) >= 2:
        return "answer_leak"
    return "ok"


def cmd_para(a) -> int:
    from .sftgen import VLLMBackend

    cfg = load_cfg(a.cfg)
    items = load_splits(cfg, a.data)["test"]
    jc = cfg["judge"]
    be = VLLMBackend(jc["model"], max_model_len=jc["max_model_len"], quantization=jc.get("quantization"))
    outs = be.generate([PARA_PROMPT.format(q=i["question"]) for i in items], max_tokens=160, temperature=0.0)
    rows = []
    for i, t in zip(items, outs):
        p = (t or "").strip().splitlines()[0].strip().strip('"') if (t or "").strip() else ""
        rows.append({"id": i["id"], "question": i["question"], "para": p,
                     "check": valid_para(i["question"], p, reference(i))})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "paraphrases.jsonl", rows)
    from collections import Counter
    print("PARA_DONE " + json.dumps(dict(Counter(r["check"] for r in rows))), flush=True)
    return 0


def cmd_gen(a) -> int:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    cfg = load_cfg(a.cfg)
    rows = [r for r in read_jsonl(Path(a.out) / "paraphrases.jsonl") if r["check"] == "ok"]
    llm = LLM(model=cfg["base"], max_model_len=cfg["max_model_len"], enable_prefix_caching=True, enable_lora=True,
              max_lora_rank=cfg["max_lora_rank"], max_loras=1, gpu_memory_utilization=0.88)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": f"{r['para']}\n\n{cfg['p1_instruction']}"}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    for model in ("base", "e1-arm"):
        f = Path(a.out) / f"{model}__para.jsonl"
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
        write_jsonl(f, [{"id": r["id"], "model": model, "answer": strip_think(x.text), "finish_reason": x.finish_reason}
                        for r, x in zip(rows, res)])
        print(f"PARA_GEN {f.name} n={len(rows)} capped={sum(x.finish_reason == 'length' for x in res)}", flush=True)
    return 0


def cmd_judge(a) -> int:
    from .sftgen import VLLMBackend

    cfg = load_cfg(a.cfg)
    jc = cfg["judge"]
    idx = {i["id"]: i for i in load_splits(cfg, a.data)["test"]}
    para = {r["id"]: r["para"] for r in read_jsonl(Path(a.out) / "paraphrases.jsonl")}
    be = VLLMBackend(jc["model"], max_model_len=jc["max_model_len"], quantization=jc.get("quantization"))
    for model in ("base", "e1-arm"):
        f, g = Path(a.out) / f"{model}__para.jsonl", Path(a.out) / f"{model}__para.judged.jsonl"
        if g.exists():
            continue
        rows = read_jsonl(f)
        order = list(range(len(rows)))
        random.Random(cfg["seed"]).shuffle(order)
        ps = [JUDGE_PROMPT.format(q=para[rows[k]["id"]], ref=reference(idx[rows[k]["id"]]),
                                  ans=rows[k]["answer"][:jc["max_answer_chars"]]) for k in order]
        for k, t in zip(order, be.generate(ps, max_tokens=jc["max_tokens"], temperature=0.0)):
            rows[k]["judge"] = parse_verdict(t)
        write_jsonl(g, rows)
        print(f"PARA_JUDGED {g.name} parsed={sum(bool(r['judge']) for r in rows)}/{len(rows)}", flush=True)
    return 0


def cmd_stats(a) -> int:
    out = Path(a.out)
    pb, pa = (judge_map(read_jsonl(out / f"{m}__para.judged.jsonl")) for m in ("base", "e1-arm"))
    ob, oa = (judge_map(read_jsonl(Path(a.orig) / f"{m}__P1__test.jsonl")) for m in ("base", "e1-arm"))
    ids = sorted(set(pb) & set(pa) & set(ob) & set(oa))
    sub = lambda d: {i: d[i] for i in ids}
    rep = {"n_items": len(ids),
           "orig_arm_minus_base": paired(sub(ob), sub(oa), 10000, 42),
           "para_arm_minus_base": paired(sub(pb), sub(pa), 10000, 42),
           "arm_para_minus_orig": paired(sub(oa), sub(pa), 10000, 42),
           "base_para_minus_orig": paired(sub(ob), sub(pb), 10000, 42)}
    o, p = rep["orig_arm_minus_base"]["mean"], rep["para_arm_minus_base"]["mean"]
    rep["transfer"] = round(p / o, 3) if o else None
    rep["means"] = {k: round(sum(sub(d).values()) / len(ids), 4) for k, d in
                    (("base_orig", ob), ("arm_orig", oa), ("base_para", pb), ("arm_para", pa))}
    (out / "paraprobe_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("PARA_STATS " + json.dumps({k: rep[k] for k in ("n_items", "transfer", "means")}), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, extra in (("para", ()), ("gen", ("--adapter",)), ("judge", ()), ("stats", ("--orig",))):
        p = sub.add_parser(name)
        for k in ("--cfg", "--data", "--out", *extra):
            p.add_argument(k, required=True)
    a = ap.parse_args(argv)
    try:
        return {"para": cmd_para, "gen": cmd_gen, "judge": cmd_judge, "stats": cmd_stats}[a.cmd](a)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print(f"PARA_STAGE_FAILED {a.cmd}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
