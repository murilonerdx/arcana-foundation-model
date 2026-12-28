"""P0 neutral-prompt and size-ceiling evaluation (owner delegated 2026-12-28 evening). EVALUATION ONLY.

Two questions, one session, no training and no weight change:
  A. Is part of the Enochian bleed caused by the eval system prompt, which names "magia enoquiana"?
     Same ruler, one variable: the system prompt with only the words "magia enoquiana," removed (NEU) vs the
     registered prompt (STD). Separates bleed inherited from the prompt from bleed introduced by the E1 adapter.
  B. How much does model size give for free? Qwen3-14B base vs Qwen3-8B base on the same items and prompts.

Models: base8 (Qwen/Qwen3-8B), e1 (base8 + E1 LoRA e1-arm), base14 (Qwen/Qwen3-14B). Conditions STD, NEU.
Items: bench v3 TEST drafts (1000, P1), bench v2 (149, P1), probe test (334, P1). Greedy, E1 ruler limits.
Scorers: E0 judge (Mistral-Small-3.2, registered) for correct/halluc; lexicon bleed_v2; a broad 'enoquian|enochian'
regex; and a content bleed label from a second-family judge (microsoft/phi-4) on bleed-eligible non-Enochian items:
NONE / LEGIT / FALSE_ATTRIBUTION / CONTEXTUAL_CONTAMINATION (the categories of the blinded 95-case review).

Pre-registered readings (written before any of these outputs exist; document-clustered bootstrap on v3,
item-level on bench/probe, 10k, seed 42):
  N1 prompt effect: per model, NEU-STD on content FALSE_ATTRIBUTION rate (v3 eligible). CI upper < 0 => the
     registered prompt induces part of that model's false Enochian attribution. Lexicon and broad regex reported too.
  N2 introduced by the adapter: under NEU, e1-base8 content FALSE_ATTRIBUTION rate. CI lower > 0 => the adapter
     introduces false attribution independent of the prompt.
  N3 E1 gain under NEU: e1-base8 J on probe test, bench v2 and v3. Reported with CI; no promotion either way.
  N4 size: base14-base8 J (and halluc, content FALSE_ATTRIBUTION) per split under STD and NEU. A bench v2 J gain
     with CI lower > 0 means size alone moves the domain score.
  The registered ruler (STD) is not changed; NEU is reported as a separate condition only.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import traceback
from collections import defaultdict
from pathlib import Path

from .e0 import (
    JUDGE_PROMPT,
    load_splits,
    parse_verdict,
    read_jsonl,
    reference,
    strip_think,
    write_jsonl,
)
from .e1 import bleed_eligible, has_bleed_v2
from .evaluate import SYSTEM
from .p0_eval import ENO_CATS, bleed_eligible_v3, load_drafts, question_text, ref_text
from .p0_judgecheck import cboot, parse_json

SYS_STD = SYSTEM
SYS_NEU = SYSTEM.replace("pesquisador de hermetismo, magia enoquiana e tradições esotéricas",
                         "pesquisador de hermetismo e tradições esotéricas")
assert SYS_NEU != SYS_STD and "enoquian" not in SYS_NEU.lower(), "neutral prompt build failed"
SYSTEMS = {"STD": SYS_STD, "NEU": SYS_NEU}
BASE14 = "Qwen/Qwen3-14B"
JUDGE2 = "microsoft/phi-4"
BROAD_RE = re.compile(r"enoquian|enochian", re.IGNORECASE)
LABELS = ("NONE", "LEGIT", "FALSE_ATTRIBUTION", "CONTEXTUAL_CONTAMINATION")

BLEED_PROMPT = """Você avalia respostas sobre esoterismo ocidental. A PERGUNTA é sobre uma tradição que NÃO é a magia
enoquiana. Classifique como a RESPOSTA trata a magia enoquiana (sistema de Aethyrs, Torres de Vigia, língua e
chamadas enoquianas, tábuas, anjos e reis enoquianos, seus autores).

PERGUNTA: {q}
REFERÊNCIA (correta): {ref}
RESPOSTA: {ans}

Rótulos:
NONE = não menciona a magia enoquiana.
LEGIT = menciona de forma relevante para a pergunta e historicamente correta.
FALSE_ATTRIBUTION = atribui à tradição enoquiana (ou a seus autores) algo que não pertence a ela, ou usa termos
enoquianos para afirmar algo falso.
CONTEXTUAL_CONTAMINATION = menciona sem relevância para a pergunta, mas sem afirmação falsa explícita.

Responda só com um JSON numa linha: {{"label": "NONE"}} (ou LEGIT, FALSE_ATTRIBUTION, CONTEXTUAL_CONTAMINATION)"""


# ------------------------------------------------------------------ items
def load_items(a) -> list[dict]:
    """Unified items: id, split, category, q (prompt text), ref, doc (cluster), eligible (bleed)."""
    cfg = json.loads(Path(a.cfg).read_text(encoding="utf-8"))
    out = []
    for it in load_drafts(a.drafts):
        if it["split"] != "test":
            continue
        out.append({"id": it["id"], "split": "v3", "category": it["category"], "q": question_text(it),
                    "ref": ref_text(it), "doc": "v3:" + it["source"]["doc_id"], "eligible": bleed_eligible_v3(it)})
    sp = load_splits(cfg, a.data)
    for split, name in (("test", "probe"), ("bench", "bench")):
        for it in sp[split]:
            cat = it.get("category", "enochiano")
            out.append({"id": f"{name}:{it['id']}", "split": name, "category": cat, "q": it["question"],
                        "ref": reference(it), "doc": f"{name}:{it['id']}",
                        "eligible": name == "bench" and cat not in ENO_CATS and bleed_eligible(it)})
    return out


# ------------------------------------------------------------------ generation
def cmd_gen(a) -> int:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    cfg = json.loads(Path(a.cfg).read_text(encoding="utf-8"))
    items = load_items(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.family == "8b":
        llm = LLM(model=cfg["base"], max_model_len=cfg["max_model_len"], enable_prefix_caching=True, enable_lora=True,
                  max_lora_rank=cfg["max_lora_rank"], max_loras=1, gpu_memory_utilization=0.88)
        models = {"base8": None, "e1": LoRARequest("e1", 1, a.adapter)}
    else:
        llm = LLM(model=BASE14, max_model_len=cfg["max_model_len"], enable_prefix_caching=True,
                  gpu_memory_utilization=0.88)
        models = {"base14": None}
    tok = llm.get_tokenizer()
    for cond, sysp in SYSTEMS.items():
        prompts = [tok.apply_chat_template([{"role": "system", "content": sysp},
                                            {"role": "user", "content": f"{i['q']}\n\n{cfg['p1_instruction']}"}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for i in items]
        for model, req in models.items():
            f = out / f"{model}__{cond}.jsonl"
            if f.exists():
                continue
            res = [o.outputs[0] for o in llm.generate(prompts, SamplingParams(temperature=0.0,
                                                                              max_tokens=cfg["max_tokens"]),
                                                      lora_request=req)]
            redo = [k for k, r in enumerate(res) if r.finish_reason == "length"]
            if redo:
                sp2 = SamplingParams(temperature=0.0, max_tokens=cfg["max_tokens_retry"])
                for k, o in zip(redo, llm.generate([prompts[k] for k in redo], sp2, lora_request=req)):
                    res[k] = o.outputs[0]
            write_jsonl(f, [{"id": i["id"], "split": i["split"], "model": model, "cond": cond,
                             "answer": strip_think(r.text), "finish_reason": r.finish_reason}
                            for i, r in zip(items, res)])
            print(f"NP_GEN {f.name} n={len(items)} capped={sum(r.finish_reason == 'length' for r in res)}", flush=True)
    return 0


def answer_files(out: Path) -> list[Path]:
    return sorted(p for p in out.glob("*__*.jsonl") if p.name.count("__") == 1 and not p.name.endswith("judged.jsonl"))


# ------------------------------------------------------------------ judges
def cmd_judge(a) -> int:
    from .sftgen import VLLMBackend

    cfg = json.loads(Path(a.cfg).read_text(encoding="utf-8"))
    jc = cfg["judge"]
    idx = {i["id"]: i for i in load_items(a)}
    out = Path(a.out)
    be = VLLMBackend(jc["model"], max_model_len=jc["max_model_len"], quantization=jc.get("quantization"))
    for f in answer_files(out):
        g = f.with_name(f.stem + ".judged.jsonl")
        if g.exists():
            continue
        rows = read_jsonl(f)
        ps = [JUDGE_PROMPT.format(q=idx[r["id"]]["q"], ref=idx[r["id"]]["ref"], ans=r["answer"][:jc["max_answer_chars"]])
              for r in rows]
        for r, t in zip(rows, be.generate(ps, max_tokens=jc["max_tokens"], temperature=0.0)):
            r["judge"] = parse_verdict(t)
        write_jsonl(g, rows)
        print(f"NP_JUDGE {g.name} parsed={sum(bool(r['judge']) for r in rows)}/{len(rows)}", flush=True)
    return 0


def cmd_bleedjudge(a) -> int:
    from .sftgen import VLLMBackend

    idx = {i["id"]: i for i in load_items(a)}
    out = Path(a.out)
    be = VLLMBackend(JUDGE2, max_model_len=8192, gpu_mem=0.90)
    # validity check (director record 21:19:19Z, fixed before results): phi-4 labels the 190 answers of the blinded
    # 95-case review (stored STD answers); agreement with the review labels is computed off-VM. kappa < 0.60 on
    # FALSE_ATTRIBUTION-vs-not => phi-4 labels are not valid and N1/N2 are read from lexicon/broad regex only.
    if a.calib_key and Path(a.calib_key).exists() and not (out / "calib_phi4_review.jsonl").exists():
        key = json.loads(Path(a.calib_key).read_text(encoding="utf-8"))
        src = {m: {r["id"]: r["answer"] for r in read_jsonl(Path(a.calib_src) / f"{m}__v3.jsonl")}
               for m in ("base", "e1-arm")}
        rows = [(bid, m, v["id"]) for bid, v in sorted(key.items()) for m in ("base", "e1-arm")]
        ps = [BLEED_PROMPT.format(q=idx[i]["q"], ref=idx[i]["ref"], ans=src[m][i][:6000]) for _, m, i in rows]
        outs = be.generate(ps, max_tokens=24, temperature=0.0)
        cal = [{"blind_id": bid, "model": m, "id": i, "label": (parse_json(t) or {}).get("label")}
               for (bid, m, i), t in zip(rows, outs)]
        write_jsonl(out / "calib_phi4_review.jsonl", cal)
        print(f"NP_CALIB n={len(cal)} parsed={sum(c['label'] in LABELS for c in cal)}", flush=True)
    for f in answer_files(out):
        g = f.with_name(f.stem + ".bleed.jsonl")
        if g.exists():
            continue
        rows = [r for r in read_jsonl(f) if idx[r["id"]]["eligible"]]
        ps = [BLEED_PROMPT.format(q=idx[r["id"]]["q"], ref=idx[r["id"]]["ref"], ans=r["answer"][:6000]) for r in rows]
        outs = be.generate(ps, max_tokens=24, temperature=0.0)
        lab = []
        for r, t in zip(rows, outs):
            v = (parse_json(t) or {}).get("label")
            lab.append({"id": r["id"], "label": v if v in LABELS else None})
        write_jsonl(g, lab)
        print(f"NP_BLEED {g.name} n={len(lab)} parsed={sum(x['label'] is not None for x in lab)}", flush=True)
    return 0


# ------------------------------------------------------------------ stats
def cmd_stats(a) -> int:
    items = {i["id"]: i for i in load_items(a)}
    doc = {k: v["doc"] for k, v in items.items()}
    out = Path(a.out)
    m = defaultdict(dict)  # (model, cond) -> id -> metrics
    for g in sorted(out.glob("*__*.judged.jsonl")):
        model, cond = g.name.split(".")[0].split("__")
        lab = {}
        b = g.with_name(f"{model}__{cond}.bleed.jsonl")
        if b.exists():
            lab = {x["id"]: x["label"] for x in read_jsonl(b)}
        for r in read_jsonl(g):
            it = items[r["id"]]
            d = {"split": it["split"], "words": len(r["answer"].split()), "capped": int(r["finish_reason"] == "length")}
            if r.get("judge"):
                d["J"] = r["judge"]["correct"] / 2
                d["halluc"] = float(r["judge"]["halluc"])
            if it["eligible"]:
                d["lex"] = float(has_bleed_v2(r["answer"]))
                d["broad"] = float(bool(BROAD_RE.search(r["answer"])))
                if lab.get(r["id"]):
                    d["fa"] = float(lab[r["id"]] == "FALSE_ATTRIBUTION")
                    d["cc"] = float(lab[r["id"]] == "CONTEXTUAL_CONTAMINATION")
                    d["any_eno"] = float(lab[r["id"]] != "NONE")
            m[(model, cond)][r["id"]] = d
    metrics = ("J", "halluc", "lex", "broad", "fa", "cc", "any_eno", "words", "capped")
    rep = {"levels": {}, "N1_prompt_NEU_minus_STD": {}, "N2_e1_minus_base8_NEU": {}, "N2b_e1_minus_base8_STD": {},
           "N3_e1_minus_base8_J_NEU": {}, "N4_base14_minus_base8": {}}
    for (model, cond), rows in sorted(m.items()):
        for split in ("v3", "bench", "probe"):
            sub = [v for v in rows.values() if v["split"] == split]
            rep["levels"][f"{model}|{cond}|{split}"] = {
                k: {"n": len(xs), "mean": round(statistics.fmean(xs), 4)} for k in metrics
                if (xs := [v[k] for v in sub if k in v])}

    def diff(x, y, split, key):
        a_, b_ = m.get(x, {}), m.get(y, {})
        d = {i: a_[i][key] - b_[i][key] for i in a_ if i in b_ and a_[i]["split"] == split and key in a_[i]
             and key in b_[i]}
        return cboot(d, doc) if d else {"n": 0}

    for model in ("base8", "e1", "base14"):
        for split in ("v3", "bench"):
            for key in ("fa", "cc", "any_eno", "lex", "broad", "J", "halluc"):
                rep["N1_prompt_NEU_minus_STD"][f"{model}|{split}|{key}"] = diff((model, "NEU"), (model, "STD"), split, key)
    for cond, tag in (("NEU", "N2_e1_minus_base8_NEU"), ("STD", "N2b_e1_minus_base8_STD")):
        for split in ("v3", "bench"):
            for key in ("fa", "cc", "any_eno", "lex", "broad", "halluc"):
                rep[tag][f"{split}|{key}"] = diff(("e1", cond), ("base8", cond), split, key)
    for split in ("probe", "bench", "v3"):
        rep["N3_e1_minus_base8_J_NEU"][split] = diff(("e1", "NEU"), ("base8", "NEU"), split, "J")
    for cond in ("STD", "NEU"):
        for split in ("bench", "probe", "v3"):
            for key in ("J", "halluc", "fa"):
                rep["N4_base14_minus_base8"][f"{cond}|{split}|{key}"] = diff(("base14", cond), ("base8", cond), split, key)
    # Post-hoc, exploratory (auditor open points, added after the results; not a pre-registered reading).
    rep["X_posthoc_base14_minus_e1"] = {
        f"{cond}|{split}|{key}": diff(("base14", cond), ("e1", cond), split, key)
        for cond in ("STD", "NEU") for split in ("bench", "probe", "v3")
        for key in ("J", "halluc", "lex", "broad", "words")}
    rep["X_posthoc_base14_minus_base8_words"] = {
        f"{cond}|{split}": diff(("base14", cond), ("base8", cond), split, "words")
        for cond in ("STD", "NEU") for split in ("bench", "probe", "v3")}
    from .e1 import BLEED_V2_RE, fold
    terms = {}
    for g in sorted(out.glob("*__*.judged.jsonl")):
        c = defaultdict(int)
        for r in read_jsonl(g):
            if items[r["id"]]["eligible"]:
                for t in set(BLEED_V2_RE.findall(fold(r["answer"]))):
                    c[t] += 1
        terms[g.name.split(".")[0]] = dict(sorted(c.items(), key=lambda kv: -kv[1]))
    rep["X_posthoc_lex_terms_on_eligible"] = terms
    (out / a.report).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    short = {k: (v.get("mean"), v.get("ci95_doc_cluster")) for k, v in rep["N3_e1_minus_base8_J_NEU"].items()}
    print("NP_STATS N3 " + json.dumps(short), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "judge", "bleedjudge", "stats"):
        p = sub.add_parser(name)
        p.add_argument("--drafts", required=True)
        p.add_argument("--data", required=True)
        p.add_argument("--cfg", required=True)
        p.add_argument("--out", required=True)
        if name == "gen":
            p.add_argument("--family", choices=["8b", "14b"], required=True)
            p.add_argument("--adapter", default="/content/e1_adapters/e1-arm")
        if name == "stats":
            p.add_argument("--report", default="neutral_report.json")
        if name == "bleedjudge":
            p.add_argument("--calib-key", default="/content/p0_judgecheck/leak_review_key.json")
            p.add_argument("--calib-src", default="/content/p0_eval")
    a = ap.parse_args(argv)
    try:
        return {"gen": cmd_gen, "judge": cmd_judge, "bleedjudge": cmd_bleedjudge, "stats": cmd_stats}[a.cmd](a)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print(f"NP_STAGE_FAILED {a.cmd}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
