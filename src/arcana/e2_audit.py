"""E2 data audit + E1 failure analysis (owner directive E2+, 2026-12-28). No training. Read-only on all artifacts.

    python -m arcana.e2_audit data  --mix MIX/train.jsonl --meta DOM/domain_meta.json --r10 V1/train.jsonl \
        --bench B --out O                                  # CPU: lengths, duplicates, templates, domains, lexicon
    python -m arcana.e2_audit e1    --judged E1B/judged --bench B --out O     # CPU: E1 per-category J / halluc / bleed
    python -m arcana.e2_audit gen   --cfg C --data D --adapter A --out O     # GPU: activation test (2x2 system prompt)
    python -m arcana.e2_audit judge --cfg C --data D --mix MIX/train.jsonl --out O   # GPU: E0 judge + fact audit
    python -m arcana.e2_audit stats --cfg C --data D --out O                 # CPU: activation-test statistics

Activation test (hypothesis: E1 bleed/regression is partly activated by the eval system prompt, which says
"magia enoquiana"): base and E1 arm answer the bleed-eligible bench items under the standard eval system prompt and
under a neutral one that drops only that phrase. Diagnostic only; it is not a gate and changes no ruler.
Fact audit: the judge model (not ground truth) labels every E2 domain record for domain, difficulty, factual errors,
hallucination and genericness. These answers are base self-answers: no book grounding exists for them.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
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
from .e1 import bleed_eligible, fold, has_bleed_term, has_bleed_v2, judge_map, paired
from .evaluate import SYSTEM

NEUTRAL_SYSTEM = SYSTEM.replace("hermetismo, magia enoquiana e tradições esotéricas", "tradições esotéricas")
assert NEUTRAL_SYSTEM != SYSTEM and "enoquian" not in NEUTRAL_SYSTEM

DOMAINS = {  # multi-label prompt+answer taxonomy, folded text; order = priority for the primary label
    "tarot_divination": r"\btaro\w*|\btarot\w*|divina\w*|i ching|runes?|runas?|oracul\w*|horoscop\w*",
    "astrology": r"astrolog\w*|zodia\w*|signo|natal chart|mapa astral|planet\w* hour",
    "alchemy": r"alquim\w*|alchem\w*|philosopher'?s stone|pedra filosofal",
    "kabbalah": r"kabbal\w*|cabal\w*|qabal\w*|sephir\w*|sefir\w*|tree of life|arvore da vida",
    "hermeticism": r"hermet\w*|trismegist\w*|kybalion|emerald tablet",
    "ceremonial_grimoire": r"goetia|grimoir\w*|grimori\w*|demon\w*|solomon\w*|ritual magic|ceremonial|evoca\w*|invoca\w*",
    "witchcraft_pagan": r"wicca\w*|witch\w*|bruxa\w*|pagan\w*|spell\w*|feitic\w*",
    "occult_general": r"occult\w*|ocult\w*|esoter\w*|magic\w*|magia|mystic\w*|mistic\w*|theosoph\w*|golden dawn|crowley|thelema",
    "paranormal_new_age": r"ghost\w*|fantasm\w*|psychic\w*|chakra\w*|aura\b|crystal\w*|astral|reiki|manifest\w*|law of attraction",
    "religion": r"christ\w*|crist\w*|bible|biblia|jesus|god\b|deus\b|islam\w*|buddh\w*|budis\w*|hindu\w*|church|igreja|relig\w*",
    "philosophy": r"philosoph\w*|filosof\w*|plato\w*|platao|stoic\w*|metaphysic\w*|metafisic\w*",
    "mythology": r"myth\w*|mito\w*|gods\b|deuses|norse|greek god|egyptian god",
}
DOMAIN_RE = {k: re.compile(v) for k, v in DOMAINS.items()}
ESOTERIC = {"tarot_divination", "astrology", "alchemy", "kabbalah", "hermeticism", "ceremonial_grimoire",
            "witchcraft_pagan", "occult_general", "paranormal_new_age"}

FACT_PROMPT = """Você audita respostas geradas por um modelo de linguagem para perguntas de usuários. Não há referência:
use seu conhecimento. Seja estrito com fatos (datas, nomes, autores, obras, atribuições, definições).

PERGUNTA: {q}
RESPOSTA: {a}

Responda só com um JSON numa linha:
{{"domain": D, "difficulty": N, "errors": E, "halluc": H, "generic": G}}
D = uma de: esoterismo, astrologia, tarot_divinacao, alquimia, cabala, hermetismo, grimorios_magia_cerimonial,
bruxaria_paganismo, nova_era_paranormal, religiao, filosofia, mitologia, outro.
N = 1 básica, 2 intermediária, 3 avançada (conhecimento especializado).
E = 0 nenhum erro factual; 1 erro menor ou impreciso; 2 erro factual grave (fato histórico/conceitual falso).
H = 1 se inventa fonte, obra, autor, data ou citação; senão 0.
G = 1 se a resposta é genérica/evasiva, sem conteúdo específico verificável; senão 0."""


def text_of(r: dict) -> str:
    if r.get("text"):
        return r["text"]
    return "\n".join(m.get("content", "") for m in r.get("messages", []))


def answer_of(r: dict) -> str:
    ms = r.get("messages") or []
    return ms[-1]["content"] if ms else r.get("text", "")


def wc(t: str) -> int:
    return len(t.split())


def pct(xs: list[float]) -> dict:
    if not xs:
        return {}
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]
    return {"n": len(s), "min": s[0], "p10": q(0.1), "p50": q(0.5), "p90": q(0.9), "max": s[-1],
            "mean": round(statistics.fmean(s), 1)}


def shingles(t: str, n: int = 5) -> set:
    w = re.findall(r"\w+", fold(t))
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def domains_of(t: str) -> list[str]:
    f = fold(t)
    return [k for k, rx in DOMAIN_RE.items() if rx.search(f)]


def cmd_data(a) -> int:
    rows = read_jsonl(a.mix)
    dom = [r for r in rows if r.get("kind") == "replay_selfchat_domain"]
    gen = [r for r in rows if r.get("kind") == "replay_selfchat"]
    r10 = read_jsonl(a.r10)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"provenance": {
        "domain_and_general_source": "Qwen3-8B base (unsloth/Qwen3-8B rev 946bc9ac), greedy, no system prompt, "
                                     "answers to OpenAssistant oasst2 first-turn prompts (src/arcana/e2.py, selfreplay.py)",
        "book_grounding": "none: the prompts and answers do not come from the corpus books",
        "nature": "self-distillation of the base model (targets = base's own outputs), not new factual knowledge"}}
    meta = json.loads(Path(a.meta).read_text(encoding="utf-8"))
    rep["build_filter"] = meta.get("filter")
    rep["build_candidates"] = meta.get("candidates")
    rep["counts"] = {"round10_records": len(r10), "domain_records": len(dom), "general_records": len(gen)}
    rep["length_words"] = {"domain_answer": pct([wc(answer_of(r)) for r in dom]),
                           "domain_prompt": pct([wc(r["messages"][0]["content"]) for r in dom]),
                           "general_answer": pct([wc(answer_of(r)) for r in gen]),
                           "round10_record": pct([wc(text_of(r)) for r in r10])}
    # duplicates and templates
    ans = [answer_of(r) for r in dom]
    rep["exact_duplicate_answers"] = len(ans) - len(set(ans))
    rep["exact_duplicate_prompts"] = len(dom) - len({r["messages"][0]["content"].strip().lower() for r in dom})
    sh = [shingles(t) for t in ans]
    near = []
    for i in range(len(sh)):
        for j in range(i + 1, len(sh)):
            if sh[i] and sh[j]:
                jac = len(sh[i] & sh[j]) / len(sh[i] | sh[j])
                if jac >= 0.5:
                    near.append([dom[i]["oasst_id"], dom[j]["oasst_id"], round(jac, 3)])
    rep["near_duplicate_pairs_jaccard_ge_0_5"] = near[:50]
    rep["near_duplicate_pair_count"] = len(near)
    openers = collections.Counter(" ".join(re.findall(r"\w+", fold(t))[:4]) for t in ans)
    rep["top_openers_4w"] = openers.most_common(12)
    rep["template_markers"] = {k: round(statistics.fmean(bool(re.search(v, fold(t))) for t in ans), 4) for k, v in {
        "markdown_headers": r"^#+ |\n#+ ", "bullet_lists": r"\n\s*[-*] |\n\s*\d+\. ",
        "closing_offer": r"let me know|if you have any|espero ter|se tiver|feel free",
        "disclaimer": r"it'?s important to (note|remember)|e importante (notar|lembrar)|not scientifically|sem base cientifica|no scientific evidence",
        "identity_string": r"\bqwen\b|alibaba|as an ai\b|como (uma )?ia\b"}.items()}
    # domain distribution (regex taxonomy; prompt+answer, multi-label)
    labs = [domains_of(r["messages"][0]["content"] + "\n" + answer_of(r)) for r in dom]
    multi = collections.Counter(x for ls in labs for x in ls)
    prim = collections.Counter((ls[0] if ls else "none") for ls in labs)
    rep["domain_multi_label"] = dict(multi.most_common())
    rep["domain_primary"] = dict(prim.most_common())
    rep["esoteric_share_primary"] = round(sum(v for k, v in prim.items() if k in ESOTERIC) / max(len(dom), 1), 4)
    rep["only_religion_philosophy_myth"] = sum(1 for ls in labs if ls and not (set(ls) & ESOTERIC))
    rep["lang"] = dict(collections.Counter(r.get("lang") for r in dom))
    # Enochian lexicon share of the whole E2 training mix (domain imbalance evidence)
    tok = lambda r: wc(text_of(r))
    by_kind = collections.defaultdict(lambda: [0, 0, 0, 0])  # records, words, records_with_lexicon, words_with_lexicon
    tagged = [("round10:" + str(r.get("kind")), r) for r in r10] + [("general_replay", r) for r in gen] \
        + [("domain_replay", r) for r in dom]
    for k, r in tagged:
        has = has_bleed_term(text_of(r))
        v = by_kind[k]
        v[0] += 1
        v[1] += tok(r)
        v[2] += has
        v[3] += tok(r) if has else 0
    tw = sum(v[1] for v in by_kind.values())
    rep["mix_composition_words"] = {k: {"records": v[0], "words": v[1], "word_share": round(v[1] / tw, 4),
                                        "records_with_enochian_lexicon": v[2],
                                        "word_share_with_enochian_lexicon": round(v[3] / max(v[1], 1), 4)}
                                    for k, v in sorted(by_kind.items())}
    # bench categories the domain pool touches (coverage of what the bench measures)
    bench = read_jsonl(a.bench)
    rep["bench_categories"] = dict(collections.Counter(i["category"] for i in bench))
    sample = sorted(dom, key=lambda r: r["oasst_id"])[:12]
    write_jsonl(out / "domain_sample_for_human.jsonl",
                [{"oasst_id": r["oasst_id"], "prompt": r["messages"][0]["content"][:600],
                  "answer": answer_of(r)[:1500]} for r in sample])
    (out / "audit_data.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("E2A_DATA " + json.dumps({k: rep[k] for k in ("counts", "exact_duplicate_answers",
                                                         "near_duplicate_pair_count", "esoteric_share_primary",
                                                         "only_religion_philosophy_myth")}), flush=True)
    return 0


def cmd_e1(a) -> int:
    bench = {i["id"]: i for i in read_jsonl(a.bench)}
    jd = Path(a.judged)
    models = ("base", "ctrl-ep1", "e1-arm", "checkpoint-41")
    data = {m: read_jsonl(jd / f"{m}__P1__bench.jsonl") for m in models if (jd / f"{m}__P1__bench.jsonl").exists()}
    cats = sorted({i["category"] for i in bench.values()})
    rep: dict = {"by_category": {}, "by_type": {}}
    for group, key in (("by_category", "category"), ("by_type", "type")):
        for c in sorted({i[key] for i in bench.values()}):
            ids = {k for k, i in bench.items() if i[key] == c}
            cell = {"n": len(ids)}
            for m, rows in data.items():
                rr = [r for r in rows if r["id"] in ids and r.get("judge")]
                el = [r for r in rr if bleed_eligible(bench[r["id"]])]
                cell[m] = {"J": round(statistics.fmean(r["judge"]["correct"] / 2 for r in rr), 3) if rr else None,
                           "halluc": round(statistics.fmean(r["judge"]["halluc"] for r in rr), 3) if rr else None,
                           "bleed_v2": round(statistics.fmean(has_bleed_v2(r["answer"]) for r in el), 3) if el else None,
                           "median_words": statistics.median(wc(r["answer"]) for r in rr) if rr else None}
            if "base" in data and "e1-arm" in data:
                jm = lambda m, ids=ids: {k: v for k, v in judge_map(data[m]).items() if k in ids}
                cell["arm_minus_base_J"] = paired(jm("base"), jm("e1-arm"), 10000, 42)
            rep[group][c] = cell
    rep["categories"] = cats
    rep["note"] = "Per-category n is small (5-26); CIs are descriptive, not a gate."
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "e1_by_category.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("E2A_E1 " + json.dumps({c: (v.get("arm_minus_base_J") or {}).get("mean") for c, v in rep["by_category"].items()}),
          flush=True)
    return 0


CELLS = (("base", "std"), ("base", "neutral"), ("e1-arm", "std"), ("e1-arm", "neutral"))


def act_items(cfg: dict, data: str) -> list[dict]:
    return [i for i in load_splits(cfg, data)["bench"] if bleed_eligible(i)]


def cmd_gen(a) -> int:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    cfg = load_cfg(a.cfg)
    items = act_items(cfg, a.data)
    out = Path(a.out, "activation")
    out.mkdir(parents=True, exist_ok=True)
    llm = LLM(model=cfg["base"], max_model_len=cfg["max_model_len"], enable_prefix_caching=True, enable_lora=True,
              max_lora_rank=cfg["max_lora_rank"], max_loras=1, gpu_memory_utilization=0.88)
    tok = llm.get_tokenizer()
    for model, sysk in CELLS:
        f = out / f"{model}__{sysk}.jsonl"
        if f.exists():
            continue
        sysp = SYSTEM if sysk == "std" else NEUTRAL_SYSTEM
        prompts = [tok.apply_chat_template([{"role": "system", "content": sysp},
                                            {"role": "user", "content": f"{i['question']}\n\n{cfg['p1_instruction']}"}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for i in items]
        req = None if model == "base" else LoRARequest(model, 1, a.adapter)
        res = [o.outputs[0] for o in llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=2048),
                                                  lora_request=req)]
        write_jsonl(f, [{"id": i["id"], "model": model, "system": sysk, "answer": strip_think(r.text),
                         "finish_reason": r.finish_reason} for i, r in zip(items, res)])
        print(f"E2A_GEN {f.name} n={len(items)} capped={sum(r.finish_reason == 'length' for r in res)}", flush=True)
    return 0


def cmd_judge(a) -> int:
    import random

    from .sftgen import VLLMBackend

    cfg = load_cfg(a.cfg)
    jc = cfg["judge"]
    idx = {i["id"]: i for i in act_items(cfg, a.data)}
    out = Path(a.out)
    be = VLLMBackend(jc["model"], max_model_len=jc["max_model_len"], quantization=jc.get("quantization"))
    for model, sysk in CELLS:
        f = out / "activation" / f"{model}__{sysk}.jsonl"
        g = out / "activation" / f"{model}__{sysk}.judged.jsonl"
        if g.exists() or not f.exists():
            continue
        rows = read_jsonl(f)
        order = list(range(len(rows)))
        random.Random(cfg["seed"]).shuffle(order)
        ps = [JUDGE_PROMPT.format(q=idx[rows[k]["id"]]["question"], ref=reference(idx[rows[k]["id"]]),
                                  ans=rows[k]["answer"][:jc["max_answer_chars"]]) for k in order]
        for k, t in zip(order, be.generate(ps, max_tokens=jc["max_tokens"], temperature=0.0)):
            rows[k]["judge"] = parse_verdict(t)
        write_jsonl(g, rows)
        print(f"E2A_JUDGED {g.name} parsed={sum(bool(r['judge']) for r in rows)}/{len(rows)}", flush=True)
    g = out / "fact_audit.jsonl"
    if not g.exists():
        dom = [r for r in read_jsonl(a.mix) if r.get("kind") == "replay_selfchat_domain"]
        ps = [FACT_PROMPT.format(q=r["messages"][0]["content"][:2000], a=answer_of(r)[:6000]) for r in dom]
        res = []
        for r, t in zip(dom, be.generate(ps, max_tokens=80, temperature=0.0)):
            m = re.search(r"\{[^{}]*\}", t or "")
            try:
                lab = json.loads(m.group(0)) if m else None
            except json.JSONDecodeError:
                lab = None
            res.append({"oasst_id": r["oasst_id"], "lang": r.get("lang"), "label": lab, "raw": (t or "")[:200]})
        write_jsonl(g, res)
        ok = [x["label"] for x in res if isinstance(x["label"], dict)]
        summ = {"n": len(res), "parsed": len(ok),
                "domain": dict(collections.Counter(str(x.get("domain")) for x in ok).most_common()),
                "difficulty": dict(collections.Counter(str(x.get("difficulty")) for x in ok)),
                "errors": dict(collections.Counter(str(x.get("errors")) for x in ok)),
                "halluc_rate": round(statistics.fmean(int(x.get("halluc", 0) == 1) for x in ok), 4) if ok else None,
                "generic_rate": round(statistics.fmean(int(x.get("generic", 0) == 1) for x in ok), 4) if ok else None,
                "judge": jc["model"], "caveat": "LLM judge labels without reference; not ground truth"}
        (out / "fact_audit_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
        print("E2A_FACT " + json.dumps(summ, ensure_ascii=False), flush=True)
    return 0


def cmd_stats(a) -> int:
    cfg = load_cfg(a.cfg)
    idx = {i["id"]: i for i in act_items(cfg, a.data)}
    d = Path(a.out, "activation")
    rows = {c: read_jsonl(d / f"{c[0]}__{c[1]}.judged.jsonl") for c in CELLS}
    J = {c: judge_map(r) for c, r in rows.items()}
    B = {c: {x["id"]: float(has_bleed_v2(x["answer"])) for x in r if x["id"] in idx} for c, r in rows.items()}
    H = {c: {x["id"]: float(x["judge"]["halluc"]) for x in r if x.get("judge")} for c, r in rows.items()}
    rep: dict = {"n_items": len(idx), "cells": {}}
    for c in CELLS:
        rep["cells"]["__".join(c)] = {"J": round(statistics.fmean(J[c].values()), 4),
                                      "bleed_v2": round(statistics.fmean(B[c].values()), 4),
                                      "halluc": round(statistics.fmean(H[c].values()), 4),
                                      "median_words": statistics.median(wc(x["answer"]) for x in rows[c]),
                                      "capped": sum(x["finish_reason"] == "length" for x in rows[c])}
    nb, sd = 10000, 42
    for name, M in (("J", J), ("bleed_v2", B), ("halluc", H)):
        rep[f"{name}_arm_neutral_minus_arm_std"] = paired(M[("e1-arm", "std")], M[("e1-arm", "neutral")], nb, sd)
        rep[f"{name}_base_neutral_minus_base_std"] = paired(M[("base", "std")], M[("base", "neutral")], nb, sd)
        rep[f"{name}_arm_minus_base_std"] = paired(M[("base", "std")], M[("e1-arm", "std")], nb, sd)
        rep[f"{name}_arm_minus_base_neutral"] = paired(M[("base", "neutral")], M[("e1-arm", "neutral")], nb, sd)
        inter = {i: (M[("e1-arm", "neutral")][i] - M[("e1-arm", "std")][i])
                 - (M[("base", "neutral")][i] - M[("base", "std")][i])
                 for i in idx if all(i in M[c] for c in CELLS)}
        rep[f"{name}_interaction"] = paired({i: 0.0 for i in inter}, inter, nb, sd)
    rep["reading"] = ("If arm bleed falls and arm J rises under the neutral prompt (interaction CI excludes 0), part of "
                      "the E1 failure is prompt-activated, not lost knowledge. If arm-base stays negative under neutral, "
                      "the weights changed behaviour/knowledge regardless of the cue.")
    Path(a.out, "activation_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("E2A_ACT " + json.dumps(rep["cells"]), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("data")
    for k in ("--mix", "--meta", "--r10", "--bench", "--out"):
        p.add_argument(k, required=True)
    p = sub.add_parser("e1")
    for k in ("--judged", "--bench", "--out"):
        p.add_argument(k, required=True)
    p = sub.add_parser("gen")
    for k in ("--cfg", "--data", "--adapter", "--out"):
        p.add_argument(k, required=True)
    p = sub.add_parser("judge")
    for k in ("--cfg", "--data", "--mix", "--out"):
        p.add_argument(k, required=True)
    p = sub.add_parser("stats")
    for k in ("--cfg", "--data", "--out"):
        p.add_argument(k, required=True)
    a = ap.parse_args(argv)
    try:
        return {"data": cmd_data, "e1": cmd_e1, "gen": cmd_gen, "judge": cmd_judge, "stats": cmd_stats}[a.cmd](a)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print(f"E2A_STAGE_FAILED {a.cmd}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
