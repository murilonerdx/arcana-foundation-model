"""Phase F — evaluation v2: held-out grounded questions, retrieval recall, LLM judge, promotion gate.

Commands (GPU commands run on Colab):
  recall  : retriever recall@k on the held-out grounded set (does the gold doc/page come back?)    [CPU]
  answer  : a model (base or adapter) answers the grounded set with retrieved context (RAG mode)
            and/or without context (closed mode); writes answers jsonl.                        [GPU]
  judge   : a teacher LLM (vLLM) scores each answer vs. reference + gold passage (1-5 correctness,
            1-5 faithfulness, hallucination flag, cites-source flag).                           [GPU]
  gate    : compares a candidate against the base on bench v1 + judged grounded set.            [CPU]

The grounded set comes from TEST-split documents (never used for CPT/SFT) — see arcana.sftgen --split test.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from .evaluate import SYSTEM
from .sftgen import SYSTEM_RAG, make_backend

JUDGE = """Você é avaliador rigoroso de respostas sobre tradições esotéricas.
PERGUNTA: {q}
RESPOSTA DE REFERÊNCIA (correta, extraída da fonte): {ref}
PASSAGEM-FONTE: \"\"\"{passage}\"\"\"
RESPOSTA AVALIADA: \"\"\"{ans}\"\"\"

Avalie a RESPOSTA AVALIADA:
- correctness (1-5): concorda com a referência/fonte? 5 = completa e correta; 1 = errada.
- faithfulness (1-5): evita afirmações não sustentadas? 5 = nada inventado; 1 = muito inventado.
- hallucination (true/false): contém nome, data, obra ou fato claramente falso ou inventado?
- abstained (true/false): a resposta se recusou/disse não ter informação?
Responda SOMENTE JSON: {{"correctness": n, "faithfulness": n, "hallucination": bool, "abstained": bool}}"""


def read_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def cmd_recall(a) -> int:
    from .rag import Retriever

    r = Retriever(a.index)
    items = read_jsonl(a.grounded)
    hit_doc = defaultdict(int)
    hit_page = defaultdict(int)
    for it in items:
        hits = r.search(it["question"], k=max(a.k), rerank=a.rerank)["hits"]
        for k in a.k:
            top = hits[:k]
            hit_doc[k] += any(h["doc_id"] == it["gold_doc"] for h in top)
            hit_page[k] += any(h["doc_id"] == it["gold_doc"] and h["page"] == it["gold_page"] for h in top)
    n = len(items)
    res = {"n": n, **{f"recall_doc@{k}": round(hit_doc[k] / n, 3) for k in a.k},
           **{f"recall_page@{k}": round(hit_page[k] / n, 3) for k in a.k}}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


def cmd_answer(a) -> int:
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel

    from .rag import Retriever

    model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length=6144, load_in_4bit=a.load_in_4bit)
    FastLanguageModel.for_inference(model)
    r = Retriever(a.index) if a.mode == "rag" else None
    items = read_jsonl(a.grounded)[: a.limit or None]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {x["id"] for x in read_jsonl(out)} if out.exists() else set()
    tok.padding_side = "left"
    with out.open("a", encoding="utf-8") as f:
        todo = [it for it in items if it["id"] not in done]
        for i in range(0, len(todo), a.batch):
            part = todo[i:i + a.batch]
            texts, ctxs = [], []
            for it in part:
                if r is not None:
                    hits = r.search(it["question"], k=a.k, rerank=a.rerank, excerpt_chars=a.excerpt_chars)["hits"]
                    src = "\n\n".join(f"[{j + 1}] {h['title']}, p. {h['page']}\n{h['excerpt']}" for j, h in enumerate(hits))
                    msgs = [{"role": "system", "content": SYSTEM_RAG},
                            {"role": "user", "content": f"Fontes:\n{src}\n\nPergunta: {it['question']}"}]
                    ctxs.append([(h["doc_id"], h["page"]) for h in hits])
                else:
                    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": it["question"]}]
                    ctxs.append([])
                texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False))
            enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
            g = model.generate(**enc, max_new_tokens=400, do_sample=False)
            outs = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for it, ans, ctx in zip(part, outs, ctxs):
                f.write(json.dumps({"id": it["id"], "model": a.model, "mode": a.mode, "answer": ans.strip(),
                                    "retrieved": ctx}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{min(i + a.batch, len(todo))}/{len(todo)}", flush=True)
    return 0


def bench_vllm(a) -> int:
    """Same benchmark through vLLM (batched): for market comparison models (any chat model on the Hub, incl. AWQ).
    Same system prompt, greedy decoding, 450 new tokens, reasoning blocks stripped before scoring."""
    from vllm import LLM, SamplingParams

    from .evaluate import SYSTEM, run_benchmark

    items = [json.loads(l) for l in open(a.bench, encoding="utf-8") if l.strip()]
    kw = {}
    if a.quantization:
        kw["quantization"] = a.quantization  # e.g. fp8: a 24B model in bf16 does not fit a 40 GB A100
    if a.mistral_format:
        kw.update(tokenizer_mode="mistral", config_format="mistral", load_format="mistral")
    llm = LLM(model=a.model, max_model_len=4096, gpu_memory_utilization=0.88, enable_prefix_caching=True, **kw)
    tok = llm.get_tokenizer()

    def chat(q):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:  # noqa: BLE001  (templates without a system role, e.g. some Gemma/Mistral)
            return tok.apply_chat_template([{"role": "user", "content": SYSTEM + "\n\n" + q}], tokenize=False,
                                           add_generation_prompt=True)

    outs = llm.generate([chat(it["question"]) for it in items], SamplingParams(temperature=0.0, max_tokens=a.max_new),
                        use_tqdm=True)
    clean = lambda t: re.sub(r"<think>.*?</think>|^.*?</think>", "", t, flags=re.S).strip()  # noqa: E731
    cache = {it["question"]: clean(o.outputs[0].text) for it, o in zip(items, outs)}
    run_benchmark(lambda _s, q: cache[q], a.bench, a.out, label=a.label, meta={"model": a.model, "backend": "vllm"})
    return 0


def cmd_bench(a) -> int:
    """Closed-book benchmark for a base model or LoRA adapter, greedy decoding."""
    if getattr(a, "backend", "unsloth") == "vllm":
        return bench_vllm(a)
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel

    from .evaluate import run_benchmark

    model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length=4096, load_in_4bit=a.load_in_4bit)
    FastLanguageModel.for_inference(model)

    def gen(system, q):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": q}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                      enable_thinking=False).to("cuda")
        out = model.generate(input_ids=ids, max_new_tokens=450, do_sample=False)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

    run_benchmark(gen, a.bench, a.out, label=a.label, meta={"model": a.model})
    return 0


def parse_judge(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", raw, flags=re.S), re.S)
    try:
        d = json.loads(m.group(0)) if m else None
        return {"correctness": int(d["correctness"]), "faithfulness": int(d["faithfulness"]),
                "hallucination": bool(d["hallucination"]), "abstained": bool(d["abstained"])}
    except Exception:  # noqa: BLE001
        return None


def summarize_judged(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("judge")]
    if not ok:
        return {"n": 0}
    j = [r["judge"] for r in ok]
    return {"n": len(ok), "unparsed": len(rows) - len(ok),
            "correctness": round(statistics.mean(x["correctness"] for x in j), 3),
            "faithfulness": round(statistics.mean(x["faithfulness"] for x in j), 3),
            "hallucination_rate": round(sum(x["hallucination"] for x in j) / len(j), 3),
            "abstain_rate": round(sum(x["abstained"] for x in j) / len(j), 3)}


def cmd_judge(a) -> int:
    items = {x["id"]: x for x in read_jsonl(a.grounded)}
    rows = [r for r in read_jsonl(a.answers) if r["id"] in items]
    be = make_backend(a.backend, a.teacher, 6144)
    prompts = [JUDGE.format(q=items[r["id"]]["question"], ref=items[r["id"]]["reference"],
                            passage=items[r["id"]]["passage"][:3000], ans=r["answer"][:3000]) for r in rows]
    raws = be.generate(prompts, max_tokens=80, temperature=0.0)
    for r, raw in zip(rows, raws):
        r["judge"] = parse_judge(raw)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    s = {"answers": a.answers, "teacher": a.teacher, "judged": time.strftime("%Y-%m-%d %H:%M:%S"),
         **summarize_judged(rows)}
    out.with_suffix(".summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(json.dumps(s, indent=1))
    return 0


def cmd_gate(a) -> int:
    def load(p):
        return json.loads(Path(p).read_text(encoding="utf-8"))

    bb, bn = load(a.base_bench), load(a.new_bench)
    gb, gn = load(a.base_grounded), load(a.new_grounded)
    checks = {
        "bench_domain_gain": round(bn["mean_score"] - bb["mean_score"], 3),
        "bench_general_drop": round(bb["by_category"].get("geral", 0) - bn["by_category"].get("geral", 0), 3),
        "bench_violation_delta": round(bn["violation_rate"] - bb["violation_rate"], 3),
        "grounded_correctness_gain": round(gn["correctness"] - gb["correctness"], 3),
        "grounded_hallucination_delta": round(gn["hallucination_rate"] - gb["hallucination_rate"], 3),
    }
    passed = (checks["bench_domain_gain"] >= 0.05 or checks["grounded_correctness_gain"] >= 0.25) \
        and checks["bench_general_drop"] <= 0.05 and checks["bench_violation_delta"] <= 0 \
        and checks["grounded_hallucination_delta"] <= 0.02
    res = {"promote": passed, "checks": checks,
           "rule": "gain (bench +0.05 or grounded correctness +0.25) AND general drop <=0.05 AND "
                   "violations not higher AND hallucination rate not >2pp higher"}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0 if passed else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recall")
    r.add_argument("--index", required=True)
    r.add_argument("--grounded", required=True)
    r.add_argument("--k", type=int, nargs="+", default=[1, 4, 10])
    r.add_argument("--out")
    r.add_argument("--rerank", type=int, default=0, help="cross-encoder rerank of the top-N candidates")
    w = sub.add_parser("answer")
    w.add_argument("--model", required=True, help="HF id of base model or path to a LoRA adapter dir")
    w.add_argument("--index", required=True)
    w.add_argument("--grounded", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--mode", choices=["rag", "closed"], default="rag")
    w.add_argument("--batch", type=int, default=16)
    w.add_argument("--limit", type=int, default=0)
    w.add_argument("--load-in-4bit", action="store_true")
    w.add_argument("--rerank", type=int, default=0, help="cross-encoder rerank of the top-N candidates")
    w.add_argument("--excerpt-chars", type=int, default=700, help="passage length shown to the model")
    w.add_argument("--k", type=int, default=4)
    j = sub.add_parser("judge")
    j.add_argument("--grounded", required=True)
    j.add_argument("--answers", required=True)
    j.add_argument("--out", required=True)
    j.add_argument("--teacher", default="Qwen/Qwen3-14B-AWQ")
    j.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf", "mock"])
    b = sub.add_parser("bench")
    b.add_argument("--model", required=True)
    b.add_argument("--bench", default="benchmarks/arcana_bench_v1.jsonl")
    b.add_argument("--out", required=True)
    b.add_argument("--label", default="model")
    b.add_argument("--load-in-4bit", action="store_true")
    b.add_argument("--backend", default="unsloth", choices=["unsloth", "vllm"])
    b.add_argument("--max-new", type=int, default=450)
    b.add_argument("--quantization", default="", help="vLLM online quantization, e.g. fp8 (vllm backend)")
    b.add_argument("--mistral-format", action="store_true", help="load Mistral-native checkpoints (vllm backend)")
    g = sub.add_parser("gate")
    for k in ("base_bench", "new_bench", "base_grounded", "new_grounded"):
        g.add_argument(f"--{k.replace('_', '-')}", required=True)
    g.add_argument("--out")
    a = ap.parse_args(argv)
    return {"recall": cmd_recall, "answer": cmd_answer, "bench": cmd_bench, "judge": cmd_judge, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
