"""E1 general self-replay data (decision record 2026-12-28T10:11:27Z in results/decisions.jsonl).

Replay = the base model's own chat answers to licence-safe general prompts, ADDED to the round-10 data:

    python -m arcana.selfreplay prompts --evals B.jsonl D.jsonl T.jsonl --out DIR          # CPU
    python -m arcana.selfreplay gen     --prompts DIR/prompts.jsonl --base-revision SHA \
        --copy-sources cpt_v3.jsonl ... --target-tokens 556965 --out DIR                    # GPU (vLLM, Qwen3-8B)
    python -m arcana.selfreplay mix     --src probe_eno_v1 --replay DIR/replay.jsonl --out probe_eno_rp30 \
        [--hub-repo arcana-foundation/probe_eno_rp30]                                    # CPU

prompts: first-turn user prompts of OpenAssistant/oasst2 (the dataset card licence must be apache-2.0, else stop);
  all pt-BR prompts that pass the filters first, then English; 8-400 words; no code-only prompts; any prompt matching
  arcana.replay.TERMS (esoteric / religion / occult) dropped; 8-gram + LCS + embedding decontamination against bench
  v2, probe dev/test (which also hold the judge-calibration items). Order is fixed by seed.
gen: greedy (temperature 0), thinking off, no system prompt (the round-10 chat_qa format), max_tokens 1024, capped
  answers dropped, answers matching TERMS dropped, copy check against cpt_v3 (longest shared run <= 12 words), then
  records are taken in prompt order until the rendered chat-template token count reaches the target (+-2%).
mix: round-10 train.jsonl is copied byte for byte and the replay records are appended; val.jsonl is copied unchanged;
  manifest.json records hashes, counts, tokens and language shares. Optional upload to a NEW private HF dataset
  (privacy asserted in code before the upload).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import traceback
from pathlib import Path

from .replay import TERMS

OASST = "OpenAssistant/oasst2"
LANG_ORDER = ("pt-BR", "en")
TOLERANCE = 0.02
MAX_COPY_RUN = 12
RECORD_KIND, RECORD_SOURCE, RECORD_LICENSE = "replay_selfchat", "oasst2+qwen3_8b", "apache-2.0"


def read_jsonl(p) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(p, rows: list[dict]) -> None:
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- prompt filters (pure)

CODE_LINE = re.compile(r"^\s*(```|def |class |import |from \S+ import|#include|function |public |var |let |const |"
                       r"[{}();]+$|<\/?\w+[^>]*>$|\$ |SELECT |for\s*\(|if\s*\()")


def is_code_only(text: str) -> bool:
    """True when most non-empty lines look like code (the prompt is a code dump, not a chat request)."""
    lines = [x for x in text.splitlines() if x.strip()]
    if not lines:
        return True
    code = sum(bool(CODE_LINE.match(x)) for x in lines)
    return "```" in text and code / len(lines) >= 0.5 or code / len(lines) >= 0.7


def keep_prompt(text: str, min_words: int = 8, max_words: int = 400) -> tuple[bool, str]:
    n = len(text.split())
    if n < min_words or n > max_words:
        return False, "length"
    if is_code_only(text):
        return False, "code_only"
    if TERMS.search(text):
        return False, "esoteric_terms"
    return True, "ok"


def first_turn_prompts(rows, langs=LANG_ORDER) -> list[dict]:
    """oasst2 message rows -> root prompts (no parent, role prompter, not deleted, review passed if present)."""
    out = []
    for r in rows:
        if r.get("parent_id") is not None or r.get("role") != "prompter" or r.get("lang") not in langs:
            continue
        if r.get("deleted") or r.get("review_result") is False:
            continue
        out.append({"id": r["message_id"], "lang": r["lang"], "prompt": r["text"].strip()})
    return out


def order_prompts(prompts: list[dict], seed: int, langs=LANG_ORDER) -> list[dict]:
    """pt-BR first, then English; shuffled with a fixed seed inside each language; duplicates dropped."""
    rnd = random.Random(seed)
    seen, out = set(), []
    for lang in langs:
        grp = sorted((p for p in prompts if p["lang"] == lang), key=lambda p: p["id"])
        rnd.shuffle(grp)
        for p in grp:
            k = " ".join(p["prompt"].lower().split())
            if k not in seen:
                seen.add(k)
                out.append(p)
    return out


# ---------------------------------------------------------------- copy check and budget (pure)

def words(t: str) -> list[str]:
    return re.findall(r"\w+", (t or "").lower())


def ngram_hashes(texts, n: int = MAX_COPY_RUN + 1) -> set[int]:
    out: set[int] = set()
    for t in texts:
        w = words(t)
        out.update(hash(tuple(w[i:i + n])) for i in range(len(w) - n + 1))
    return out


def copy_ok(text: str, source_grams: set[int], n: int = MAX_COPY_RUN + 1) -> bool:
    """Longest run shared with the sources <= n-1 words <=> no shared n-gram."""
    w = words(text)
    return not any(hash(tuple(w[i:i + n])) in source_grams for i in range(len(w) - n + 1))


def select_by_budget(records: list[dict], target: int, tol: float = TOLERANCE) -> tuple[list[dict], int]:
    """Take records in order until the token sum reaches the target; the result must land within +-tol."""
    out, total = [], 0
    for r in records:
        if total >= target:
            break
        out.append(r)
        total += r["n_tokens"]
    if not (1 - tol) * target <= total <= (1 + tol) * target:
        raise SystemExit(f"SELFREPLAY_BUDGET_MISS tokens={total} target={target} tol={tol}")
    return out, total


def replay_source(base: str | None) -> str:
    """Provenance label of a replay record: the prompt source plus the model that actually answered. The constant
    RECORD_SOURCE names the round-10 generator (Qwen3-8B); cpt_k3 generates with Qwen3-14B and must say so."""
    if not base:
        return RECORD_SOURCE
    return "oasst2+" + base.split("/")[-1].lower().replace("-", "_")


def make_record(prompt: dict, answer: str, n_tokens: int, base: str | None = None) -> dict:
    return {"messages": [{"role": "user", "content": prompt["prompt"]}, {"role": "assistant", "content": answer}],
            "kind": RECORD_KIND, "source": replay_source(base), "license": RECORD_LICENSE, "lang": prompt["lang"],
            "oasst_id": prompt["id"], "n_tokens": n_tokens}


# ---------------------------------------------------------------- mix (pure file ops)

def build_mix(src: Path, replay: list[dict], out: Path) -> dict:
    """Round-10 train.jsonl copied byte for byte, replay appended; val.jsonl copied; returns the manifest."""
    out.mkdir(parents=True, exist_ok=True)
    if (out / "train.jsonl").exists():
        raise SystemExit(f"SELFREPLAY_EXISTS {out}/train.jsonl (new versions get new names)")
    src_train = (src / "train.jsonl").read_bytes()
    if src_train and not src_train.endswith(b"\n"):
        src_train += b"\n"
    body = "".join(json.dumps({k: v for k, v in r.items() if k != "n_tokens"}, ensure_ascii=False) + "\n"
                   for r in replay).encode("utf-8")
    (out / "train.jsonl").write_bytes(src_train + body)
    if (src / "val.jsonl").exists():
        shutil.copyfile(src / "val.jsonl", out / "val.jsonl")
    langs: dict[str, int] = {}
    ltok: dict[str, int] = {}
    for r in replay:
        langs[r["lang"]] = langs.get(r["lang"], 0) + 1
        ltok[r["lang"]] = ltok.get(r["lang"], 0) + r["n_tokens"]
    rtok = sum(r["n_tokens"] for r in replay)
    return {"source_dataset": str(src), "source_train_sha256": sha256_file(src / "train.jsonl"),
            "source_train_records": sum(1 for x in (src / "train.jsonl").read_text(encoding="utf-8").splitlines()
                                        if x.strip()),
            "replay_records": len(replay), "replay_tokens": rtok,
            "replay_language_records": langs,
            "replay_language_token_share": {k: round(v / max(rtok, 1), 4) for k, v in ltok.items()},
            "train_sha256": sha256_file(out / "train.jsonl"),
            "val_sha256": sha256_file(out / "val.jsonl") if (out / "val.jsonl").exists() else None,
            "replay_kind": RECORD_KIND, "replay_source": RECORD_SOURCE, "replay_license": RECORD_LICENSE}


# ---------------------------------------------------------------- commands (Colab)

def assert_oasst_licence(repo: str = OASST) -> str:
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(repo)
    lic = (getattr(info, "card_data", None) or {}).get("license") if getattr(info, "card_data", None) else None
    lic = lic[0] if isinstance(lic, list) else lic
    if str(lic).lower() != "apache-2.0":
        raise SystemExit(f"SELFREPLAY_LICENCE {repo} card licence is {lic!r}, not apache-2.0: stopping")
    return info.sha


def cmd_prompts(a) -> int:
    from datasets import load_dataset

    from . import decontam

    rev = assert_oasst_licence()
    rows = []
    for split in ("train", "validation"):
        rows += list(load_dataset(OASST, split=split, revision=rev))
    cand = first_turn_prompts(rows)
    stats: dict[str, int] = {}
    kept = []
    for p in cand:
        ok, why = keep_prompt(p["prompt"])
        stats[why] = stats.get(why, 0) + 1
        if ok:
            kept.append(p)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "prompts_candidates.jsonl"
    write_jsonl(tmp, [{"id": p["id"], "text": p["prompt"]} for p in kept])
    report, removed = decontam.run([str(tmp)], a.evals, embed=True, embed_remove=True)
    removed_lines = {int(k.rsplit(":", 1)[1]) for k in removed}
    clean = [p for i, p in enumerate(kept, start=1) if i not in removed_lines]
    final = order_prompts(clean, a.seed)
    write_jsonl(out / "prompts.jsonl", final)
    meta = {"oasst2_revision": rev, "licence": "apache-2.0", "first_turn_prompts": len(cand), "filter": stats,
            "decontam_removed": len(removed), "decontam_totals": report["totals"], "evals": a.evals,
            "final": len(final), "by_lang": {lang: sum(p["lang"] == lang for p in final) for lang in LANG_ORDER}}
    (out / "prompts_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"SELFREPLAY_PROMPTS {json.dumps(meta)}", flush=True)
    return 0


def cmd_gen(a) -> int:
    from vllm import LLM, SamplingParams

    prompts = read_jsonl(a.prompts)
    src_grams = ngram_hashes(r.get("text", "") for f in a.copy_sources for r in read_jsonl(f))
    llm = LLM(model=a.base, revision=a.base_revision, max_model_len=4096, enable_prefix_caching=True,
              gpu_memory_utilization=0.90, max_num_seqs=256)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    recs, stats, total = [], {"capped": 0, "esoteric_answer": 0, "copy": 0, "empty": 0, "kept": 0}, 0
    for start in range(0, len(prompts), a.chunk):
        if total >= a.target_tokens:
            break
        chunk = prompts[start:start + a.chunk]
        rendered = [tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False) for p in chunk]
        for p, o in zip(chunk, llm.generate(rendered, sp)):
            r = o.outputs[0]
            ans = re.sub(r"<think>.*?</think>", "", r.text, flags=re.DOTALL).strip()
            why = ("capped" if r.finish_reason == "length" else "empty" if not ans else
                   "esoteric_answer" if TERMS.search(ans) else "copy" if not copy_ok(ans, src_grams) else "kept")
            stats[why] += 1
            if why != "kept":
                continue
            msgs = [{"role": "user", "content": p["prompt"]}, {"role": "assistant", "content": ans}]
            n = len(tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False,
                                                enable_thinking=False))["input_ids"])
            recs.append(make_record(p, ans, n, a.base))
            total += n
        print(f"SELFREPLAY_GEN prompts={start + len(chunk)} kept={len(recs)} tokens={total} {stats}", flush=True)
    sel, tot = select_by_budget(recs, a.target_tokens)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "replay.jsonl", sel)
    meta = {"base": a.base, "base_revision": a.base_revision, "temperature": 0.0, "enable_thinking": False,
            "system_prompt": None, "max_tokens": a.max_tokens, "target_tokens": a.target_tokens, "tokens": tot,
            "records": len(sel), "filter": stats, "copy_sources": a.copy_sources, "max_copy_run": MAX_COPY_RUN}
    (out / "replay_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"SELFREPLAY_DONE {json.dumps(meta)}", flush=True)
    return 0


def push_private(folder: Path, repo: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    if api.repo_exists(repo, repo_type="dataset"):
        raise SystemExit(f"SELFREPLAY_REPO_EXISTS {repo} (new versions get new names)")
    api.create_repo(repo, repo_type="dataset", private=True)
    if not api.repo_info(repo, repo_type="dataset").private:
        raise SystemExit(f"SELFREPLAY_NOT_PRIVATE {repo}: refusing to upload")
    info = api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(folder),
                             commit_message="E1 probe_eno_v1 + 0.30 general self-replay")
    print(f"SELFREPLAY_PUSHED {repo} {info.oid}", flush=True)


def cmd_mix(a) -> int:
    replay = read_jsonl(a.replay)
    man = build_mix(Path(a.src), replay, Path(a.out))
    meta = Path(a.replay).with_name("replay_meta.json")
    if meta.exists():
        man["replay_meta"] = json.loads(meta.read_text(encoding="utf-8"))
    Path(a.out, "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"SELFREPLAY_MIX {json.dumps({k: v for k, v in man.items() if k != 'replay_meta'})}", flush=True)
    if a.hub_repo:
        push_private(Path(a.out), a.hub_repo)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--evals", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    g = sub.add_parser("gen")
    g.add_argument("--prompts", required=True)
    g.add_argument("--base", default="unsloth/Qwen3-8B")  # the round-10 training base
    g.add_argument("--base-revision", required=True)
    g.add_argument("--copy-sources", nargs="+", required=True)
    g.add_argument("--target-tokens", type=int, default=556965)
    g.add_argument("--max-tokens", type=int, default=1024)
    g.add_argument("--chunk", type=int, default=1500)
    g.add_argument("--out", required=True)
    m = sub.add_parser("mix")
    m.add_argument("--src", required=True)
    m.add_argument("--replay", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--hub-repo", default=None)
    a = ap.parse_args(argv)
    try:
        return {"prompts": cmd_prompts, "gen": cmd_gen, "mix": cmd_mix}[a.cmd](a)
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print(f"SELFREPLAY_FAILED {a.cmd}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
