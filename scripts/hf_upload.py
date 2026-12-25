"""Publish ARCANA to the Hugging Face org: org card (Space README), model cards and PRIVATE LoRA adapters.

Driven by results/leaderboard.json: every model with an "hf_repo" gets a repo. Adapters are uploaded only where
the adapter folder exists (Colab with Drive mounted); cards and the org card can be published from anywhere.

Token: HF_TOKEN env var, or Colab Secrets (key icon, name HF_TOKEN, notebook access on). Never printed or stored.

    python scripts/hf_upload.py                 # cards + org card + adapters that exist
    python scripts/hf_upload.py --cards-only    # no weights
    python scripts/hf_upload.py --dry-run       # show what would be uploaded
Model repos are created PRIVATE and the script aborts if a repo is not private. The org card Space is public by
Hugging Face design and contains only text and charts (no data, no weights).
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORG = os.environ.get("HF_ORG", "arcana-foundation")
DRIVE = Path(os.environ.get("ROOT", "/content/drive/MyDrive/ASTARON_NEXUS"))
CARDS = ROOT / "hf"
ALLOW = ["adapter_model.safetensors", "adapter_config.json", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt", "chat_template.jinja"]


def token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from google.colab import userdata
        return userdata.get("HF_TOKEN")
    except Exception:
        return None


def auto_card(key: str, m: dict, lb: dict) -> str:
    """Minimal English card for a model that has no hand-written card yet (measured numbers only)."""
    b2 = lb.get("bench_v2", {}).get(key) or {}
    g = lb.get("grounded", {}).get(key) or {}
    gv = lb.get("grounded_verified", {}).get(key) or {}
    tr = lb.get("train", {}).get(key) or {}
    base = m.get("base", "Qwen/Qwen3-8B")
    llama = "llama" in base.lower()
    lic = "llama3.1" if llama else "mit"
    lines = ["---", f"license: {lic}", f"base_model: {base}", "library_name: peft", "pipeline_tag: text-generation",
             "language:", "- pt", "- en", "tags:", "- lora", "- peft", "- llama" if llama else "- qwen3", "- esotericism",
             "---", "",
             f"# {m['label']}", "",
             "ARCANA LoRA adapter for research on Western esotericism (Hermeticism, alchemy, theurgy, grimoires, "
             f"Qabalah, Golden Dawn, Enochian), on top of {base.split('/')[-1]}.", "",
             *(["Built with Llama (Llama 3.1 Community License).", ""] if llama else []),
             "> ⚠️ Private research release. Not for public redistribution until the owner authorizes it.", "",
             "## Details", "", "| | |", "|---|---|",
             f"| Stage | {'continued pre-training (CPT)' if m['kind'] == 'cpt' else 'supervised fine-tuning (SFT) on the CPT adapter'} |",
             f"| Round | {m.get('round')} |", f"| Method | {tr.get('method', 'LoRA r=64, bf16, A100')} |"]
    if tr:
        lines += [f"| Train records | {tr.get('train_records', '–')} |", f"| Eval loss | {tr.get('eval_loss', '–')} |"]
    lines += ["", "## Evaluation (measured)", ""]
    if b2:
        lines.append(f"- Closed-book bench v2 (149 items): **{b2['mean']:.3f}** (violations {b2.get('violations', 0) * 100:.1f}%)")
    for lab, v in (("Research mode", g), ("Research mode + answer verifier", gv)):
        if v:
            lines.append(f"- {lab} (594 held-out questions): correctness {v['correctness']:.3f}/5, faithfulness "
                         f"{v['faithfulness']:.3f}/5, hallucination {v['hallucination_rate'] * 100:.1f}%")
    if not (b2 or g):
        lines.append("Pending.")
    lines += ["", "Full tables: https://github.com/murilonerdx/arcana-foundation-model (results/leaderboard.json)."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    lb = json.loads((ROOT / "results/leaderboard.json").read_text(encoding="utf-8"))
    tok = token()
    if not tok and not a.dry_run:
        print("HF: no HF_TOKEN (env or Colab secret) - skipping Hugging Face publish")
        return 0
    from huggingface_hub import HfApi
    api = HfApi(token=tok)
    # org card Space
    org = CARDS / "org-card"
    files = [p for p in org.iterdir() if p.suffix in (".md", ".png")]
    print("org card:", [p.name for p in files])
    if not a.dry_run:
        for p in files:
            api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id=f"{ORG}/README",
                            repo_type="space", commit_message="Update org card (auto)")
    for key, m in lb["models"].items():
        repo = m.get("hf_repo")
        if not repo:
            continue
        rid = f"{ORG}/{repo}"
        src = DRIVE / m.get("adapter", "")
        has_w = (src / "adapter_model.safetensors").exists()
        card_p = CARDS / repo / "README.md"
        card = card_p.read_text(encoding="utf-8") if card_p.exists() else auto_card(key, m, lb)
        print(rid, "| card:", "hand-written" if card_p.exists() else "auto", "| weights:",
              ("upload" if has_w and not a.cards_only else "skip"))
        if a.dry_run:
            continue
        if not has_w and not api.repo_exists(rid):
            continue  # no weights yet and no repo: nothing to publish
        api.create_repo(rid, repo_type="model", private=True, exist_ok=True)
        if not api.model_info(rid).private:
            raise SystemExit(f"{rid} is not private - aborting")
        if has_w and not a.cards_only:
            api.upload_folder(repo_id=rid, folder_path=str(src), allow_patterns=ALLOW,
                              commit_message=f"Upload LoRA adapter ({m.get('adapter')})")
        api.upload_file(path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md", repo_id=rid,
                        commit_message="Update model card (auto)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
