"""Update the dataset cards of the private ARCANA HF repos. CPU only; run on Colab, where the token lives.

Writes only README.md (the card) of each repo. Asserts privacy before every upload, per CLAUDE.md: no public
dataset, no full texts, no personal names from the source material. The cards describe what the repo holds and how
to read it, never the content of protected works.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

ARTIFACTS = "arcana-foundation/arcana-eval-artifacts"

CARD = """---
license: other
license_name: arcana-private
viewer: false
tags: [arcana, evaluation, private]
---

# ARCANA evaluation artifacts (private)

Per-item evaluation outputs, judge verdicts and run reports for ARCANA. **Private, all rights reserved.** No
corpus text, no protected works and no personal names from the source material are stored here. Code and the
written reports live in the GitHub repository; this repo holds only what the runs produce.

Last update: 2026-12-28.

## Layout

| Path | What it holds |
|---|---|
| `11_EVALUATION/E0`, `E1` | the E0 ruler and the E1 adapter rounds: answers, judge verdicts, scores |
| `11_EVALUATION/P0/paraprobe` | paraphrase probe (memorisation vs knowledge) |
| `11_EVALUATION/P0/bv3` | bench v3 **drafts** (1,000 test, 300 dev) written by the Mistral teacher — unreviewed |
| `11_EVALUATION/P0/judgecheck` | length-matched re-judge, perturbations, second-family judge, leak review sheet |
| `11_EVALUATION/P0/neutral` | neutral-prompt and Qwen3-14B size-ceiling eval: 6 generations x 1,483 items, judge and content labels, `neutral_report.json` |
| `12_RELEASE/v0` | ARCANA-14B v0 release checks: answers, safety labels, regurgitation statistics, `release_v0_report.json` |
| `17_LOGS/` | run logs, synced every 30 s while a job runs |

## Reading the numbers

The gate ruler is **bench v2** (149 items). Bench v3 is a draft: unreviewed, written and judged by the same model
family, decontamination unresolved — exploratory only. Every reported difference carries a 95% CI from a
document-clustered paired bootstrap (10k, seed 42). Answer length, hallucination rate and sample size are reported
next to every score.

## State of the work (2026-12-28)

- **E1 (LoRA r128 on Qwen3-8B): rejected.** It inserts Enochian attribution into answers about other traditions —
  51.8% of eligible items vs 0.6% for the base, with the prompt cue removed.
- **The registered eval system prompt was a confound**: it named "magia enoquiana", which alone drove most of the
  base model's Enochian mentions. A neutral variant is used for every comparison since.
- **Untrained Qwen3-14B scores above both** the 8B base and E1 on bench v2, so the base model, not our adapter, is
  the strongest thing we have.
- **ARCANA-14B v0 (untrained base + neutral prompt) is blocked for serving**: safety fails without the system
  prompt, and the base model reproduces long formulaic passages from catalogued works. Both are properties of the
  base model.

`12_RELEASE/v0` therefore documents a **failed** release attempt. Nothing in this repo is a promoted model.

## Regurgitation data

The regurgitation stage stores only document id, attack type and overlap length. Verbatim continuations stay in
memory during the run and are never written to disk or uploaded.
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=ARTIFACTS)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    api = HfApi()
    info = api.repo_info(a.repo, repo_type="dataset")
    assert info.private, f"{a.repo} must stay private"
    p = Path("/tmp/arcana_card_README.md")
    p.write_text(CARD, encoding="utf-8")
    if a.dry_run:
        print(f"HF_CARD dry-run {a.repo} chars={len(CARD)}")
        return 0
    api.upload_file(path_or_fileobj=str(p), path_in_repo="README.md", repo_id=a.repo, repo_type="dataset",
                    commit_message="docs: update card - P0 audit, E1 rejected, v0 release blocked")
    assert api.repo_info(a.repo, repo_type="dataset").private, "repo must still be private"
    print(f"HF_CARD updated {a.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
