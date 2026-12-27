# ARCANA Training Playbook

This is the operating manual for training ARCANA. It turns nine research reports
(`00`–`08` in this folder) into one set of rules and one plan. Every claim in the
reports cites a primary source that was read; numbers below that are our own
starting values are marked **[policy]** and must be calibrated by measurement.

| # | Report | Question it answers |
|---|--------|---------------------|
| 00 | [audit](00-audit.md) | What did rounds 1–9 actually do, and why did they plateau? |
| 01 | [data](01-data.md) | How do we clean, dedupe, version and decontaminate the corpus? |
| 02 | [continued pretraining](02-continued-pretraining.md) | How does a model really store retrievable knowledge? |
| 03 | [SFT](03-sft.md) | Why did every SFT lower the score, and how to do it right? |
| 04 | [preference & RL](04-preference-rl.md) | When are DPO / GRPO worth it, with which rewards? |
| 05 | [evaluation](05-evaluation.md) | How big must the bench be, and how do we gate releases? |
| 06 | [infra](06-infra.md) | Run configs, preflight, budget, checkpoints on Colab |
| 07 | [synthetic data](07-synthetic-data.md) | Teacher generation without hallucination or copying |
| 08 | [release & safety](08-release-safety.md) | Merge, quantize, regurgitation test, safety set, licences |

## 1. What we learned (the diagnosis)

1. **Our ruler is too short.** Bench v2 has 149 items: 95% CI ≈ ±0.08 per model,
   minimum detectable paired difference ≈ 0.07–0.11. Most round-to-round changes
   since round 6 are inside the noise. ARCANA-L CPT v1 (0.666) is statistically
   indistinguishable from untrained Llama (0.659). The +0.05 gate can promote noise.
2. **Unequal comparison.** The same model scored 0.659 via Unsloth and 0.618 via
   vLLM; ARCANA was benched on one backend, market models on the other.
3. **The keyword scorer rewards length.** SFT taught short answers, so part of the
   "SFT damage" is a scoring artifact. Answer length was never reported.
4. **CPT plateaued because each fact was written once.** Physics of LMs 3.1: one
   wording ⇒ ~10% QA accuracy; 5 varied rewrites ⇒ ~97%. Q&A mixed *into*
   pretraining beats CPT-then-SFT (PIT: 39.4 vs 30.3 EM). EntiGraph on an 8B:
   closed-book 39.5% ⇒ 56.2% with entity-relation synthetic text.
5. **SFT taught facts the model did not know** (Gekhman 2024: this raises
   hallucination), kept training the CPT adapter (overwriting it), used a teacher
   (0.650) weaker than the student (0.666), and was 40–70% retrieval data.
6. **Corpus imbalance:** 689 Enochian documents vs 36 on theurgy.
7. **Ops gaps:** checkpoints only on the VM disk (lost on disconnect), budgets
   15–27% optimistic (chars/3.6 vs measured 2.84–3.08 chars/token), no tracker, one
   seed, unpinned dependencies, contamination check only ever run on `cpt_v2` and
   too coarse (13-gram) to see paraphrased leaks.

## 2. The rules (summary — full list in `/CLAUDE.md`)

- **Measure before you train.** No round launches without: a run YAML, a passing
  preflight, a budget estimate in GPU-hours and compute units, and a gate written
  *before* training.
- **Facts go in CPT; style goes in SFT.** SFT only on what the model already knows
  (SliCK filter), in a fresh LoRA on top of the merged CPT weights.
- **Every fact in many wordings.** 5–10 renderings per fact, including reverse
  statements and Q&A, inside CPT.
- **One ruler for everyone.** Same backend (vLLM), same prompts, same sampling,
  per-item results saved, paired-bootstrap CIs, answer length reported.
- **Decontaminate every dataset** against every eval set (8-gram + LCS + embedding
  similarity + generator never sees bench files).
- **Checkpoints go to a private HF repo**, never only to VM disk or Drive.
- **Nothing protected is ever published**; datasets and adapters stay private.

## 3. The pipeline (stage gates)

```
corpus ─► clean/dedupe ─► license_class ─► decontam ─► versioned private dataset
                                                              │
teacher (14B) ─► 7 task templates ─► grounding filter ─► copy limits ─► synthetic set
                                                              │
                         CPT (LoRA r128–256, α=2r, + embed/lm_head, WSD, 2–3 ep)
                                                              │  gate G-CPT
                         merge into bf16 base ─► SFT (fresh LoRA r16–32, SliCK)
                                                              │  gate G-SFT
                         optional: rejection-sampling SFT ─► DPO (factuality) ─► GRPO (tools)
                                                              │  gate G-RL
                         merge ─► FP8 / AWQ ─► regurgitation + safety + tool evals ─► release
```

Each arrow with a gate needs: domain gain with CI lower bound > 0 (or no drop for
SFT/RL), no tradition down > 0.10, tool-call validity ≥ 99%, PT-BR ≥ 98%, refusal
set passing, over-refusal ≤ 5%. Details in `05` §release gates and `03` §gates.

## 4. Plan from here (ordered by value per compute unit)

| Step | What | Where | Cost |
|------|------|-------|------|
| P0.1 | Paired bootstrap CIs on existing v2 per-item files; report answer length | Colab CPU | ~0 |
| P0.2 | Re-bench ARCANA and market models on **one** backend (vLLM) | Colab GPU | ~1 h |
| P0.3 | Decontamination run on `cpt_k1` / `sft_v4` vs bench v2 (new 4-check method) | Colab CPU | ~0 |
| P0.4 | Build bench v3: 1,000 test + 300 dev + 200 held-out-books, mixed formats | Colab + owner review | teacher ~1 h + owner 3–4 h |
| P1   | Infra: run YAML, `arcana.preflight`, `arcana.budget`, HF checkpoint callback, compute ledger, trackio | code (CI) | 0 |
| P2   | Round 9 (already built) measured under the new ruler — the baseline for the new recipe | Colab A100 | ~3–5 h |
| P3   | Probe micro-corpus ablations (paraphrase count, Q&A mixing, reverse text, LR×α, rank) at 20–40 min/arm | Colab A100 | ~4 h |
| P4   | Round 10: full recipe from `02` + `07` (`cpt_k2`), then SliCK SFT on merged weights | Colab A100 | estimate by `arcana.budget` |
| P5   | Only if a task family shows pass@8 − pass@1 ≥ 15 pts: DPO / GRPO with tool rewards | Colab A100 | 3–7 h each |
| P6   | 14B / larger base only after the recipe is proven on 8B | Colab A100/H100 | estimate first |

Stop rule: if P2 + P3 show no gain whose CI excludes zero, we stop training spend and
ship the best existing model; the product (tools + RAG) does not depend on it.

## 5. Open decisions for the owner

- **Llama line naming:** Llama 3.1 licence requires a "Llama" prefix and a "Built with
  Llama" notice for any model made available. Recommendation: serve only the Qwen line
  (Apache-2.0). Alternative: rename to `Llama-ARCANA-8B`.
- **Adapter licence field:** `MODEL_REGISTRY.md` says MIT for adapters trained on
  protected books. Recommendation: `license: other` / private-internal. (Not legal advice.)
- **Bench v3 human review:** ~3–4 h of owner time to approve gold answers.
- **Held-out books:** choose ~5% of sources to exclude from all training, permanently.
