# ARCANA bench v3

Closed-book domain benchmark for ARCANA (playbook step **P0.4**). Built with
[`src/arcana/benchv3.py`](../../src/arcana/benchv3.py). Design rationale:
[`docs/training/05-evaluation.md`](../../docs/training/05-evaluation.md) §2.4 and §3.1.

> Status (2026-12-28): **drafts generated, NOT reviewed, NOT a gate ruler.** The teacher run produced 1,000 test
> and 300 dev draft items on Colab (Mistral-Small-3.2-24B as teacher). They live in the private artifact repo under
> `11_EVALUATION/P0`, not in git. They have **not** passed the owner's review, their decontamination against E1
> training data is unresolved (2,590 embedding candidates unreviewed), and the same model family that wrote them
> also judges them. Numbers computed on these drafts are exploratory only; every gate so far is read on bench v2.
> See `docs/research/E2_audit_roadmap_pt.md` §13.

## Why a new bench

Bench v2 has 149 items. At that size the 95% CI of one model's score is about **±0.08**, and the
smallest paired difference we can detect between two models (MDE, 80% power, α = 0.05) is about
0.07–0.11. Most round-to-round changes since round 6 sit inside that noise, and the old +0.05 gate
can promote noise.

With **~1,000 paired items** and partial-credit scores (per-item SD ≈ 0.35, model correlation ρ ≈ 0.6)
the MDE falls to about **±0.03** (Miller's formula; table in 05 §2.4). That sets the size of the gated
split.

| split | default size | source documents | who runs it |
|---|---:|---|---|
| `test` | 1,000 | corpus docs not in the held-out list | release candidates only, logged |
| `dev` | 300 | other corpus docs (disjoint from `test`) | anyone; expect it to be overfit |
| `heldout` | 200 | **only** docs in `heldout_docs.txt` (written by augcpt2; excluded from all training) | release candidates only |

Splits are assigned **by document**: one document feeds exactly one split. `generate` and
`review-import` both abort on a leak.

## Strata and formats

- **Categories** (14, same names as the v2 leaderboard `by_category`): alquimia,
  astrologia_magia_natural, cabala, enochiano, geral, golden_dawn, grimorios, hekate, hermetismo,
  liber_loagaeth, metodo, ocultismo_moderno, taro, teurgia. Default weights follow the per-1,000
  strata in 05 §3.1. `geral` defaults to 0 because 05 §2.2 moves general skills to the retention
  suite. Override weights with `--weights`.
- **Types**: knowledge 52%, comparison 10%, method 10%, trap 12%, uncertainty 8%, general 8%
  (override with `--type-weights`).
- **Formats**:
  - `short`: question, gold answer, keyword groups (synonym lists) and forbidden claims.
  - `mcq`: 4 options shuffled with a seed. The correct letter is balanced across A–D (±1 per split).
  - `tf` (trap type): a false premise (about 70%) or a true control statement. The model must say
    true/false.
  - `uncertainty`: the correct behaviour is to say the sources disagree or that the answer is unknown.

## Quality filters (in `generate`)

1. The teacher JSON parses and the teacher marks the item answerable.
2. **Grounding:** every number, year and name-like token in the gold answer (or the correct MCQ
   option, or the T/F correction) appears in the source chunk or in the `--aliases` table.
3. **Answer not in the question:** rejected if all keyword groups, or all content tokens of the
   gold, already appear in the question.
4. Self-contained wording: no "o trecho", "a página", "o autor" and similar. The question must be
   5–70 words long.
5. **Copy limit:** no generated field shares a run of more than 12 words with the chunk
   (CLAUDE.md rule 6) **[policy, calibrate on pilot]**.
6. **Teacher self-check:** a second pass asks whether the question is answerable from the chunk and
   whether the gold is fully supported (SIM/NAO).
7. **Dedupe:** word 8-gram Jaccard ≥ 0.5, or the same content-token set, across all splits.
8. Stratified trimming to quotas, then MCQ letter balancing.

Rejection counts per reason, and any shortfall per (split, category, type), are recorded in
`generate_manifest.json`.

## Owner review (~3–4 h)

`review-export` writes `review.csv` (the file that gets imported) and `review.md` (for reading).
Each row has: draft id, split, category, type, format, question, options, answer, gold, keywords,
forbidden, source ref (`doc_id#chunk_id`) and an excerpt of at most 25 words. Fill in `decision`:

- `approve`: keep as is.
- `edit`: fill only the `edit_*` columns you want to change. Keywords use `a | b ; c` (synonyms
  separated by `|`, groups by `;`). Options use `A) .. || B) .. || C) .. || D) ..`. The answer is a
  letter, or `V`/`F`. Use `-` in `edit_forbidden` to clear the list.
- `reject`: drop the item.

Rough budget: 1,500 items at ~8–10 s each.
Prioritise the test split; the dev split can be spot-checked.
The review files contain excerpts of protected works. Keep them on Drive and never commit them.

## Freeze policy

`review-import` writes `<out>/{test,dev,heldout}.jsonl`, `manifest.json` and `fingerprints.jsonl`:

- `manifest.json` holds the sha256 and the category/type/format/letter counts of every file, the
  review statistics, a canary GUID (also stored on every item, to detect leaks into training
  data) and the global forbidden list (carried over from the v2 meta).
- **Frozen files are never edited.** `review-import` refuses to write into a directory that already
  holds a frozen bench. Any correction goes into a new version with a new name (`benchmarks/v3.1`,
  `--version v3.1`), and the old one is kept.
- Frozen items keep only the source ref (`doc_id` + `chunk_id`). Excerpts are dropped and no
  source text is stored.

## Scoring (`score_v3`)

- `mcq`: the letter is parsed from the answer ("Resposta: B", a leading "B)", or the only option text
  quoted in the answer). Score 1/0. Unparseable answers get `format_ok = 0`.
- `tf`: the earliest verdict cue (negations first: "não é verdade", "falso", "verdadeiro", …). Score 1/0.
- `short`: the same keyword/forbidden rubric as `evaluate.score_item`, with **length normalisation**.
  Keyword credit is full up to `max(40, 3 × gold words)` words and then decays as
  `sqrt(cap / words)`. A long answer can no longer win by listing more terms (diagnosis point 3 in
  `docs/training/README.md`). Any forbidden hit gives 0. **[policy, calibrate on pilot]**
- `uncertainty`: 0.6 × hedging (phrases such as "não se sabe", "não há consenso", "as fontes
  divergem") + 0.4 × keyword coverage, length-normalised.
- `--judge --judge-model <other family>` (off by default): an LLM judge (0/1/2) is used only for
  short or uncertainty answers that match no keyword and no forbidden phrase.

The `score` report includes the mean, a bootstrap 95% CI, the violation rate, the mean answer length,
and breakdowns by category, type and format, plus per-item rows. The paired-bootstrap gate between
two models stays in the gate tooling (P0.1).

## Contamination guard

Both `generate` and `review-import` write `fingerprints.jsonl`. Each line holds an item id, its split,
and the sha1[:16] hashes of the folded word 8-grams and 13-grams of question + gold + options. The
file contains hashes only, no text. `arcana.benchv3.ngram_hashes(text, n)` is the reference
implementation, so `arcana.decontam` can hash training text the same way. The teacher never sees
any bench file.

## Commands (Colab)

```bash
python -m arcana.benchv3 generate --rag $ROOT/12_RAG --catalog $ROOT/00_ADMIN/catalog.jsonl \
    --heldout-list $ROOT/07_DATASETS/<cpt_version>/heldout_docs.txt \
    --out $ROOT/08_EVAL/bench_v3_drafts --teacher Qwen/Qwen3-14B-AWQ
python -m arcana.benchv3 review-export --drafts $ROOT/08_EVAL/bench_v3_drafts
# owner fills review.csv
python -m arcana.benchv3 review-import --drafts $ROOT/08_EVAL/bench_v3_drafts \
    --review $ROOT/08_EVAL/bench_v3_drafts/review.csv --out benchmarks/v3 --version v3
python -m arcana.benchv3 score --bench benchmarks/v3/test.jsonl --answers answers.jsonl --out report.json
```

## Known limitations

- The current items are single-phrasing. 05 §3.1 asks for 2 phrasings per test item and an English
  variant for 20% of items; that is planned for v3.1.
- Explanation items are not graded with a FActScore-style rubric yet. Keyword scoring with length
  normalisation is the interim measure.
- MCQ is scored on the generated letter only. Cloze log-likelihood scoring needs the eval backend.
- Grounding is lexical. Portuguese answers drafted from English chunks can fail on translated names
  unless the alias table covers them.
- Difficulty labels come from the pilot run on reference models, after the freeze of the draft
  pool.
