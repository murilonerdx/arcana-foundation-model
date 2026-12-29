# ENO-8D v1 — Enochian 8-dimension benchmark (spec)

Decision: `results/decisions.jsonl` line 28 (2026-12-29T04:56:54Z). Owner directive (ASTARON, 2026-12-29):
Enochian only; evaluation must not be sentence completion alone; no invented items; held-out from training.
This spec is fixed **before any item or model output exists**. Changes need a new director decision.

## Role (amended by decision line 29, 2026-12-29T05:03:09Z, before any item exists)

ENO-8D is the **primary gate**. ENO-CLOZE v2 is retired as a gate (64 / 57 valid test items < 200,
line 27 rule) and is reported only as a diagnostic with CI; it never gates or selects.

- **G1-K:** Part K accuracy gain ≥ +0.10 **and** doc-clustered paired-bootstrap 95% CI lower bound > 0
  (10,000 resamples, clustered by source doc).
- **G5:** Part R accuracy change, 95% CI lower bound > −0.05.
- G2, G3, G4, the pre-declared epoch-2 arm and the 2.0 A100-h hard stop: unchanged from line 25.
- Headroom: if untrained Qwen3-4B scores > 0.70 on test Part K, the run cannot be promoted.
- The claim "real improvement, not memorisation" to the owner needs G1-K **and** G5.

Superseded text (line 28, kept for the record): ENO-8D beside the cloze, G5 on Parts K and R, claim via G1b.

## Sources

- Enochian documents **not** in build A training: the C-x held-out docs and other excluded docs.
- Each source doc needs a blind C-a label: domain = yes, confidence = high, tradition = enochiano / liber_loagaeth.
- Bench v3 drafts are not reused.
- Never read: `mapa_murilo.json`, `diario_rituais.jsonl` (personal files).

## Lexicon

Owner's curated pack `entidades.json` (229 attested entities; sources in `FONTES.md`) and its aliases.
Used only to anchor gold answers to real Enochian entities; it never supplies a gold answer by itself.

## Parts and dimensions

| Part | Prompt | Dimensions |
|------|--------|-----------|
| K (closed book) | no passage | 1 comprehension, 2 terminology, 5 structure recognition, 7 grounded answer |
| R (reading) | passage(s) given | 3 document interpretation, 4 source comparison, 6 contradiction identification, 8 uncertainty / absence of evidence |

Part K gold: a verbatim span of a cited held-out passage **and** a lexicon entity/alias, which also occurs in
≥ 2 build A training chunks from ≥ 2 documents (a CPT gain is possible; the item measures absorption).

Part R:
- comparison: two held-out passages on the same lexicon entity;
- contradiction: passage pair with differing statements; gold = verbatim spans from each;
- absence: question about a lexicon entity whose answer is mechanically absent from the passage;
  gold = "not stated in the source".

## Format and scoring

- 4-option multiple choice (distractors of the same lexicon type) or short extractive answer.
- Deterministic scoring: option letter, or normalised exact match on the span.
- Absence items: abstention strings fixed here, before any model output:
  `não consta na fonte`, `nao consta na fonte`, `not stated in the source`, `the source does not say`,
  `a fonte não diz`, `não há informação no trecho`.
- No LLM judge in the score.

## Construction (asserted by code)

1. An LLM (project agent, CPU) may draft question wording **only** from the cited passage.
2. Every gold span is a substring of the cited passage (absence items: asserted absent).
3. The source doc is not in training; decontamination vs build A passes (8-gram + LCS + e5, rule 7).
4. No model output is ever used to select or drop items (no adversarial filtering).

## Validity, size, headroom

- Pilot: 40 items (5 per dimension) → blind auditor; > 4/40 invalid → spec revised once before scaling.
- Test: blind review of 60 items stratified over the 8 dimensions; ≤ 6 invalid → as is; > 6 → full review, keep valid.
- Size: test ≥ 200 valid per part and ≥ 25 valid per dimension; dev ≥ 100 per part.
  A dimension under 25 valid is reported **insufficient** — never padded or synthesised, no claim made.
- Headroom: untrained Qwen3-4B test Part K accuracy ≤ 0.70, else Part K is reported but not gated.
- Report CI, answer length and abstention rate next to every score.
