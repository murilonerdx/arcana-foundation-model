# Evaluation report

Benchmark: `benchmarks/arcana_bench_v0.jsonl` — 32 items: enochiano (8), liber_loagaeth (2), hermetismo (4),
alquimia (3), teurgia (2), grimorios (4), cabala (1), golden_dawn (1), hekate (1), metodo (2), geral (4).
Types: knowledge, comparison, uncertainty, trap (fabrication bait), method, general (regression guard).

Scoring (`arcana.evaluate`): keyword-group coverage × no forbidden claim × format. Coarse proxy —
LLM-judge + human review required before claiming improvement. Rubrics were drafted by the curator (Claude)
from general scholarly knowledge and are **pending human review**.

Promotion gate: domain mean +0.05 over base, general drop ≤0.05, violation rate not higher.

| Model | Mean | Violations | Domain | Geral | Date |
|---|---|---|---|---|---|
| Qwen3-8B base (`unsloth/Qwen3-8B-unsloth-bnb-4bit`, greedy, thinking off) — bench v0 | 0.437 | 0.000 | — | 0.917 | 2026-12-24 |
| same answers re-scored — bench v1 | 0.437 | 0.062 (2/32) | — | 0.917 | 2026-12-24 |

Per category (v0/v1 identical scores): alquimia 0.722 · cabala 0.000 · enochiano 0.229 · geral 0.917 · golden_dawn 0.400 ·
grimorios 0.417 · hekate 1.000 · hermetismo 0.396 · liber_loagaeth 0.500 · metodo 0.167 · teurgia 0.167.
Raw answers: Drive `ASTARON_NEXUS/11_EVALUATION/base_Qwen3-8B-unsloth-bnb-4bit_bench_v0.json` and `base_Qwen3-8B_bench_v1.json`.

### Qualitative findings (base model)
- Fluent in Portuguese, general items fine (geral 0.917) — regression guard has headroom to detect damage.
- Domain knowledge weak, with confident hallucinations that v0 **did not catch**:
  "Edmund Kelley" (correct: Edward Kelley); Liber Loagaeth "developed by Aleister Crowley in the early 20th century"
  (it is a Dee/Kelley 1580s text). These motivated **bench v1**: per-item + global forbidden phrases, markdown stripped
  before matching, `evaluate.rescore()` to re-score saved answers without regenerating.
- Training target: enochiano/cabala/metodo/teurgia lowest. Gate compares against **v1** from now on.
- Keyword scoring is still a coarse proxy; numbers above are not a quality claim.

TODO: add document-grounded items drawn from the **test split** documents (RAG retrieval recall@k, citation correctness).
