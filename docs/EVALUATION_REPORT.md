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
| — | no evaluation run yet | | | | |

TODO: add document-grounded items drawn from the **test split** documents (RAG retrieval recall@k, citation correctness).
