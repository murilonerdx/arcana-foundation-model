# Dataset registry

All datasets live in Drive `ASTARON_NEXUS/07_DATASETS/<version>/` with `manifest.json`
(params, transformations, stats, per-split SHA-256, doc→split map). Versions are immutable.

| Version | Type | Source | Split | Size | Status |
|---|---|---|---|---|---|
| cpt_v1 | continued pretraining | extracted pages, quality≥0.6, non-private | doc-level 94/3/3 | — | not built |
| sft_v1 | grounded QA (synthetic, local Ollama) | RAG chunks from cpt_v1 train docs only | train | — | not built |
| arcana_bench_v0 | evaluation (held out) | written by curator, needs human review | test only | 32 items | created |
| web_vN | continued pretraining (web) | `arcana.harvest` docs with license public_domain/cc_by_sa only (copyrighted_unknown = RAG only) | doc-level 94/3/3 (same salt) | — | cut automatically when ≥50 new docs or ≥2M new chars; not built yet |
