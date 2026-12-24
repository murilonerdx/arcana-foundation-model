"""ARCANA web harvester — looping, polite, provenance-preserving collection of esoteric sources.

Four roles (see docs/HARVESTER.md):
    Orchestrator      (orchestrator.py)  topic frontier, coverage, budget, checkpointed state
    SearchAgent       (sources.py)       pluggable free/no-key source adapters -> candidate URLs
    ValidationAgent   (validate.py)      robots, dedupe, language, quality, relevance, license, spam
    ImplementationAgent (sink.py)        PDF + text JSONL + catalog + Drive upload + RAG queue + web_vN

    python -m arcana.harvest run --topics 3 --max-pages 20
    python -m arcana.harvest status
    python -m arcana.harvest loop --interval 3600

The harvester NEVER trains. It only emits immutable dataset versions and a ready-for-training flag;
training stays batched and gated by benchmarks/arcana_bench_v0.jsonl + arcana.evaluate.compare.
"""
