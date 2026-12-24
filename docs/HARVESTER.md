# Web harvester (`arcana.harvest`)

Automated, looping, polite collection of esoteric sources from free/no-key sites, with provenance and rights
recorded per document. It **never trains**: it produces archived pages, a catalog, a RAG queue and — when
enough train-eligible material accumulates — an immutable dataset `web_vN` plus a `READY_FOR_TRAINING.json`
flag. Training stays batched and gated by `benchmarks/arcana_bench_v0.jsonl` + `arcana.evaluate.compare`.

## Commands

```
python -m arcana.harvest run    --topics 3 --max-pages 20          # one budgeted run
python -m arcana.harvest loop   --interval 3600 --topics 3 --max-pages 20 [--iterations N]
python -m arcana.harvest status                                    # frontier, URLs, licenses, topics, runs
python -m arcana.harvest add-topic "Liber Juratus" --query "Sworn Book of Honorius"
python -m arcana.harvest relicense copyrighted_unknown --source sacred_texts --basis "why"   # rights review
python -m arcana.harvest crawl [--only crawl_esotericarchives] --max-pages 100   # priority sites, deep
python -m arcana.harvest withdraw <doc_ids> --reason "why"         # drop wrongly accepted (not uploaded)
python -m arcana.harvest export                                    # export/<source>/<doc_id>.md + .meta.json
python -m arcana.harvest upload                                    # retry Drive upload of pending files
python -m arcana.harvest dataset [--force]                         # cut web_vN now
python -m arcana.harvest rag                                       # BM25 index of harvested text (data/harvest/rag)
```
Common flags: `--dir` (default `data/harvest`), `--sources wikipedia,archive,...`, `--upload rclone|drive_dir|none`,
`--drive-dir` (Colab mounted Drive), `--no-playwright`, `--max-fetches`, `--max-seconds`, `--min-delay`.
Set `PYTHONPATH=src`. Windows runner: `tools/harvest_loop.ps1`. Colab: `notebooks/03_web_harvester.ipynb`
(no GPU; copies to the mounted Drive instead of rclone).

## The four agents

| Role | Module | Does |
|---|---|---|
| Orchestrator | `orchestrator.py` | Seed frontier (30 topics: Hermeticism, alchemy, theurgy, grimoires, Goetia, Qabalah, Golden Dawn, Thelema, Enochian/Dee/Kelley/Loagaeth/Aethyrs/Calls/Heptarchia, Hekate, sigils, folk magic, esotericism…). Picks the next **uncovered** topic (`active` first, then `pending` by priority/depth), runs the others, expands the frontier with concept links from accepted pages (lexicon-filtered, ≤4 per page, depth ≤2). Budget per run: accepted pages, HTTP fetches, wall time. SQLite checkpoint after every URL; a lock file prevents two concurrent runs. |
| Search | `sources.py` | Adapters with `search()` + `fetch()`. Wikipedia/Wikisource (search via `api.wikimedia.org`, content via `/wiki/` pages), Internet Archive advanced search (texts; lending-library collections excluded) + `_djvu.txt`, Project Gutenberg (official `pg_catalog.csv`, cached 7 days), curated site indexes: sacred-texts.com, esotericarchives.com, hermetic.com. Landing/TOC pages queue their chapters instead of being archived. |
| Validation | `validate.py` | size → CAPTCHA/login-wall signals (reject, never bypass) → spam/commercial (love-spell scams, prices, phone numbers) → language (`guess_language`) → quality (`quality_score` ≥ 0.5) → topic relevance (head word of the topic name present as a word, e.g. `dee` ≠ `deer`; esoteric lexicon ≥ 2 hits/1000 words and ≥ 4 distinct stems beyond the topic's own words; topic + lexicon score ≥ 0.35) → exact dedupe (SHA-256 of normalized text vs past harvests and corpus catalog) → near-dupe (MinHash of 5-word shingles, ≥ 0.8) → corpus duplicate (normalized title vs `data/inventory/catalog.jsonl`; rejects for book sources, flags for encyclopedia pages) → license class. |
| Implementation / sending | `sink.py` | PDF + text JSONL + catalog line + RAG queue; uploads new files with rclone to `astaron:ASTARON_RAW/02_WEB_HARVEST/{pdf,text}/` (+ `catalog.jsonl`, `rag_queue.jsonl`); cuts `web_vN` when ≥50 new train-eligible docs or ≥2M new chars (~500k tokens). |

## Priority deep crawls (user-designated sources)

`config.PRIORITY_CRAWLS`, run with `crawl`: esotericarchives.com (whole site, `/dee/` first, then
Soyga/Solomon/Agrippa/Trithemius/Abano/Arbatel/Picatrix…), enochian.org (`/pages/`, `/blogs/articles/`),
daemons.com.br (`/anjos/`, `/ritual/`, `/demonios/`). BFS inside scope regexes, depth ≤ 2–3, every fetched
page's in-scope links become candidates. Curated → no topic-relevance or spam filter, and letter tables /
Enochian word lists are kept despite low `quality_score` / unknown language (flagged). Pure index pages are
crawled but not archived. All three are `copyrighted_unknown`: esotericarchives transcriptions, editions and
notes are © Joseph H. Peterson even when the historical text is public domain; the other two are modern sites.

Old printed books / manuscripts: **Wellcome Collection** (catalogue API, only items with the Public Domain Mark;
original scan PDF + OCR text per volume; iiif host Crawl-delay 30 s honored) and **Internet Archive** (items
published ≤ cutoff year: the original scan PDF is kept when ≤150 MB). Gallica answers robots.txt with a
Cloudflare challenge (403) → treated as disallow-all, no bypass. BL/Sloane: not implemented.

## Export for the main pipeline

`data/harvest/export/<source>/<doc_id>.md` (clean text, provenance header) + `<doc_id>.meta.json`
(title, author, year, url, retrieved_at, license, license_basis, language, sha256, pdf_sha256, train_eligible,
rag_only, pdf_drive_path). Written on every save; `export` rebuilds it. Uploaded with the rest.

## Rights

| Class | When | Use |
|---|---|---|
| `public_domain` | Gutenberg (US PD header, copyrighted eBooks excluded); Internet Archive item **published ≤ (current year − 96)** (uploader PD marks alone are not trusted); Wikisource pages with a PD license box; site pages with an explicit public-domain statement and no copyright notice | RAG + training |
| `cc_by_sa` | Wikipedia text (CC BY-SA 4.0); Wikisource without PD box | RAG + training; every record keeps url + license; the attribution list (catalog) must ship with any model trained on it |
| `copyrighted_unknown` | Anything with a ©/copyright notice; sacred-texts.com, esotericarchives.com and hermetic.com by default (sacred-texts also hosts modern authors such as Benjamin Rowe); unverified uploader claims | **RAG only, with citation** — `train_eligible=false`, never enters `web_vN` |

All of it stays private (Drive `ASTARON_RAW`), never in git (`data/` is ignored). `license_basis` records why.

## Outputs (`data/harvest/`)

- `pdf/<doc_id>.pdf` — HTML pages: **Playwright Chromium `page.pdf()`** (print media, A4); plain-text sources
  (Archive OCR text, Gutenberg) and Playwright failures: PyMuPDF `Story` render with a provenance header;
  sources that are PDFs: original bytes. `pdf_method` is in the catalog.
- `text/<doc_id>.jsonl` — one record per ~3000-char page, same schema as `arcana.extract` (+ url, title,
  retrieved_at, license, license_basis, topic, source, train_eligible, `synthetic: false`), so
  `arcana.rag build --extracted data/harvest/text --catalog data/harvest/catalog.jsonl` works directly.
- `catalog.jsonl` — inventory-compatible fields + provenance/rights/scores. `doc_id` = sha256(normalized text)[:16].
- `rag_queue.jsonl`, `harvest_log.jsonl`, `state.sqlite`, `READY_FOR_TRAINING.json`.
- `data/datasets/web_vN/{train,val,test}.jsonl` + `manifest.json` (cumulative, doc-level split with the same salt
  as `cpt_vN`, per-file SHA-256, 13-gram benchmark contamination check — contamination blocks the flag).

## Politeness and identity

Generic UA `ArcanaResearchHarvester/0.1 (+repo URL)` — no personal data. robots.txt checked for every URL with a wildcard-aware matcher (`*`, `$`, longest match — `urllib.robotparser` ignores wildcards)
(and redirect target); 401/403/5xx on robots.txt = disallow all; `Crawl-delay` honored; ≥3 s per host;
429/503 doubles the delay, a second one blocks the host for the run. No cookies, logins, CAPTCHA solving or
proxies. Wikipedia's `/w/api.php` and REST `/api/` are **Disallowed** for generic agents in its robots.txt,
so they are not used (see D-018). Gutenberg's `/ebooks/search` is Disallowed → offline catalog instead.

## Not done yet / known limits

- Relevance is lexical (no embeddings); expect some off-topic Wikisource search hits to be rejected.
- Archive OCR text quality varies; low-quality items are rejected by `quality_score`, not repaired.
- RAG update rebuilds the (small) web index; it is not merged with the corpus index yet.
- No Portuguese Wikipedia adapter enabled by default (`WikimediaAdapter("wikipedia", "pt")` exists).


## Where it runs

Only on Colab, CPU runtime: `notebooks/04_web_harvester.ipynb`. It writes straight into the mounted Drive
(`ASTARON_RAW/02_WEB_HARVEST/`). Only `state.sqlite` is local, and it is copied back after every round.
Nothing runs on the user's PC.

## Image ↔ transcription pairs (`pairs`)

`python -m arcana.harvest pairs --max-pairs N` turns scans that were already rights-classified into
`pairs/<source>/<id>.{jpg,txt,json}` plus `pairs_catalog.jsonl`. These are for a future manuscript-reading
vision model; this command does not train anything. Each JSON records the image license and the text
license separately, the granularity, the source URL and, for OCR sources, the lines with bounding boxes in
saved-image pixels.

| source | image | text | granularity |
|---|---|---|---|
| Wikisource `Page:` (quality ≥ 3) | Commons scan of a PD/free work | human-proofread, CC BY-SA | page |
| Wellcome IIIF (Public Domain Mark) | IIIF image ≤ 2000 px | ALTO machine OCR | line |
| Internet Archive (published ≤ cutoff) | `_jp2.zip` page member | `_djvu.xml` machine OCR, matched by page file name | line |

Not covered yet:
- e-codices, Digital Bodleian and Folger: images only, no aligned transcriptions.
- Dee's own manuscripts (BL Sloane 3188/3189/3191, Cotton App. XLVI): the BL offers no open IIIF.

### Manuscripts: HTR line ground truth (`htr`) and steering (D-022)

- `python -m arcana.harvest htr --datasets catmus_medieval,catmus_modern --max-lines 30000,20000` streams the HF
  datasets (train split only), keeps a stratified sample and writes `pairs/htr_<name>/shard_NNNN.parquet`
  (`pair_id, image bytes, image_ext, text, meta json`) plus `index.jsonl` and `SAMPLE_LOG.json`. One catalog row
  per shard. CC BY 4.0 (cite clerice:hal-04453952 for Medieval); Modern rows carry the flag
  `reused_source_datasets_licenses_not_stated_on_card`.
- Every pair has `year`, `era` (medieval < 1500, 1500-1700, later, unknown), `script`
  (handwritten / print / print_fraktur — Fraktur is a de.wikisource + year < 1850 heuristic, marked in meta).
- Wikisource targets: `WIKISOURCE_TARGETS` in `config.py`; `WIKISOURCE_CAPS` (DNB 20);
  `WIKISOURCE_PRUNE_ONCE` withdraws whole encyclopaedia volumes once.
- `python -m arcana.harvest pairs-report` prints counts by source / era / script / license.
