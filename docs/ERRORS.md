# Errors & issues log

| Date | Where | Issue | Action |
|---|---|---|---|
| 2026-12-24 | inventory (local) | MuPDF `FT_New_Memory_Face(...TimesNewRomanPSMT): broken table` on some PDFs | Font warning only; page text still extracted. Monitor files with `errors` in catalog |
| 2026-12-24 | local disk | D: has ~73 GB free (97% used) | Do not save rendered page images locally; OCR images only on Colab/Drive with `--save-images` |
| 2026-12-24 | rag build | First version indexed private docs | Fixed: build filters `private` (unknown docs treated as private) |
| 2026-12-24 | environment | Tesseract binary not installed locally | Not needed locally; install via apt on Colab if comparison wanted |
| 2026-12-24 | Colab nb 00 | First `drive.mount` → `ValueError: mount failed` (multiple Google accounts in browser) | Re-ran cell after user approval; mounted OK |
| 2026-12-24 | Colab nb 00 | `!python -m arcana.envcheck` → `No module named 'arcana'` (subprocess ignores sys.path) | Fixed in commit 11b0dd4: setup exports PYTHONPATH and ROOT |
| 2026-12-24 | Drive | Astaron account Drive = 15 GB (13 GB free) | Plan storage: corpus 7.8 GB + private HF repo for large artifacts |
| 2026-12-24 | harvest / robots | `en.wikipedia.org/robots.txt` Disallows `/w/api.php` and `/api/rest_v1/` for `*` | Not used; search via `api.wikimedia.org` core REST, content via allowed `/wiki/` pages (D-011) |
| 2026-12-24 | harvest / gutenberg | `gutendex.com` → `ReadTimeout` (40 s and 90 s) | Replaced by official `pg_catalog.csv` (21 MB, cached 7 days, robots-allowed) |
| 2026-12-24 | harvest / sacred-texts | Site redesigned: `/eso/index.htm` redirects to `/categories/...`, books at `/book/<slug>/<chapter>`, promo blocks ("Buy USB Drive $127", "Advertisement") inside content | Boilerplate line filter; TOC/landing pages queue chapters instead of being archived |
| 2026-12-24 | harvest / esotericarchives | Index links to PDFs; bytes were decoded as text | PDF responses: text via PyMuPDF, original bytes archived as the PDF |
| 2026-12-24 | harvest / hermetic.com | `robots.txt` answers 403 | Treated as disallow-all (adapter yields nothing) |
| 2026-12-24 | harvest / archive.org | Recent uploads carry a Public Domain Mark (e.g. a 2026 "grimoire" edition) | Uploader PD claims not trusted: PD only by publication year (D-012) |
| 2026-12-24 | harvest / CLI | `UnicodeEncodeError: 'charmap'` printing titles on Windows console | CLI reconfigures stdout to UTF-8 |
| 2026-12-24 | harvest / first real run | Relevance too lenient for person topics: accepted "John Dee Holeman" (blues musician), "Dee" surname page, a sacred-texts category listing; web_v1 cut at 300k chars with that noise | Run discarded (not uploaded, web_v1 never used); added ≥4 distinct lexicon stems rule, namespace filter (Author:/Index:…), listing-page TOC detection, thresholds 50 docs / 2M chars; harvest re-run |
| 2026-12-24 | harvest / upload (agent sandbox only) | rclone spawned from Python could not see `%APPDATA%\rclone\rclone.conf` (`didn't find section in config file ("astaron")`) | Sandbox hides the credentials file from Python; upload done with rclone from the shell; `python -m arcana.harvest upload` works in a normal user shell |
| 2026-12-24 | harvest / second run | Still accepted "John Barleycorn" (Gutenberg) and a family genealogy (Archive) for topic John Dee: 3-letter topic words were dropped (`dee`) and stems matched inside words (`deer`); long books collect stray lexicon words; TOC children queued after the topic was closed | Run discarded again (not uploaded); head-word word-boundary check, lexicon density ≥ 2/1000 words, TOC children processed in the same run; SQLite WAL + batched writes (commits took 0.25–1.4 s each on the busy D: disk) |
| 2026-12-24 | harvest / robots | `urllib.robotparser` ignores wildcards: `Disallow: /private/*` (esotericarchives) would have allowed `/private/x` | Own RFC 9309 matcher with `*`/`$`, longest match, Allow wins ties |
| 2026-12-24 | harvest / decoding | Pages served `text/html` without charset (esotericarchives, ISO-8859-1) were decoded as UTF-8 with U+FFFD → `quality_score` 0.0 (True & Faithful Relation rejected), 19 saved texts with replacement chars | Header charset → `<meta charset>` → strict UTF-8 → cp1252; the 19 docs withdrawn and re-fetched |
| 2026-12-24 | harvest / priority crawl | Liber Loagaeth (letter grids) rejected `low_quality:0.2`, Enochian dictionary `language:unk`, Book of Soyga PDF `too_long` | Priority sources keep them (flagged), 4× text limit |
| 2026-12-24 | harvest / priority crawl | Registering a crawl searched every adapter with the crawl label (Wikipedia/sacred-texts junk, an "ISTA USB Flash Drive" product page accepted) | Crawl topics use only their crawl adapter; junk candidates rejected, product page withdrawn; spam patterns extended |
| 2026-12-24 | harvest / gallica | `gallica.bnf.fr/robots.txt` → 403 Cloudflare "Just a moment..." challenge | Treated as disallow-all; no bypass. Not harvested |
