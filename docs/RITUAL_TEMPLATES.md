# Ritual templates from the owner's own ritual examples (plan + code)

The owner allowed (2026-12-25) **one** sub-folder of the private `Astral/` folder, `Astral/Rituais`, to be used as
reference for ritual **structure**, on the condition that **no person's name is kept**. Everything else under
`Astral/` (readings of real people) stays excluded everywhere. This complements `docs/RITUAL_BUILDER.md`: books
give the *content* of the rites with page citations; these examples show how the owner actually *lays out* a working
(order of steps, preparation, safeguards, closing), which is the format the composer mode should produce.

## What is in the folder (counts only)
26 files: 8 markdown, 12 PDF, 4 PNG, 2 SVG (18 at the top level, 8 in one sub-folder). Looking only at the
structure (headings and list shapes, names masked) the documents fall into four kinds:
- **rituals**: numbered sequence `0 … 14` (banishing → candle/ring → incense/lamen → prayer → consecration →
  evocation of names → guardian angel → quieting → Calls → hierarchy vibration → petition → thanks → licence →
  banishing), or an evocation `0 … 10` (preparation → invocation of the Creator → conjurations → reception →
  proof/discernment → gratitude → closing);
- **practices**: "before you start / the practice (numbered) / cautions" (e.g. a guided Aethyr vision with a
  diagram);
- **petition plans**: ordered "fronts" of questions to put to an entity, with a dream/vision variant;
- **research notes**: not rituals; skipped.
They also hold **personal material** that must not survive: chart-based reminders and safeguards derived from a
person's natal/Vedic chart (houses, nodes, nakshatra), and petitions in the practitioner's own words.

## Template schema (`data/ritual_templates/templates.jsonl`, private)
One record per ritual / practice / petition plan / diagram, fields aligned with `RITUAL_BUILDER.md`:

| field | content |
|---|---|
| `template_id`, `source.sha256_16`, `source.ext` | identity by content hash; **no file name, no path** |
| `doc_type` | `ritual` / `practice` / `petition_plan` / `diagram` |
| `tradition` | enochian, golden_dawn, solomonic, theurgy (keyword evidence) |
| `title_pattern` | the title after name scrubbing |
| `sections[]` | `order`, scrubbed `heading`, `field` (preparation, opening, implements, invocations, main_operation, warnings, closing, license_to_depart, timing, notes), scrubbed `steps[]` |
| `field_order` | the sequence of fields: the structural signal the builder learns |
| `implements`, `timing`, `signs_and_gestures` | lexicon hits (candle, ring, lamen, cup...; weekday, moon phase, minutes; RPM/LBRP, pentagram, Sign of Silence, vibration...) |
| `calls_referenced`, `aethyrs_referenced` | "chamada 1", "keys 7 to 9", Aethyr names |
| `dropped_personal_items` | how many personal lines/sections were removed |
| `license`=`private_ritual_template`, `public`=false, `review_status`=pending | release guards |

Petition sections keep their place in the order but their text becomes
`[PETITION: the practitioner's own wording, removed]`. Diagrams (PNG) are kept as hash-only entries; SVG labels are
read as text and scrubbed.

## Name scrubbing (`arcana.ritual_templates.Scrubber`)
1. **Known names** (always replaced by `[PERSON_n]`): tokens of the names of the private person folders and
   readings that sit next to the ritual folder, read at run time and kept only in memory, plus the owner's
   `data/ritual_templates/extra_names.txt`. Matching is case- and accent-insensitive.
2. Emails, phone numbers and dates → `[EMAIL]`, `[PHONE]`, `[DATE]`.
3. **Possible names**: capitalized words/sequences that are not in the allow list (divine, angelic, planetary,
   weekday, element and common Portuguese words, plus the owner's `allow_names.txt`) → `[NAME?_n]`.
   Over-scrubbing is the safe side: a spirit name written in Title case may be masked until the owner allows it
   (Enochian names are mostly written in capitals and are kept).
4. **Personal lines/sections dropped** before scrubbing: anything that mentions a chart ("teu/meu/seu mapa",
   "casa N", nodes, nakshatra, ascendant, birth data, contact data).
5. **Leak check**: the serialized template is searched again for every known name; if one is left the builder
   stops with an error instead of writing it.
6. **Review list** `data/ritual_templates/review_names.jsonl`: every replaced or suspected name with ±40 chars of
   context and `decision: pending`. The owner confirms or moves words to `allow_names.txt` / `extra_names.txt`, and
   the build is re-run. This file contains names and never leaves `data/`.

## Keeping templates out of git and out of any public dataset
- Output only under `data/ritual_templates/` (gitignored); the builder **refuses** any output path that git does
  not ignore.
- Templates carry no file names or paths, only a content-hash prefix.
- The catalog keeps `private=True` for the folder, so `tools/stage_upload.py` never stages it to Drive and no
  default run sees it. Use is opt-in per command with `--allow-ritual-templates` (`extract`, `datasets cpt`,
  `rag build`, `sftgen`); `datasets`/`rag` then admit only pages marked `names_scrubbed`, tagged
  `license=private_ritual_template`, so any release filter drops them by `license`.
- Single gate in code: `taxonomy.excluded(rel_path, catalog_private, allow_ritual_templates)`; test:
  `tests/test_privacy_ritual_templates.py` (synthetic paths only).

## How they are used (round 7-8, with `RITUAL_BUILDER.md`)
1. Build: `python -m arcana.ritual_templates build --root <collection> --out data/ritual_templates` (pure text
   parsing; no OCR, no model). Owner reviews `review_names.jsonl`, re-run until no pending names.
2. **Format target** for composer mode and ritual SFT: the field order, the "safeguards / proof of the spirit" and
   "after each evocation: journal + one act of service" sections become required parts of the output format.
3. **Benchmark checklists**: each ritual template gives a step list and order for `ritual_bench_v1` items of the
   same tradition (the bench content itself is still checked against the books).
4. Never as a *source* of a ritual's content: the composer cites books; templates only shape the layout.

Status: code and plan committed; the build has **not** been run on the private folder yet (owner to run it, or
approve running it, then review the names list).
