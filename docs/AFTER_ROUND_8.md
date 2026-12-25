# After round 8: master model, specialist adapters, astrology engine (plan)

Owner decision (2026-12-25). Status: **planned, nothing here has run yet.** Every claim of quality below is a target
to be measured, not a result.

## 0. The structure

```
Qwen3-8B
  └─ ARCANA-8B  (master: CPT + SFT rounds 6-8, then LoRA merged into the weights = our own standalone model)
        ├─ arcana-ritual-enochian   (LoRA)  Heptarchia, Great Table, Calls, Aethyrs, Loagaeth
        ├─ arcana-ritual-goetia     (LoRA)  Goetia / Lemegeton, Solomonic evocation
        ├─ arcana-ritual-angelic    (LoRA)  72 Shem ha-Mephorash angels, Olympic spirits, planetary angels
        ├─ arcana-astrology         (LoRA + calculation tools)  tropical/traditional and Vedic (Jyotish)
        └─ (later) tarot, Hermetic/alchemy, Qabalah/Golden Dawn, theurgy/Hekate
  then: ARCANA-14B, same recipe, only when all of the above is ready
```

- **Master (ARCANA-8B):** knows a bit of everything: answers any occult question, explains ceremonial signs, builds
  rituals with sources (`docs/RITUAL_BUILDER.md`). It is always the fallback.
- **Specialists:** small adapters loaded on top of the merged master for depth and exactness in one area. They
  never replace the master's general knowledge; each is checked for regressions on the general bench.
- **Router:** a light classifier (keywords + the master itself) picks the adapter per question; vLLM serves the
  master plus several LoRAs at once (`--enable-lora`), so switching costs nothing.

## 1. Step A: merge the master (end of round 8)
1. Pick the best round-8 adapter by the serving rule (lowest hallucination with correctness >= 3.5, no bench drop).
2. Merge into Qwen3-8B (bf16) -> `arcana-foundation/ARCANA-8B`; quantize GGUF Q4_K_M/Q5_K_M/Q8_0 and AWQ 4-bit.
3. Re-run bench v2, grounded and market comparison on the merged and quantized builds; publish only if within
   noise of the adapter version. Merged weights stay private until the owner authorizes public.

## 2. Step B: ritual specialists (Enochian, Goetia, Shem angels / Olympic spirits)
Data per specialist (built on Colab with the 14B teacher, every item tied to source pages):
- structured rites from `ritual_v1` (schema in `docs/RITUAL_BUILDER.md`) for that tradition;
- reference tables as exact lookups, never regenerated: Enochian Calls and tablet names; the 72 Goetic spirits
  (rank, legions, seal, office as each source gives them); the 72 Shem angels (name, psalm verse, degrees,
  attributes); Olympic spirits (planet, provinces, character); planetary hours and days;
- question families: build the rite, set up the table/altar, explain the sign/step, compare sources, abstain,
  false premise (invented spirits, wrong numbers);
- anonymized structure templates from the owner's own ritual notes (`Astral/Rituais` only, no personal names).
Training: QLoRA/LoRA r32-64 on the merged master, 1-3 epochs, mixed with ~20% general data to avoid forgetting.
Gates: ritual bench (step recall, order, invented-step rate) + the tradition's bench v2 items + general bench no drop.

## 3. Step C: astrology specialist with exact calculation
**Principle: the model never computes positions in its head.** An LLM cannot reliably do ephemeris arithmetic;
"charts without errors" comes from a deterministic engine, and the model interprets.

**Engine (`src/arcana/astro/`, Python, runs on CPU):**
- Swiss Ephemeris (`pyswisseph`, AGPL — keep it a separate service/tool or check the licence before bundling)
  or Skyfield + JPL DE440 (permissive) for planetary positions; tested against published reference charts.
- Inputs: date, time, place -> geocoding + historical time zone (tz database) -> UT.
- Tropical / traditional: houses (Placidus, Whole Sign, Regiomontanus, Porphyry...), aspects with orbs,
  essential dignities (domicile, exaltation, triplicity, term, face), sect, lots (Fortune, Spirit), profections,
  solar return, planetary day/hour (also used by the ritual builder for timing).
- Vedic (Jyotish): sidereal zodiac with ayanamsa (Lahiri default, others selectable), nakshatras and padas,
  Whole Sign bhavas, vargas (D9 navamsa, D10...), Vimshottari dasha periods, yogas by explicit rules.
- Output: a JSON chart + a rendered wheel (SVG) for tropical and North/South Indian chart styles.

**Model side:**
- SFT with tool calling: the model asks the engine (`compute_chart`, `dasha`, `transits`, `planetary_hours`),
  then interprets only what the JSON says, citing the doctrine source (Ptolemy, Valens, Lilly, Parashara/BPHS...)
  from the collection.
- Symbolism data: signs, houses, planets, aspects, nakshatras, dignities, as structured tables from the books.
- Abstain when birth time is unknown (no houses/ascendant claims), and say which system/ayanamsa was used.

**Gates:**
- Engine: positions within 1 arc-minute of the reference ephemeris on a fixed test set; houses and dashas match
  reference software outputs; zero tolerance for wrong sign/house.
- Model: interpretation bench (doctrine correctness judged against sources), "never states a position not in the
  JSON" check, tropical vs Vedic confusion rate.

## 4. Later specialists and 14B
- Tarot (Golden Dawn attributions, Thoth, Marseille/RWS), Hermetic/alchemy, Qabalah/Golden Dawn, theurgy/Hekate:
  same recipe as step B.
- Qwen3-14B last: repeat CPT + SFT with the final data, merge, quantize, retrain the specialists on it.

## 5. Order and rough cost (estimates, to be re-measured)
| Step | What | A100 hours (estimate) |
|---|---|---|
| A | merge + quantize + full re-bench | ~2 |
| B | 3 ritual specialists (data + training + gates) | ~4-6 each |
| C | astrology engine (CPU) + astrology specialist | ~5-7 |
| later | other specialists; 14B | per round plan |
