# Ritual builder: complete, source-faithful ceremonial rituals (plan)

Owner goal (2026-12-25): ask ARCANA for a ritual and get the **exact** ritual as the real ceremonial sources give it,
step by step: purpose and timing, temple and altar/table layout, implements and their consecration, opening,
signs and gestures, invocations/Calls, the working itself, closing and license to depart — with the source of every
step. It must understand ceremonial signs (Golden Dawn grade signs, Sign of the Enterer and of Silence,
pentagram and hexagram rituals, Enochian tablet attributions) and never invent a step the sources do not give.

## Why the current model is not enough
Training so far teaches knowledge (CPT) and grounded answering (SFT). A ritual is a long structured procedure whose
value is its **order and completeness**; free-form answers drop steps, merge traditions and fill gaps with
plausible inventions. It needs structured data, its own benchmark and a verification step.

## 1. Structured ritual data (`ritual_v1`)
- Find ritual passages in the collection (Enochian/Heptarchia, Solomonic/Goetia, Golden Dawn, Liber/Thelema,
  Abramelin, Heptameron, Picatrix, Agrippa, modern ceremonial books) with the retriever + a classifier prompt.
- Extract each rite into one schema with the 14B teacher, every field tied to source pages:
  `name, tradition, purpose, timing (planetary day/hour, moon), place/temple, altar_layout (objects and positions),
  implements (+ consecration), preparation (fasting, bath, robes), opening (banishings, signs), invocations
  (exact text or exact reference), main_operation, signs_and_gestures, closing, license_to_depart, warnings,
  sources [doc, page]`.
- Check: every name, number and attribution in a field must appear on the cited page (string match after
  normalization); unsupported fields are dropped, never filled.
- Exact-text items (Enochian Calls, Goetic conjurations, divine names) are stored once as a lookup table and quoted,
  not regenerated.

- Layout/format target: the owner's own ritual examples, as anonymized structure templates
  (`docs/RITUAL_TEMPLATES.md`, private, opt-in). Subject counts of the collection and the candidate ritual sources
  per tradition: `docs/SUBJECT_MAP.md`.

## 2. Training tasks (SFT, on top of the 8B)
- "Build ritual X" → the full ordered procedure in a fixed format, each step with `[source]`.
- "How do I set up the altar/table for X" → layout with positions and implements.
- "Explain sign/gesture Y" / "what is done at step Z and why".
- Variants: same rite in different books → present both with their sources, do not merge silently.
- Abstain: "the sources do not give step N" instead of inventing; false-premise rites (non-existent names/rituals).

## 3. Ritual benchmark (`ritual_bench_v1`, ~40 rites)
Per rite a checklist built from the sources: required steps, their order, required implements, required
signs/names, plus forbidden inventions. Scores: step recall, order accuracy (Kendall tau), invented-step rate.
Market models run the same bench (scripts/bench_market.sh), so the claim "exact ritual" is measured.

## 4. Composer mode (inference)
retrieve the rite's pages → fill the schema from them → quote exact texts from the lookup table → verifier drops any
step without support → present the procedure + sources. Optional output in the owner's checklist style
(entity, elements, implements to consecrate, Calls, timing, visualization, numbered sequence).

## Order
Round 7: ritual passage mining + schema extraction for the Enochian and Solomonic/Goetia rites, ritual bench v1.
Round 8: ritual SFT tasks + composer mode; then other traditions. Later the ritual specialists (Enochian, Goetia,
Solomonic) are trained on this data on top of the merged ARCANA-8B.
