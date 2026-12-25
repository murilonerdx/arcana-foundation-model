---
title: README
emoji: ✴️
colorFrom: yellow
colorTo: gray
sdk: static
pinned: false
---

![ARCANA — research models for Western esotericism](https://huggingface.co/spaces/arcana-foundation/README/resolve/main/banner.png)

# ARCANA Foundation

**🇧🇷 Português** · [🇬🇧 English](#english)

ARCANA é um projeto de modelos de linguagem para **pesquisa em esoterismo ocidental**: hermetismo, alquimia, teurgia,
magia cerimonial, grimórios, Cabala, Golden Dawn e o sistema enoquiano de John Dee e Edward Kelley. O ponto de partida
é o Qwen3-8B, adaptado com LoRA sobre um corpus da área. Além disso, os modelos consultam esse corpus por recuperação
de passagens (RAG) para responder citando as fontes.

**Abordagem**
- **Fidelidade às fontes antes de fluência.** Separar fato histórico, doutrina da tradição e interpretação. Dizer
  "não sei" quando faltar evidência. Nunca inventar citações ou páginas.
- **Um modelo base e dois adaptadores, escolhidos pelo modo de uso.** O *modo pesquisa* responde com passagens
  recuperadas e cita cada uma como `[n]`. O *modo sem fontes* responde de memória, sem citar.
- **Medir antes de promover.** Cada versão passa por um benchmark fechado e por uma avaliação com fontes
  sobre documentos que o treino nunca viu. Só os números medidos são publicados.

**Modelos** (privados por enquanto)

| Repositório | Modo | Método |
|---|---|---|
| `arcana-8b-v3-sft-lora` | Pesquisa (com fontes, RAG) | LoRA r64: CPT + SFT (`sft_v3`) |
| `arcana-8b-v2-cpt-lora` | Sem fontes (closed-book) | LoRA r64: pré-treino continuado (CPT) |

---

<a id="english"></a>
**🇬🇧 English**

ARCANA builds language models for **research on Western esotericism**: Hermeticism, alchemy, theurgy, ceremonial
magic, grimoires, Qabalah, the Golden Dawn and the Enochian system of John Dee and Edward Kelley. It starts from
Qwen3-8B, adapted with LoRA on a domain corpus. The models also retrieve passages from that corpus (RAG) so they can
answer with citations.

**Approach**
- **Faithfulness over fluency.** Keep historical fact, doctrine of the tradition and interpretation apart. Say
  "I don't know" when there is no evidence. Never invent citations or page numbers.
- **One base model, two adapters, chosen by mode.** *Research mode* answers from retrieved passages and cites each one
  as `[n]`. *Closed-book mode* answers from memory, without citing.
- **Measure before promoting.** Every version goes through a closed-book benchmark and a grounded evaluation on
  documents never seen in training. Only measured numbers are published.

---

## 📊 Benchmark

All numbers below were measured on a Colab A100 (December 2026). Two evaluations:
- **Bench (closed-book)** = `arcana_bench_v1`: 32 items, scored by keyword-group coverage with checks for forbidden claims.
- **Grounded (RAG)** = 594 questions from **test-split documents never seen in training**, answered with
  retrieved passages and judged 0–5 by **Qwen3-14B-AWQ**.

### Closed-book bench (n = 32)

| Model | Bench mean | Violation rate | Trap items | General items (n=4) |
|---|---|---|---|---|
| Qwen3-8B base | 0.476 | 0.031 | 0.889 | 1.00 |
| ARCANA-8B-v2 (CPT + SFT v2) | 0.268 | 0.094 | 0.333 | 0.75 |
| ARCANA-8B-v3 (CPT + SFT v3) | 0.316 | 0.062 | 0.444 | 0.75 |
| **ARCANA-8B-v2-cpt (CPT only)** | **0.502** | 0.031 | 0.889 | 0.75 |

### Grounded, with sources (n = 594)

| Setting | Correctness (0–5) | Faithfulness (0–5) | Hallucination | Abstain |
|---|---|---|---|---|
| Base, old retrieval (700-char passages) | 2.835 | 3.017 | 60.3% | 2.2% |
| v2, old retrieval | 2.860 | 4.354 | 13.8% | 34.0% |
| v3, old retrieval | 2.682 | 4.576 | 9.3% | 45.1% |
| Base, new retrieval (rerank + full passages) | 3.281 | 3.258 | 56.9% | 0.5% |
| **v3, new retrieval** | **3.682** | **4.249** | **16.8%** | 10.8% |

### Retrieval recall (BM25 + e5 fusion, before → after cross-encoder rerank)

| | @1 | @4 | @10 |
|---|---|---|---|
| Document | 0.463 → **0.581** | 0.665 → **0.778** | 0.754 → **0.816** |
| Page | 0.380 → **0.502** | 0.577 → **0.715** | 0.673 → **0.771** |

### Bench v2 (149 items) — round 6, pending

`arcana_bench_v2` (149 items) extends the v1 items with new ones (Dee/Enochian history, Hermetica, alchemy, Qabalah, Golden Dawn,
grimoires, theurgy, PGM, tarot, astral magic, modern occultism, traps, 22 general items), with rubrics still pending
human review. **Results: pending (round 6 is running).** This section will be filled only with measured numbers.

**Limits.** The bench is small and keyword-scored: differences under ~0.05 are noise. The grounded scores come from an
LLM judge, not from human review. The general-ability check had only 4 items in v1.

---

## 🔬 Estudos / Studies

1. **O pré-treino continuado (CPT) ajuda sem fontes. / CPT helps closed-book.** The CPT adapter alone raised the bench
   from 0.476 to 0.502 with the same violation rate and the trap items intact. Gains came in enochiano (0.26→0.375),
   Liber Loagaeth (0.5→0.625), hermetismo, grimórios, método and teurgia. Alquimia dropped (0.75→0.47).
2. **O SFT piora as respostas sem fontes. / SFT hurts closed-book.** Every SFT stage on top of CPT lowered the bench
   (v2 0.268, v3 0.316). The same SFT made answers *with* sources far more faithful (hallucination 60% → 9–17%).
   That is why ARCANA serves two adapters instead of one.
3. **Causa das citações inventadas no v2. / Cause of fabricated citations in v2.** Without sources, v2 cited works and
   pages from memory ("according to Liber V vel Reguli … page 10"). It also accepted false premises, such as the
   Kybalion as "ancient Egyptian" (the base model correctly said 1908). Cause: the closed-book SFT data rewrote
   "according to the text" as "according to <title>". It also had no false-premise or "I don't know" examples. Fix in v3:
   no source attribution in closed-book data, plus 266 false-premise and 475 abstain items.
4. **Falha de avaliação: passagens truncadas. / Eval flaw: truncated passages.** The first grounded eval cut passages at
   700 characters (chunks are 450–1,600). v3's 45% abstention was mostly correct refusals on missing text. With full
   passages, v3 answers 89% of the questions.
5. **Ganho do reranker. / Reranker gain.** A cross-encoder (`BAAI/bge-reranker-v2-m3`, top-30) raised doc@4 from 0.665
   to 0.778 and page@4 from 0.577 to 0.715. Together with full passages, v3 reached correctness 3.68 vs 3.28 for the
   base, with under a third of its hallucinations (16.8% vs 56.9%).

---

## 🛠️ Melhorias / Roadmap

**Round 6 (running)**
- Second CPT pass on **clean pages only** (drops pages the OCR audit marked as garbage or empty), continuing CPT v2.
- SFT over **~15k chunks** (`sft_v4`).
- **Bench v2 with 149 items**, including 22 general items for a stronger check of general ability.

**Next**
- **Qwen3-14B** as a larger base model.
- **Adaptadores por tradição / Per-tradition adapters**, starting with an **Enochian pilot**.
- **ARCANA-VL**: reading manuscripts and early printed books (CATMuS data + page/transcription pairs).
- **GGUF / Ollama** export for local use.

---

**Licença / License.** ARCANA by Astaron Eremita. Adapters under MIT, attribution required ("ARCANA by Astaron
Eremita"). Base model Qwen3-8B under Apache-2.0. Training documents and datasets are **not** distributed: many are
third-party copyrighted works. Code: [github.com/murilonerdx/arcana-foundation-model](https://github.com/murilonerdx/arcana-foundation-model).

*Research aid on the history and doctrines of esoteric traditions. Not religious, medical, legal or financial advice.*
