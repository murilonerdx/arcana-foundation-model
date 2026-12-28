# Auditoria experimental — rodada 10 (probe Enochiano)

Status: **fase CPU concluída** (2026-12-28, `11_EVALUATION/audit_r10`); revisão cega humana pendente. Nenhum treino novo até este relatório fechar e o próximo experimento ser
justificado por evidência. A rodada 12 (ablação sem chat Q&A / lr 1e-4) foi **interrompida pelo dono antes
do passo 1** (log `17_LOGS/live/round12_ablate.log`, marcador `ROUND12_STOPPED_BY_OWNER`). Nenhum checkpoint
dela foi gerado.

Este relatório é escrito em português a pedido do dono (exceção à regra "docs em inglês").

Método: medir → diagnosticar → hipótese → experimento controlado → testar → comparar → validar → promover
ou rejeitar. Cada afirmação abaixo traz a fonte. O que não tem fonte está em "Hipóteses".

## A. Resumo executivo

**Atualização após a fase CPU:** ver D. Em resumo: a maior parte do ganho Enochiano medido é efeito da
penalidade de tamanho da prova; a queda no bench v2 é compatível com respostas mais curtas e não com perda
geral de conhecimento; houve sobreajuste a partir do epoch 2; e as respostas do base foram cortadas em 400
tokens. Nenhuma das duas réguas decide sozinha.


A rodada 10 treinou um LoRA novo (r128) sobre o Qwen3-8B, só com dados do domínio Enochiano. O resultado:

- **Prova Enochiana (teste): ganho** de +0,065, com IC de 95% entre +0,047 e +0,084.
- **Bench v2 (geral): queda** de −0,143.
- **As respostas encolheram** de ~180 para ~24 palavras.

Ainda **não** se sabe se a queda no bench v2 é perda de conhecimento, mudança de estilo ou artefato da
métrica. O código das duas métricas mostra vieses de tamanho em sentidos opostos (ver F), então hoje essa
pergunta não tem resposta. A auditoria em CPU (`scripts/audit_r10.sh`) mede isso nas respostas já salvas.

## B. Fatos provados

| Fato | Valor | Fonte |
|---|---|---|
| Nota dev por checkpoint (base / ep1–ep5) | 0,255 / 0,326 / 0,289 / 0,323 / 0,313 / 0,304 | `11_EVALUATION/v10/selection.json`, log `probe_only_v10.log` |
| Checkpoint escolhido (no dev) | checkpoint-41 = epoch 1 | `selection.json` |
| Ganho no teste (base → ep1) | +0,065, IC 95% [+0,047, +0,084] | `gate.json` |
| Diferença no bench v2 (base → ep1) | −0,143, limite inferior do IC −0,211 | `gate.json` |
| Bench v2, base | 0,511, IC [0,440, 0,581], n=149, média 180,5 / mediana 200 palavras | `bench_v2_base.json` |
| Bench v2, ep1 | 0,368, IC [0,300, 0,438], média 23,7 / mediana 19 palavras | `bench_v2_best.json` |
| Taxa de violação no bench v2 | 0,0067 → 0,0134 | idem |
| Veredito | FAIL: ganho < 0,15; bench v2 regrediu | `gate.json` |
| Limiares do gate | escritos antes do treino | `configs/train_probe_eno_v1.json` (`_notes`) |
| Registros de treino por tipo | chat_qa 3078, lesson 1195, contrast 1147, reverse 1081, entry 881, qa 839, relations 735, source_pd 135, replay_cpt_v3 129 (soma 9220) | log da rodada 10 + `DATASET_NOCHAT kept=6142 dropped_chat_qa=3078` |
| Replay de dados antigos | 129 de 9220 registros (1,4%), mas **20,8% dos tokens** (documentos longos, mediana 1136 palavras). Os "20%" configurados são por token e estão corretos. | `audit_r10/data_audit.json` |
| Hiperparâmetros | lr 2e-4 cosine, warmup 0,03, r128/α256, dropout 0, batch efetivo 16, 5 epochs, packing, max_seq 2048, base bf16 (`load_in_4bit=false`), 205 passos (41 por epoch) | config + repo HF de checkpoints |
| Geração na avaliação | temperatura 0, `max_tokens=400`, thinking desligado, mesmo prompt de sistema para base e adaptador | `src/arcana/probe.py` |
| Bench v2 por epoch | **não existe**: o bench v2 só rodou no base e no ep1 | `probe.py` (`cmd_run`) |

## C. Hipóteses (nenhuma confirmada)

1. **Mudança de estilo.** O treino ensinou respostas curtas, e o bench v2 pune isso sem que o modelo tenha
   perdido conhecimento. Hoje isso é só compatível com o tamanho médio; não está provado.
2. **Perda real de conhecimento** fora do Enochiano (esquecimento catastrófico). O replay de 1,4% dos
   registros pode ser pouco.
3. **Artefato de métrica nos dois sentidos.** Encurtar as respostas pode inflar a nota na prova Enochiana
   (`length_factor`) e derrubar a nota no bench v2 (cobertura sem limite de tamanho).
4. **Respostas do base cortadas** no limite de 400 tokens (a mediana de 200 palavras é suspeita). Se for
   assim, a comparação de tamanho está distorcida.
5. **Sobreajuste/interferência depois do ep1.** O dev cai de forma não monotônica (0,326 → 0,289 → 0,323 →
   0,313 → 0,304), o que não prova nada sozinho.
6. **Quantização no treino.** Na rodada 12, numa A100 de 40 GB, o Unsloth registrou "int8 LoRA base on 252
   Linear layers". Falta verificar se a rodada 10 (80 GB) treinou em bf16 ou int8.

## D. Causas-raiz — resultado da fase CPU

Tudo vem de `11_EVALUATION/audit_r10/` (`pairs_*.json`, `data_audit.json`, histórico do checkpoint 205 no
HF). O re-score das respostas salvas bateu 100% com as notas originais (`rescore_mismatch_vs_saved = 0`).

**D1. A medição do base está comprometida (confirmado como problema de método).**
A maioria das respostas do base termina sem pontuação final, indício de corte em `max_tokens=400`:
89% no teste, 93% no dev e 64% no bench v2. Nos modelos treinados isso fica entre 0% e 2%. O
`finish_reason` não foi salvo, então isso é um proxy, mas a mediana de 207 palavras é coerente com o teto.

**D2. A maior parte do "ganho" Enochiano é efeito de tamanho da métrica (confirmado no teste).**

| Teste (n=340) | Nota |
|---|---|
| Base | 0,234 |
| Base cortado no tamanho da resposta treinada | **0,275** |
| Treinado (ep1) | 0,299 |

Só cortar a resposta do base já reproduz +0,041 dos +0,065 (cerca de 63%), porque `score_v3` remove a
penalidade de tamanho. O resíduo, +0,024, ainda não tem IC. No estrato ENOCHIANO do teste (n=20) a nota
foi de 0,244 para 0,246: **nenhum ganho**. No dev, o mesmo estrato subiu de 0,310 para 0,417 (n=18).
Amostras pequenas, sem conclusão.

**D3. A queda no bench v2 é compatível com mudança de estilo, não com perda geral de conhecimento
(evidência forte, não prova).**

| Bench v2 (n=149) | Nota |
|---|---|
| Base | 0,511 |
| Base cortado no tamanho da resposta treinada | **0,247** |
| Treinado (ep1) | 0,368 |

Com o mesmo número de palavras, o treinado cobre mais palavras-chave que o base. A métrica de cobertura
sem limite de tamanho premia quem escreve mais, e o treinado escreve 19 palavras (mediana) contra 200.
Ressalva: o corte pega as primeiras palavras, e o base costuma abrir com introdução, o que desfavorece o
base. Por isso isto não prova ausência de perda. Há perda de conteúdo candidata em **14/149 itens (9%)**:
64 grupos de palavras-chave perdidos contra 13 ganhos. Isso vai para a revisão cega.

**D4. Origem provável do formato curto (correlação forte, causalidade não testada).**
- Os únicos exemplos no formato de chat, que é o formato usado na avaliação, são os 3078 `chat_qa`, com
  resposta mediana de **27 palavras**.
- As respostas do modelo treinado têm mediana de 24 a 30 palavras, em todos os epochs.
- As renderizações `qa` têm respostas longas (mediana de 96 palavras), mas estão em texto corrido
  ("Pergunta:/Resposta:"), não no template de chat.
- Só um experimento com essa única variável confirma a causa.

**D5. Sobreajuste a partir do epoch 2 (confirmado pela loss em dados retidos).**
- `eval_loss` (val.jsonl retido): 2,335 → 2,346 → 2,419 → 2,520 → 2,622, do ep1 ao ep5.
- A loss de treino cai de 2,44 para 0,72, com degraus nas viradas de epoch (passos 85–90, 125–130 e
  ~170), padrão de memorização das mesmas amostras.
- `grad_norm` estável (0,20–0,65), sem instabilidade numérica. O lr chegou a 2,0e-4 com cosine.

**D6. Dados limpos de duplicatas; contaminação baixa.**
- Nenhuma duplicata exata ou normalizada.
- 13/340 itens do dev e 6/340 do teste têm ≥50% dos 8-gramas no treino. Isso é esperado: o probe retém uma
  pergunta por chunk, e os fatos do chunk continuam no treino. A política manda remover perguntas
  vazadas, não fatos, então esses itens devem sair da próxima análise.
- Bench v2: 0 itens.

**Ainda não resolvido:**
- (a) se houve perda real de conhecimento nos 14 itens candidatos (revisão cega);
- (b) se existe ganho de conhecimento Enochiano depois de controlar o tamanho (exige reavaliar com
  `max_tokens` maior e régua neutra a tamanho);
- (c) precisão do treino da rodada 10 (bf16 ou int8);
- (d) se o bench v2 por epoch se comporta como o dev (nunca foi medido).

**Hipóteses rejeitadas ou enfraquecidas:**
- "Replay insuficiente": por token são 20,8%, e não há evidência de esquecimento geral além do efeito de
  estilo. Fica enfraquecida, não rejeitada.
- "Instabilidade de gradiente": rejeitada.

## E. Dados

| Tipo | Registros | Tokens (Qwen3) | Fração de tokens | Palavras da resposta (mediana) |
|---|---|---|---|---|
| replay_cpt_v3 | 129 | 269.765 | 20,8% | texto corrido |
| qa (texto) | 839 | 217.590 | 16,7% | 96 |
| chat_qa (chat) | 3078 | 196.254 | 15,1% | 27 |
| lesson | 1195 | 160.875 | 12,4% | — |
| entry | 881 | 132.022 | 10,2% | — |
| contrast | 1147 | 120.222 | 9,3% | — |
| reverse | 1081 | 95.223 | 7,3% | — |
| relations | 735 | 69.993 | 5,4% | — |
| source_pd | 135 | 37.642 | 2,9% | — |
| **Total** | **9220** | **1.299.586** | | |

O que falta nos dados: exemplos em formato de chat com respostas explicativas (didáticas, de 80 a 200
palavras). O único sinal de formato de chat ensina respostas de uma ou duas frases.

## F. Avaliação

Fatos do código (`src/arcana/evaluate.py`, `src/arcana/benchv3.py`):

- **Bench v2** (`score_item`): nota = fração dos grupos de palavras-chave presentes na resposta, sem limite
  de tamanho. **Uma resposta mais longa só pode ganhar.**
- **Prova Enochiana** (`score_v3`): mesma cobertura, mas multiplicada por `sqrt(cap/n)` quando a resposta
  passa de `cap = max(40, 3 × palavras do gold)`. **Uma resposta mais longa perde.**

**Conclusão:** nenhuma das duas réguas, sozinha, consegue decidir promoção quando o tamanho das respostas
muda. Junto com o corte em 400 tokens, essa é a principal falha metodológica da rodada 10.

Dentro do base, a correlação entre tamanho e nota no bench v2 é −0,43: perguntas difíceis geram respostas
longas e notas baixas. O tamanho não é premiado dentro de um mesmo modelo; ele distorce a comparação
entre modelos de estilos diferentes.

Revisão cega pronta no Drive:
- `review_bench_v2.csv` (60 itens);
- `review_test.csv` (60 itens);
- chaves em `*_KEY.json`, que o revisor não deve abrir antes de terminar.

## G. Treino

- Sobreajuste a partir do ep2 (D5). O ep1 foi corretamente selecionado no dev.
- 5 epochs sobre 1,30 M tokens com lr 2e-4 e r128 decoram os registros.
- Nenhuma instabilidade de gradiente.
- Precisão real não confirmada.

## H. Infraestrutura (problemas operacionais, não de ML)

1. `KeyError: 'mean'` no probe derrubou a avaliação duas vezes. Corrigido em `df3f943`, com teste no CI.
2. A primeira execução perdeu o log. O `set -e` encerrou o script, o gatilho leu o fim como término e
   desligou a VM. Corrigido em `8a9c99a`: logs espelhados no Drive a cada 30 s, desligamento só depois de
   sucesso, VM mantida por 45 min em caso de falha.
3. Uma célula de status abriu uma VM nova sem querer (sessão órfã de ~10 min).
4. Pedido repetido de consentimento do Drive: cada VM nova exige o clique. A partir de agora, todo pedido
   vem com o motivo.

## I. Experimentos recomendados (propostos, **nenhum lançado**)

Princípio: uma variável por vez, mesmo base, mesmos splits, mesma geração e mesmo código de avaliação.
Seleção no dev, gate no teste.

**E0 — só avaliação, sem treino (prioridade 1).** Responde a D-(b) e D-(d) antes de qualquer treino.
- Regerar as respostas do base e dos 5 checkpoints com `max_tokens=1024` e salvar `finish_reason`.
- Pontuar com três réguas: cobertura pura; cobertura com tamanho controlado (as duas respostas cortadas
  no mesmo número de palavras); e juiz LLM cego de correção factual, calibrado na revisão humana.
- Rodar o bench v2 em todos os epochs.
- Retirar os 19 itens contaminados.

**E1 — formato das respostas de chat (só depois de E0).**
- Variável única: o tamanho/estilo das respostas no formato de chat. Converter as renderizações `qa`
  existentes (96 palavras) para template de chat, no lugar das `chat_qa` curtas. Não precisa de
  professor nem de dados novos.
- Fixos: 1 epoch (D5), lr, rank, replay.

**E2 — número de epochs (1 vs 2) ou lr (2e-4 vs 1e-4).** Um de cada vez, só se E1 indicar necessidade.

## J. Recursos estimados

Estimativas a validar pela vazão medida na sessão.
- **E0:** só inferência vLLM, ~830 itens × 7 modelos (base + 5 checkpoints + bench por epoch), com
  `max_tokens` 1024, mais o juiz. Cerca de 1 h de A100. As unidades/h devem ser lidas na UI antes de
  lançar.
- **E1:** a rodada 10 treinou 1167 s para 5 epochs. Um treino de 1 epoch dá cerca de 4–5 min, mais
  avaliação e setup, ~30–40 min no total.
- **Disco:** cada checkpoint r128 tem ~2 GB no HF privado; a auditoria ocupa menos de 50 MB no Drive.

## K. Critérios de promoção (fixados antes de E0/E1, sem mudança depois)

Um modelo só é promovido sobre o base se, no **teste**, cumprir todos os itens:
1. Ganho no domínio pela régua de **tamanho controlado** e pelo juiz cego, com limite inferior do IC
   bootstrap pareado de 95% > 0 e ganho prático ≥ 0,05.
2. Bench v2 pela régua de tamanho controlado: limite inferior do IC da diferença > −0,05.
3. Taxa de violações e alucinações (juiz) sem aumento significativo: IC da diferença não exclui 0 para
   cima.
4. Completude: mediana de palavras ≥ 60% da mediana do base com `max_tokens` adequado, e ≤ 2% das
   respostas cortadas no teto.
5. Categorias gerais (`geral`) do bench v2 sem queda > 0,05.
6. Resultado reproduzível pelo mesmo comando, com seed e shas fixos.

Seleção de checkpoint só no dev. O teste é usado uma única vez por candidato.

## Custo desta auditoria

- **Fase CPU** (`audit_r10.sh`): runtime só de CPU, sem GPU. A taxa em unidades/h deve ser lida na UI do
  Colab na sessão.
- **Fase opcional com juiz LLM cego** (correção factual por item): precisa de GPU. Só com estimativa e OK
  do dono.

## L. Resultado de E0 e E0-post (2026-12-28)

Números completos: `results/reports/E0_report.json`, `results/reports/E0_post_summary.json`.
Saídas por item (respostas, notas do juiz): dataset privado HF `arcana-eval-artifacts`, `11_EVALUATION/E0` e `E0_post`.

**Resultado formal de E0: R1 = R2 = "sem decisão".** A calibração do juiz deu 0,8585, abaixo do limite de 0,90
fixado antes dos dados. A receita da rodada 10 fica encerrada como "sem evidência de ganho de conhecimento".
Nenhum checkpoint é promovido e a regra de parada não foi disparada.

Números informativos (treinado − base, IC95 bootstrap pareado sem correção para múltiplas comparações):

- **Teste, juiz:** P0 ≈ 0 em todos os checkpoints; P1 de −0,03 a −0,06. Não há sinal de ganho.
- **Bench v2, juiz:** −0,14 a −0,23 em todos os checkpoints, nos dois prompts.
- **Tamanho:** os treinados respondem com 19–45 palavras mesmo quando o prompt pede 150–250. É uma regressão em
  seguir instrução.
- **Calibração do juiz (E0-post):** as 15 falhas vieram todas de trocas inválidas (palavra de início de frase).
  Nas 53 trocas válidas o juiz acertou 100%, então o gerador de calibração tinha um defeito. O resultado formal
  não muda.
- **Viés de tamanho do juiz:** não encontrado. O base com resposta longa teve nota menor que com resposta média.
- **Alucinação:** maior nos treinados. No bench +0,10 a +0,22, com IC que exclui 0 em todos os checkpoints.
- **Quedas no bench (checkpoint-41, P1):** 55 de 149 itens. Numa amostra de 40, revisada pelo auditor sem cegamento,
  80% eram fato errado (67,5% no cenário conservador). Em 11 de 40 houve vazamento de conteúdo enoquiano para temas
  alheios.

**Leitura:** o adaptador não acrescentou conhecimento medível. Ele sobrescreveu fatos gerais que o base sabia e
generalizou o domínio enoquiano para onde não devia. A regra pré-registrada disparou: o próximo experimento (E1) é
o braço com mistura de dados gerais (replay), no lugar das renderizações longas.

Custo de E0 e E0-post: cerca de 18,5 unidades (L4 7,73 + A100 10,73), mais uns minutos de CPU.
