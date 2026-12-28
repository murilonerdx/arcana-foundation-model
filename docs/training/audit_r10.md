# Auditoria experimental — rodada 10 (probe Enochiano)

Status: **em andamento**. Nenhum treino novo até este relatório fechar e o próximo experimento ser
justificado por evidência. A rodada 12 (ablação sem chat Q&A / lr 1e-4) foi **interrompida pelo dono antes
do passo 1** (log `17_LOGS/live/round12_ablate.log`, marcador `ROUND12_STOPPED_BY_OWNER`). Nenhum checkpoint
dela foi gerado.

Este relatório é escrito em português a pedido do dono (exceção à regra "docs em inglês").

Método: medir → diagnosticar → hipótese → experimento controlado → testar → comparar → validar → promover
ou rejeitar. Cada afirmação abaixo traz a fonte. O que não tem fonte está em "Hipóteses".

## A. Resumo executivo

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
| Replay de dados antigos | **129 de 9220 registros = 1,4%** (por registro; a fração por token ainda não foi medida) | idem |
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

## D. Causas-raiz

Nenhuma confirmada. Esta seção é preenchida com os resultados de `audit_r10`.

## E. Dados — a medir

`data_audit.json`:
- fração de **tokens reais** (tokenizer do Qwen3) por tipo;
- tamanho das respostas por tipo, e fração de respostas com ≤15 e com ≥80 palavras;
- duplicatas;
- sobreposição de 8-gramas entre treino e prova/bench (contaminação).

## F. Avaliação

Fatos do código (`src/arcana/evaluate.py`, `src/arcana/benchv3.py`):

- **Bench v2** (`score_item`): nota = fração dos grupos de palavras-chave presentes na resposta, sem limite
  de tamanho. **Uma resposta mais longa só pode ganhar.**
- **Prova Enochiana** (`score_v3`): mesma cobertura, mas multiplicada por `sqrt(cap/n)` quando a resposta
  passa de `cap = max(40, 3 × palavras do gold)`. **Uma resposta mais longa perde.**
- As duas escalas não são comparáveis entre si. A métrica lexical não mede correção factual: uma resposta
  certa com sinônimo leva 0, e uma resposta longa que cita o termo errado ao lado do certo leva ponto.

A medir em `pairs_*.json`:
- re-score de cada par (base, treinado) com o mesmo scorer;
- **contrafactual**: a resposta do base cortada no tamanho da resposta treinada. Se a nota dela cair até a do
  treinado, a diferença vem do tamanho; se ficar acima, o treinado perdeu conteúdo que cabia;
- grupos de palavras-chave perdidos e ganhos;
- correlação entre tamanho e nota;
- fração de respostas sem pontuação final (indício de corte em 400 tokens).

As flags por item (`length_artifact_candidate`, `content_loss_candidate`, `truncated_at_max_tokens`, …) são
**heurísticas**. O veredito vem da revisão cega: as planilhas `review_*.csv` têm A/B embaralhado, e a chave
fica em arquivo separado.

## G. Treino — a medir

- `trainer_states.json`: loss, grad_norm e lr por passo de cada checkpoint, baixados do repo HF privado
  (só os JSON, sem pesos).
- Precisão real (bf16 vs int8) a confirmar no log de treino ou na `adapter_config`.

## H. Infraestrutura (problemas operacionais, não de ML)

1. `KeyError: 'mean'` no probe derrubou a avaliação duas vezes. Corrigido em `df3f943`, com teste no CI.
2. A primeira execução perdeu o log. O `set -e` encerrou o script, o gatilho leu o fim como término e
   desligou a VM. Corrigido em `8a9c99a`: logs espelhados no Drive a cada 30 s, desligamento só depois de
   sucesso, VM mantida por 45 min em caso de falha.
3. Uma célula de status abriu uma VM nova sem querer (sessão órfã de ~10 min).
4. Pedido repetido de consentimento do Drive: cada VM nova exige o clique. A partir de agora, todo pedido
   vem com o motivo.

## I–K. Experimentos, custo e critérios de promoção

Só depois de D estar preenchida. Os critérios de promoção serão escritos antes de qualquer execução e
cobrirão:
- ganho no domínio com IC;
- nenhuma regressão inaceitável no geral;
- alucinação e violações sem piora significativa;
- completude das respostas;
- dev para seleção, teste só para o gate.

## Custo desta auditoria

- **Fase CPU** (`audit_r10.sh`): runtime só de CPU, sem GPU. A taxa em unidades/h deve ser lida na UI do
  Colab na sessão.
- **Fase opcional com juiz LLM cego** (correção factual por item): precisa de GPU. Só com estimativa e OK
  do dono.
