"""Generates the Colab notebooks in notebooks/ from plain cell lists (keeps them diff-able).

    python tools/make_notebooks.py
"""
import json
from pathlib import Path

REPO = "https://github.com/murilonerdx/arcana-foundation-model.git"
ROOT = "/content/drive/MyDrive/ASTARON_NEXUS"

COMMON_SETUP = f'''# --- Setup comum: Drive + repo + pastas do projeto ---
from google.colab import drive
drive.mount("/content/drive")
import os, subprocess, sys
ROOT = "{ROOT}"
DIRS = ["00_ADMIN","01_RAW_DOCUMENTS","02_INVENTORY","03_OCR","04_EXTRACTED_TEXT","05_NORMALIZED_DOCUMENTS",
        "06_METADATA","07_DATASETS","08_TRAINING","09_CHECKPOINTS","10_MODELS","11_EVALUATION","12_RAG",
        "13_KNOWLEDGE_GRAPH","14_RESEARCH","15_REPORTS","16_NOTEBOOKS","17_LOGS"]
for d in DIRS: os.makedirs(f"{{ROOT}}/{{d}}", exist_ok=True)
if not os.path.exists("/content/arcana"):
    subprocess.run(["git","clone","--depth","1","{REPO}","/content/arcana"], check=True)
else:
    subprocess.run(["git","-C","/content/arcana","pull","--ff-only"], check=False)
sys.path.insert(0, "/content/arcana/src")
os.environ["PYTHONPATH"] = "/content/arcana/src:" + os.environ.get("PYTHONPATH", "")
os.environ["ROOT"] = ROOT
os.chdir("/content/arcana")
print("ok:", ROOT)'''


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


def nb(cells, gpu=True):
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
            "colab": {"provenance": []}}
    if gpu:
        meta["accelerator"] = "GPU"
    return {"nbformat": 4, "nbformat_minor": 0, "metadata": meta, "cells": cells}


N00 = [
    md("""# ARCANA · 00 — Diagnóstico do ambiente (Fase A)
Rode **antes de cada treino**: a GPU atribuída muda entre sessões.
Grava o diagnóstico em `ASTARON_NEXUS/17_LOGS/` e a viabilidade de QLoRA/LoRA/Full FT do Qwen3-8B."""),
    code(COMMON_SETUP),
    code("""import torch, psutil, platform
print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("GPU disponível:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GB")
print("RAM total:", round(psutil.virtual_memory().total / 1024**3, 2), "GB")
print("CPUs:", psutil.cpu_count())"""),
    code("!nvidia-smi\n!df -h /content | tail -1"),
    code("!python -m arcana.envcheck --out \"$ROOT/17_LOGS\""),
    md("""Unidades de computação: veja em **Colab → Recursos** (não há API pública para ler o saldo).
Anote o valor em `00_ADMIN/compute_units.md` para o relatório."""),
]

N01 = [
    md("""# ARCANA · 01 — Inventário, OCR e base RAG (Fases B/C)
Pré-requisito: copiar o acervo (`D:\\Espiritualidade`) para `ASTARON_NEXUS/01_RAW_DOCUMENTS/`
(Google Drive para Desktop ou upload web). **Nada é apagado ou alterado nos originais.**
Saídas privadas ficam só no Drive (nunca no GitHub)."""),
    code(COMMON_SETUP),
    code("!pip -q install pymupdf python-docx ebooklib rapidocr onnxruntime sentence-transformers"),
    code("""# Acervo: enviado pelo rclone (escopo drive.file) para MyDrive/ASTARON_RAW/01_RAW_DOCUMENTS,
# ou copiado manualmente para ASTARON_NEXUS/01_RAW_DOCUMENTS. Usa o que tiver arquivos.
cands = ["/content/drive/MyDrive/ASTARON_RAW/01_RAW_DOCUMENTS", f"{ROOT}/01_RAW_DOCUMENTS"]
RAW = next(c for c in cands if os.path.isdir(c) and any(os.scandir(c)))
os.environ["RAW"] = RAW; print("RAW =", RAW)
# Inventário: reaproveita o catálogo já feito no PC (mesmos caminhos relativos, enviado pelo rclone
# para ASTARON_RAW/_inventory) — evita reler 93 mil páginas pelo Drive. Sem ele, roda o inventário aqui.
import shutil, glob
INV_SRC = "/content/drive/MyDrive/ASTARON_RAW/_inventory"
if not os.path.exists(f"{ROOT}/02_INVENTORY/catalog.jsonl") and os.path.exists(f"{INV_SRC}/catalog.jsonl"):
    for f in glob.glob(f"{INV_SRC}/*"): shutil.copy(f, f"{ROOT}/02_INVENTORY/")
    print("catálogo copiado do PC")
if not os.path.exists(f"{ROOT}/02_INVENTORY/catalog.jsonl"):
    !python -m arcana.inventory --root "$RAW" --out "$ROOT/02_INVENTORY"
NPROC = os.cpu_count(); os.environ["NPROC"] = str(NPROC); print("CPUs:", NPROC)
"""),
    code("""# Comparação de OCR em páginas reais (texto nativo do PDF serve de referência)
!python -m arcana.ocr_bench --root "$RAW" --catalog "$ROOT/02_INVENTORY/catalog.jsonl" --out "$ROOT/03_OCR/bench" --docs 12 --pages-per-doc 2"""),
    md("""### Amostra de até 100 documentos (Fase C)
Estratificada por categoria e por tipo (texto nativo vs digitalizado). Depois de validar a qualidade,
rode sem `--select` para o acervo inteiro (retoma de onde parou: arquivos `.done`)."""),
    code("""import json, random
from collections import defaultdict
cat = [json.loads(l) for l in open(f"{ROOT}/02_INVENTORY/catalog.jsonl", encoding="utf-8")]
docs = [e for e in cat if e["kind"]=="document" and not e["private"] and not e["errors"]
        and os.path.exists(f"{RAW}/{e['rel_path']}")]   # só o que já subiu
by = defaultdict(list)
for e in docs: by[(e["categories"][0], bool(e["needs_ocr"]))].append(e)
rnd = random.Random(42); sample=[]
while len(sample) < 100 and any(by.values()):
    for k in list(by):
        if by[k]: sample.append(by[k].pop(rnd.randrange(len(by[k]))))
        if len(sample) >= 100: break
open(f"{ROOT}/03_OCR/sample100.txt","w",encoding="utf-8").write("\\n".join(e["rel_path"] for e in sample))
print(len(sample), "docs na amostra")"""),
    code("""!python -m arcana.extract --root "$RAW" --catalog "$ROOT/02_INVENTORY/catalog.jsonl" --out "$ROOT/04_EXTRACTED_TEXT" --select "$ROOT/03_OCR/sample100.txt" --workers $NPROC"""),
    code("""import pandas as pd
log = pd.read_json(f"{ROOT}/04_EXTRACTED_TEXT/extract_log.jsonl", lines=True)
print(log.status.value_counts()); log.describe()"""),
    code("""# Índice RAG híbrido (BM25 + embeddings multilíngues na GPU)
!python -m arcana.rag build --extracted "$ROOT/04_EXTRACTED_TEXT" --catalog "$ROOT/02_INVENTORY/catalog.jsonl" --out "$ROOT/12_RAG" --dense
!python -m arcana.rag query --index "$ROOT/12_RAG" "o que são os Aethyrs" -k 5"""),
    code("""# Dataset de continued pretraining versionado (split por documento)
!python -m arcana.datasets cpt --extracted "$ROOT/04_EXTRACTED_TEXT" --catalog "$ROOT/02_INVENTORY/catalog.jsonl" --out "$ROOT/07_DATASETS" --version cpt_v1
!python -m arcana.datasets check --train "$ROOT/07_DATASETS/cpt_v1/train.jsonl" --bench benchmarks/arcana_bench_v0.jsonl"""),
]

TRAIN_CFG = '''# ===== Configuração do experimento (registrada em 08_TRAINING/<run>/config.json) =====
RUN        = "arcana-8b-v1-cpt-qlora-r32"   # mude o nome para cada experimento; nunca reutilize
BASE       = "unsloth/Qwen3-8B-unsloth-bnb-4bit"   # Qwen3-8B, Apache-2.0
DATASET    = f"{ROOT}/07_DATASETS/cpt_v1"
MAX_SEQ    = 2048
LORA_R, LORA_ALPHA, LORA_DROPOUT = 32, 32, 0.0
TRAIN_EMBEDDINGS = False   # CPT "forte": True inclui embed_tokens/lm_head (+VRAM; exige A100/L4)
LR, EMB_LR = 2e-4, 2e-5
BATCH, GRAD_ACC = 2, 8
EPOCHS     = 1
MAX_STEPS  = -1            # >0 para limitar (o smoke test usa 20)
SAVE_STEPS = 50
SEED       = 3407
SMOKE_TEST = True          # primeiro rode com True: 20 passos, mede VRAM e s/passo
'''

N02 = [
    md("""# ARCANA-8B-v1 · 02 — Treino (Qwen3-8B · QLoRA · CPT → SFT)
Ordem obrigatória: **diagnóstico → benchmark do modelo-base → smoke test → treino → mesmo benchmark → gate**.
Checkpoints vão para `09_CHECKPOINTS/<RUN>` no Drive; se a sessão cair, rode de novo: retoma do último checkpoint íntegro.
Full fine-tuning de 8B **não cabe** em uma GPU do Colab (≈130 GB com AdamW); ver `docs/DECISIONS.md`."""),
    code(COMMON_SETUP),
    code("!python -m arcana.envcheck --out \"$ROOT/17_LOGS\""),
    code("!pip -q install unsloth\n!pip -q install --no-deps --upgrade \"trl>=0.18\" peft accelerate bitsandbytes"),
    code(TRAIN_CFG),
    code('''import json, os, time, torch
import unsloth
from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments, is_bfloat16_supported
from datasets import load_dataset
CKPT = f"{ROOT}/09_CHECKPOINTS/{RUN}"; RUNDIR = f"{ROOT}/08_TRAINING/{RUN}"
os.makedirs(CKPT, exist_ok=True); os.makedirs(RUNDIR, exist_ok=True)
cfg = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (str, int, float, bool))}
cfg["dataset_manifest"] = json.load(open(f"{DATASET}/manifest.json"))["files"] if os.path.exists(f"{DATASET}/manifest.json") else None
cfg["gpu"] = torch.cuda.get_device_name(0)
json.dump(cfg, open(f"{RUNDIR}/config.json", "w"), indent=1)

model, tok = FastLanguageModel.from_pretrained(BASE, max_seq_length=MAX_SEQ, load_in_4bit=True, dtype=None)
print("VRAM após carregar:", round(torch.cuda.max_memory_allocated()/1024**3, 2), "GB")'''),
    md("### Benchmark do modelo-base (uma vez por modelo-base; reutilizado depois)"),
    code('''from arcana.evaluate import run_benchmark, compare
def make_gen(m):
    FastLanguageModel.for_inference(m)
    def gen(system, q):
        msgs = [{"role":"system","content":system},{"role":"user","content":q}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", enable_thinking=False).to("cuda")
        out = m.generate(input_ids=ids, max_new_tokens=450, do_sample=False)  # greedy = reproducible eval
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    return gen
BASE_EVAL = f"{ROOT}/11_EVALUATION/base_{BASE.split('/')[-1]}_bench_v0.json"
if not os.path.exists(BASE_EVAL):
    base_rep = run_benchmark(make_gen(model), "benchmarks/arcana_bench_v0.jsonl", BASE_EVAL, label="base", meta={"model": BASE})
base_rep = json.load(open(BASE_EVAL)); print(base_rep["mean_score"], base_rep["by_category"])'''),
    code('''target = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
if TRAIN_EMBEDDINGS: target += ["embed_tokens","lm_head"]
model = FastLanguageModel.get_peft_model(model, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
            target_modules=target, use_gradient_checkpointing="unsloth", random_state=SEED)
ds = load_dataset("json", data_files={"train": f"{DATASET}/train.jsonl", "val": f"{DATASET}/val.jsonl"})
EOS = tok.eos_token
ds = ds.map(lambda b: {"text": [t + EOS for t in b["text"]]}, batched=True)
print(ds)'''),
    code('''args = UnslothTrainingArguments(
    output_dir=CKPT, per_device_train_batch_size=BATCH, gradient_accumulation_steps=GRAD_ACC,
    num_train_epochs=EPOCHS, max_steps=20 if SMOKE_TEST else MAX_STEPS,
    learning_rate=LR, embedding_learning_rate=EMB_LR, warmup_ratio=0.03, lr_scheduler_type="cosine",
    optim="adamw_8bit", weight_decay=0.0, fp16=not is_bfloat16_supported(), bf16=is_bfloat16_supported(),
    logging_steps=5, eval_strategy="steps", eval_steps=SAVE_STEPS, per_device_eval_batch_size=BATCH,
    save_strategy="steps", save_steps=SAVE_STEPS, save_total_limit=3, seed=SEED, report_to="none")
trainer = UnslothTrainer(model=model, tokenizer=tok, train_dataset=ds["train"], eval_dataset=ds["val"],
                         dataset_text_field="text", max_seq_length=MAX_SEQ, packing=True, args=args)
has_ckpt = any(d.startswith("checkpoint-") for d in os.listdir(CKPT))
t0 = time.time()
stats = trainer.train(resume_from_checkpoint=has_ckpt or None)
res = {"run": RUN, "smoke": SMOKE_TEST, "resumed": has_ckpt, "train_runtime_s": round(time.time()-t0,1),
       "peak_vram_gb": round(torch.cuda.max_memory_reserved()/1024**3, 2), "metrics": stats.metrics,
       "log_history": trainer.state.log_history}
ev = trainer.evaluate(); res["eval_loss"] = ev["eval_loss"]; res["perplexity"] = float(torch.exp(torch.tensor(ev["eval_loss"])))
json.dump(res, open(f"{RUNDIR}/result{'_smoke' if SMOKE_TEST else ''}.json","w"), indent=1, default=str)
print({k: res[k] for k in ("train_runtime_s","peak_vram_gb","eval_loss","perplexity")})'''),
    md("""**Smoke test feito?** Use `train_runtime_s/20` × passos totais para estimar a duração real e as unidades.
Só então ponha `SMOKE_TEST = False`, mude `RUN` e rode de novo as células de config → treino."""),
    code('''# Mesmo benchmark depois do treino + gate de promoção
rep = run_benchmark(make_gen(model), "benchmarks/arcana_bench_v0.jsonl", f"{ROOT}/11_EVALUATION/{RUN}_bench_v0.json", label=RUN, meta=cfg)
gate = compare(base_rep, rep); print(json.dumps(gate, indent=1))
json.dump(gate, open(f"{RUNDIR}/gate.json","w"), indent=1)'''),
    code('''# Salvar adaptador (sempre) — versão nova, nunca sobrescreve
out = f"{ROOT}/10_MODELS/{RUN}/lora"
model.save_pretrained(out); tok.save_pretrained(out); print("salvo", out)'''),
    md("""### Exportação (somente se `gate.promote == True`)
GGUF para Ollama e envio ao Hugging Face **privado**. Token: Colab → 🔑 Secrets → `HF_TOKEN` (nunca no código)."""),
    code('''EXPORT = False
if EXPORT:
    model.save_pretrained_gguf(f"{ROOT}/10_MODELS/{RUN}/gguf", tok, quantization_method="q4_k_m")
    from google.colab import userdata
    model.push_to_hub_gguf(f"ARCANA-8B-v1-GGUF", tok, quantization_method="q4_k_m", token=userdata.get("HF_TOKEN"), private=True)'''),
]

N03 = [
    md("""# ARCANA · 03 — Pipeline v2 (um botão: Executar tudo)
Etapas retomáveis com estado em `00_ADMIN/pipeline_state.json`: extração → auditoria de OCR → competição de OCR
(Chandra 2 / PaddleOCR-VL / Qwen3-VL / RapidOCR no **seu** acervo) → re-OCR com o vencedor → RAG → dataset CPT →
dados SFT verificados (vLLM) → avaliação do modelo-base → smoke test → **[aprovação de custo]** → CPT → SFT → avaliação + gate.
GPU recomendada: **A100** (L4 funciona com `load_in_4bit=true` nos configs). Rodar de novo continua de onde parou."""),
    code(COMMON_SETUP),
    code("""%%capture
!pip install -q vllm
!pip install -q unsloth
!pip install -q pymupdf python-docx ebooklib rapidocr onnxruntime sentence-transformers"""),
    code("""import os, glob, shutil
cands = ["/content/drive/MyDrive/ASTARON_RAW/01_RAW_DOCUMENTS", f"{ROOT}/01_RAW_DOCUMENTS"]
RAW = next(c for c in cands if os.path.isdir(c) and any(os.scandir(c))); os.environ["RAW"] = RAW
INV_SRC = "/content/drive/MyDrive/ASTARON_RAW/_inventory"
if not os.path.exists(f"{ROOT}/02_INVENTORY/catalog.jsonl") and os.path.exists(f"{INV_SRC}/catalog.jsonl"):
    for f in glob.glob(f"{INV_SRC}/*"): shutil.copy(f, f"{ROOT}/02_INVENTORY/")
print("RAW =", RAW, "| arquivos:", sum(len(f) for _, _, f in os.walk(RAW)))
!python -m arcana.pipeline --root "$ROOT" --raw "$RAW" status"""),
    code("""# Executa tudo o que pode rodar neste runtime; para sozinho antes do treino grande (precisa aprovação)
!python -m arcana.pipeline --root "$ROOT" --raw "$RAW" run"""),
    md("""### Aprovação de custo
Leia a estimativa do smoke test (horas × unidades/h mostradas pelo Colab) no output acima / `08_TRAINING/<run>/smoke.json`.
Só depois descomente e rode:"""),
    code("""# !python -m arcana.pipeline --root "$ROOT" --raw "$RAW" approve train_cpt
# !python -m arcana.pipeline --root "$ROOT" --raw "$RAW" approve train_sft
# !python -m arcana.pipeline --root "$ROOT" --raw "$RAW" run"""),
    code("""import json; print(json.dumps(json.load(open(f"{ROOT}/00_ADMIN/pipeline_state.json")), indent=1, ensure_ascii=False)[:6000])"""),
]


def main():
    out = Path(__file__).resolve().parents[1] / "notebooks"
    out.mkdir(exist_ok=True)
    for name, cells in [("00_diagnostico_colab.ipynb", N00), ("01_inventario_ocr_rag.ipynb", N01),
                        ("02_treino_arcana_8b_qlora.ipynb", N02), ("03_pipeline_v2.ipynb", N03)]:
        (out / name).write_text(json.dumps(nb(cells), ensure_ascii=False, indent=1), encoding="utf-8")
        print("wrote", out / name)


if __name__ == "__main__":
    main()
