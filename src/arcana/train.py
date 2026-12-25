"""Phase E — training runs (Colab GPU) as a script, not notebook cells: one JSON config per run.

Stages (separate runs, same LoRA adapter carried forward):
  cpt : continued pre-training on the corpus (packed raw text) -> domain vocabulary, style, facts.
  sft : instruction tuning on verified grounded data (RAFT + closed-book + abstention + OCR fix),
        loss only on assistant tokens. `base` may point to the CPT adapter dir to continue from it.

Properties: resumes from the last checkpoint automatically; eval every `eval_steps` with early stopping on
eval_loss; metrics streamed to <rundir>/metrics.jsonl; result.json with runtime, throughput, peak VRAM,
eval loss/perplexity, config and dataset hashes. Full fine-tuning of 8B does not fit one Colab GPU
(see DECISIONS.md) — this trains LoRA (bf16) or QLoRA (4-bit) adapters and says so in result.json.

    python -m arcana.train --config configs/train_cpt_v2.json --root $ROOT [--smoke 20]
    python -m arcana.train --estimate $ROOT/08_TRAINING/<run>/result.json --dataset $ROOT/07_DATASETS/cpt_v2 \
        --units-per-hour <rate shown by Colab>
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

DEFAULTS = {
    "stage": "cpt", "base": "unsloth/Qwen3-8B", "load_in_4bit": False, "max_seq": 4096,
    "lora_r": 64, "lora_alpha": 64, "lora_dropout": 0.0, "train_embeddings": False,
    "lr": 1e-4, "emb_lr": 1e-5, "batch": 4, "grad_acc": 4, "epochs": 1, "max_steps": -1,
    "warmup_ratio": 0.03, "weight_decay": 0.01, "eval_steps": 100, "save_steps": 100, "save_total_limit": 2,
    "early_stopping_patience": 3, "seed": 3407, "packing": True, "max_eval_records": 400,
}


def load_cfg(path: str, root: str) -> dict:
    cfg = {**DEFAULTS, **json.loads(Path(path).read_text(encoding="utf-8"))}
    for k in ("dataset", "base"):
        if isinstance(cfg.get(k), str):
            cfg[k] = cfg[k].replace("$ROOT", root)
    # rotating checkpoints may live on local disk ("ckpt_dir" in the config) when Drive quota is tight
    cfg["ckpt_dir"] = cfg.get("ckpt_dir") or f"{root}/09_CHECKPOINTS/{cfg['run']}"
    cfg["run_dir"] = f"{root}/08_TRAINING/{cfg['run']}"
    # the delivered adapter may live on local disk ("model_dir" in the config) when Drive is full; the round script
    # then backs it up to a private Hugging Face repo
    cfg["model_dir"] = cfg.get("model_dir") or f"{root}/10_MODELS/{cfg['run']}"
    return cfg


def read_jsonl(p: str) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def build_datasets(cfg: dict, tok):
    from datasets import Dataset

    d = Path(cfg["dataset"])
    train = read_jsonl(str(d / "train.jsonl"))
    val_p = d / "val.jsonl"
    val = read_jsonl(str(val_p))[: cfg["max_eval_records"]] if val_p.exists() else []
    eos = tok.eos_token
    if cfg["stage"] == "cpt":
        fmt = lambda r: {"text": r["text"] + eos}  # noqa: E731
    else:
        def fmt(r):
            return {"text": tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False,
                                                    enable_thinking=False)}
    tr = Dataset.from_list([fmt(r) for r in train])
    va = Dataset.from_list([fmt(r) for r in val]) if val else None
    return tr, va, len(train), sum(len(x["text"]) for x in tr)


def train(cfg: dict, smoke: int = 0) -> dict:
    import torch
    import unsloth  # noqa: F401  (must be imported before transformers/trl)
    from transformers import TrainerCallback
    from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments, is_bfloat16_supported

    for k in ("ckpt_dir", "run_dir", "model_dir"):
        os.makedirs(cfg[k], exist_ok=True)
    Path(cfg["run_dir"], "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")

    model, tok = FastLanguageModel.from_pretrained(cfg["base"], max_seq_length=cfg["max_seq"],
                                                   load_in_4bit=cfg["load_in_4bit"], dtype=None)
    if hasattr(model, "peft_config"):  # continuing from a previous stage's adapter
        for n, p in model.named_parameters():
            p.requires_grad = "lora_" in n
        print("continuing adapter from", cfg["base"])
    else:
        target = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        if cfg["train_embeddings"]:
            target += ["embed_tokens", "lm_head"]
        model = FastLanguageModel.get_peft_model(model, r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
                                                 lora_dropout=cfg["lora_dropout"], target_modules=target,
                                                 use_gradient_checkpointing="unsloth", random_state=cfg["seed"])
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    tr, va, n_train, train_chars = build_datasets(cfg, tok)
    bf16 = is_bfloat16_supported()
    packing = cfg["packing"] and cfg["stage"] == "cpt"
    common = dict(output_dir=cfg["ckpt_dir"], per_device_train_batch_size=cfg["batch"],
                  gradient_accumulation_steps=cfg["grad_acc"], num_train_epochs=cfg["epochs"],
                  max_steps=smoke if smoke else cfg["max_steps"], learning_rate=cfg["lr"],
                  warmup_ratio=cfg["warmup_ratio"], lr_scheduler_type="cosine", weight_decay=cfg["weight_decay"],
                  optim="adamw_8bit", bf16=bf16, fp16=not bf16, logging_steps=5, seed=cfg["seed"],
                  save_strategy="steps", save_steps=cfg["save_steps"], save_total_limit=cfg["save_total_limit"],
                  report_to="none")
    if cfg["train_embeddings"]:
        common["embedding_learning_rate"] = cfg["emb_lr"]
    if va is not None and not smoke:
        common.update(eval_strategy="steps", eval_steps=cfg["eval_steps"], per_device_eval_batch_size=cfg["batch"],
                      load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False)
    data_kw = dict(dataset_text_field="text", max_seq_length=cfg["max_seq"], packing=packing, dataset_num_proc=4)
    try:  # recent TRL: dataset options live in the config
        args = UnslothTrainingArguments(**common, **data_kw)
        trainer_kw = {}
    except TypeError:
        args = UnslothTrainingArguments(**common)
        trainer_kw = data_kw

    metrics_f = open(Path(cfg["run_dir"]) / "metrics.jsonl", "a", encoding="utf-8")

    class Log(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            if logs:
                metrics_f.write(json.dumps({"step": state.global_step, "t": round(time.time()), **logs}) + "\n")
                metrics_f.flush()

    class Patience(TrainerCallback):
        """Early stopping on eval_loss. Not transformers' EarlyStoppingCallback: that one is an ExportableState and
        Unsloth's training loop rebuilds TrainerState without it, so the first checkpoint save raised
        KeyError: 'EarlyStoppingCallback' (2026-12-25, transformers 5.18 + unsloth 2026.12.16)."""
        def __init__(self, patience):
            self.patience, self.best, self.bad, self.seen = patience, None, 0, set()

        def on_evaluate(self, a, state, control, metrics=None, **kw):
            v = (metrics or {}).get("eval_loss")
            # one vote per step: the native periodic eval and EvalOnSave can both evaluate the same step
            # (round 3 stopped at step 600 after a single worse eval, 2026-12-25)
            if v is None or state.global_step in self.seen:
                return
            self.seen.add(state.global_step)
            if self.best is None or v < self.best - 1e-4:
                self.best, self.bad = v, 0
            else:
                self.bad += 1
                if self.bad >= self.patience:
                    print(f"early stop: eval_loss did not improve for {self.bad} evals (best {self.best:.4f})",
                          flush=True)
                    control.should_training_stop = True

    class EvalOnSave(TrainerCallback):
        """Unsloth's patched training loop never runs the periodic evaluation (measured 2026-12-25: args had
        eval_strategy=steps/eval_steps=100, yet no eval_loss was logged by step 215). Evaluate at every checkpoint
        save instead, so eval_loss is tracked and Patience can stop the run."""
        trainer = None
        best = None  # (eval_loss, step)

        def on_save(self, a, state, control, **kw):
            if self.trainer is not None:
                m = self.trainer.evaluate()
                v = m.get("eval_loss")
                print(f"eval @ step {state.global_step}: eval_loss={v}", flush=True)
                if v is not None and (self.best is None or v < self.best[0]):
                    # keep the best adapter outside the rotating checkpoints (save_total_limit deletes old ones)
                    self.best = (v, state.global_step)
                    self.trainer.model.save_pretrained(f"{cfg['ckpt_dir']}/lora_best")
                    tok.save_pretrained(f"{cfg['ckpt_dir']}/lora_best")

    eval_cb = EvalOnSave()
    cbs = [Log()]
    if va is not None and not smoke:
        cbs.append(eval_cb)
        if cfg["early_stopping_patience"]:
            cbs.append(Patience(cfg["early_stopping_patience"]))
    trainer = UnslothTrainer(model=model, tokenizer=tok, train_dataset=tr, eval_dataset=va if not smoke else None,
                             args=args, callbacks=cbs, **trainer_kw)
    if cfg["stage"] == "sft":  # loss only on assistant answers
        from unsloth.chat_templates import train_on_responses_only

        tpl = tok.chat_template or ""
        if "<|start_header_id|>" in tpl:  # Llama 3.x
            parts = ("<|start_header_id|>user<|end_header_id|>\n\n", "<|start_header_id|>assistant<|end_header_id|>\n\n")
        else:  # Qwen (ChatML)
            parts = ("<|im_start|>user\n", "<|im_start|>assistant\n")
        trainer = train_on_responses_only(trainer, instruction_part=parts[0], response_part=parts[1])
    eval_cb.trainer = trainer

    # resume only from complete checkpoints; a save interrupted mid-way leaves a folder without trainer_state.json
    # (moved aside, never deleted)
    resume = None
    if not smoke:
        for d in sorted((x for x in glob.glob(f"{cfg['ckpt_dir']}/checkpoint-*") if x.rsplit("-", 1)[1].isdigit()),
                       key=lambda x: int(x.rsplit("-", 1)[1])):
            if Path(d, "trainer_state.json").exists():
                resume = d
            else:
                Path(d).rename(f"{d}_incomplete_{int(time.time())}")
                print(f"moved incomplete checkpoint aside: {d}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = trainer.train(resume_from_checkpoint=resume)
    dt = time.time() - t0
    ev = trainer.evaluate() if (va is not None and not smoke) else {}
    steps = out.global_step
    tokens_per_step = cfg["batch"] * cfg["grad_acc"] * cfg["max_seq"]
    res = {
        "run": cfg["run"], "stage": cfg["stage"], "smoke_test": bool(smoke),
        "method": ("QLoRA 4-bit" if cfg["load_in_4bit"] else "LoRA bf16") + " adapters — NOT full fine-tuning",
        "trainable_params": trainable, "total_params": total, "gpu": torch.cuda.get_device_name(0),
        "steps": steps, "runtime_s": round(dt, 1), "s_per_step": round(dt / max(steps, 1), 2),
        "approx_tokens_per_s": round(steps * tokens_per_step / dt) if packing else None,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2),
        "train_loss": out.training_loss, "eval": ev,
        "eval_perplexity": round(math.exp(ev["eval_loss"]), 3) if ev.get("eval_loss") else None,
        "train_records": n_train, "train_chars": train_chars, "resumed": resume,
        "dataset_manifest": json.loads((Path(cfg["dataset"]) / "manifest.json").read_text(encoding="utf-8")).get("files")
        if (Path(cfg["dataset"]) / "manifest.json").exists() else None,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    Path(cfg["run_dir"], "smoke.json" if smoke else "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if not smoke:
        # the delivered adapter is the one with the lowest eval_loss: the end of training, or the best
        # checkpoint if training went past it (overfitting). The last state is kept as lora_last next to
        # the checkpoints (local disk when ckpt_dir is local): Drive space is kept for the delivered adapter.
        model.save_pretrained(f"{cfg['ckpt_dir']}/lora_last")
        tok.save_pretrained(f"{cfg['ckpt_dir']}/lora_last")
        final_v = ev.get("eval_loss")
        if eval_cb.best is not None and final_v is not None and eval_cb.best[0] < final_v:
            import shutil
            shutil.copytree(f"{cfg['ckpt_dir']}/lora_best", f"{cfg['model_dir']}/lora", dirs_exist_ok=True)
            res["delivered"] = {"adapter": "best", "step": eval_cb.best[1], "eval_loss": eval_cb.best[0],
                                "final_eval_loss": final_v}
        else:
            model.save_pretrained(f"{cfg['model_dir']}/lora")
            tok.save_pretrained(f"{cfg['model_dir']}/lora")
            res["delivered"] = {"adapter": "last", "eval_loss": final_v}
        Path(cfg["run_dir"], "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return res


def estimate(result_path: str, dataset: str, units_per_hour: float | None, max_seq: int | None = None) -> dict:
    """Project full-run time/cost from a measured smoke test. Uses chars/3.6 as a token proxy (stated)."""
    r = json.loads(Path(result_path).read_text(encoding="utf-8"))
    cfg = json.loads(Path(result_path).with_name("config.json").read_text(encoding="utf-8"))
    chars = sum(len(json.loads(l).get("text") or json.dumps(json.loads(l).get("messages")))
                for l in open(Path(dataset) / "train.jsonl", encoding="utf-8"))
    tokens = chars / 3.6
    per_step = cfg["batch"] * cfg["grad_acc"] * (max_seq or cfg["max_seq"])
    steps = math.ceil(tokens * cfg["epochs"] / per_step)
    hours = steps * r["s_per_step"] / 3600
    est = {"approx_train_tokens": int(tokens), "tokens_per_step": per_step, "steps": steps,
           "s_per_step_measured": r["s_per_step"], "gpu": r["gpu"], "hours": round(hours, 2),
           "compute_units": round(hours * units_per_hour, 1) if units_per_hour else "pass --units-per-hour",
           "note": "token count approximated as chars/3.6; packing assumed (SFT without packing is slower)"}
    print(json.dumps(est, indent=1))
    return est


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--root", default=os.environ.get("ROOT", "."))
    ap.add_argument("--smoke", type=int, default=0, help="run N steps only, write smoke.json, save nothing")
    ap.add_argument("--estimate", help="smoke.json/result.json to project a full run from")
    ap.add_argument("--dataset")
    ap.add_argument("--units-per-hour", type=float)
    a = ap.parse_args(argv)
    if a.estimate:
        estimate(a.estimate, a.dataset, a.units_per_hour)
        return 0
    train(load_cfg(a.config, a.root), a.smoke)
    return 0


if __name__ == "__main__":
    sys.exit(main())
