"""Phase E — training runs (Colab GPU) as a script, not notebook cells: one JSON config per run.

Stages (separate runs, same LoRA adapter carried forward):
  cpt : continued pre-training on the corpus (packed raw text) -> domain vocabulary, style, facts.
  sft : instruction tuning on verified grounded data (RAFT + closed-book + abstention + OCR fix),
        loss only on assistant tokens. `base` may point to the CPT adapter dir to continue from it.

Run YAMLs (configs/runs/, arcana.runcfg) add: pinned base revision, WSD schedule, data_seed, and checkpoints pushed
to a private HF repo `ckpt-<run_id>` in the background at every save (resume with --resume-from-hub). JSON configs
keep their previous behaviour.

Properties: resumes from the last checkpoint automatically; eval every `eval_steps` with early stopping on
eval_loss; metrics streamed to <rundir>/metrics.jsonl; result.json with runtime, throughput, peak VRAM,
eval loss/perplexity, config and dataset hashes. Full fine-tuning of 8B does not fit one Colab GPU
(see DECISIONS.md) — this trains LoRA (bf16) or QLoRA (4-bit) adapters and says so in result.json.

    python -m arcana.train --config configs/train_cpt_v2.json --root $ROOT [--smoke 20]
    python -m arcana.train --run configs/runs/<run_id>.yaml --root $ROOT [--resume-from-hub] [--allow-unpinned]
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
    # added for run YAMLs; these defaults reproduce the previous behaviour of the JSON configs
    "lr_scheduler": "cosine", "wsd_decay_ratio": 0.1, "wsd_min_lr_ratio": 0.0, "max_grad_norm": 1.0,
    "optim": "adamw_8bit", "target_modules": None, "base_revision": None, "data_seed": None,
    "hub_ckpt_repo": None, "hub_keep_last": 0,
    # "epoch": one checkpoint per epoch, so the probe can pick the epoch with the best closed-book recall
    "save_strategy": "steps",
    # "probe": keep every checkpoint and deliver the last; arcana.probe then selects by closed-book QA accuracy on the
    # dev probe (eval_loss on unseen documents selects the model that memorised least — the round 1-9 mistake)
    "select_by": "eval_loss",
    # stop at the end of this epoch while the LR schedule still spans `epochs` (E1: epoch 1 of a 5-epoch cosine, so
    # the arm matches round-10 checkpoint-41); None = train all epochs (previous behaviour)
    "stop_after_epochs": None,
}
LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_cfg(path: str, root: str) -> dict:
    return finalize_cfg(json.loads(Path(path).read_text(encoding="utf-8")), root)


def load_run(path: str, root: str, allow_unpinned: bool = False) -> dict:
    """Run YAML (configs/runs/<run_id>.yaml) -> the same flat dict as a JSON config."""
    from arcana import runcfg

    return finalize_cfg(runcfg.to_train_cfg(runcfg.load(path, allow_unpinned=allow_unpinned, root=root)), root)


def finalize_cfg(raw: dict, root: str) -> dict:
    cfg = {**DEFAULTS, **raw}
    for k in ("dataset", "base", "ckpt_dir", "run_dir", "model_dir"):
        if isinstance(cfg.get(k), str):
            cfg[k] = cfg[k].replace("$ROOT", root)
    # rotating checkpoints may live on local disk ("ckpt_dir" in the config) when Drive quota is tight
    cfg["ckpt_dir"] = cfg.get("ckpt_dir") or f"{root}/09_CHECKPOINTS/{cfg['run']}"
    cfg["run_dir"] = cfg.get("run_dir") or f"{root}/08_TRAINING/{cfg['run']}"
    # the delivered adapter may live on local disk ("model_dir" in the config) when Drive is full; the round script
    # then backs it up to a private Hugging Face repo
    cfg["model_dir"] = cfg.get("model_dir") or f"{root}/10_MODELS/{cfg['run']}"
    return cfg


def wsd_lambda(total_steps: int, warmup_ratio: float, decay_ratio: float, min_lr_ratio: float = 0.0):
    """Warmup-stable-decay LR multiplier (MiniCPM; 02-continued-pretraining.md §2.3): linear warmup, constant,
    linear decay to `min_lr_ratio` over the last `decay_ratio` of the steps."""
    total = max(1, int(total_steps))
    warm = math.ceil(round(total * warmup_ratio, 6))  # round: 1000 * 0.03 must give 30, not 31
    decay = max(1, math.ceil(round(total * decay_ratio, 6)))
    stable_end = max(warm, total - decay)

    def f(step: int) -> float:
        if step < warm:
            return step / max(1, warm)
        if step < stable_end:
            return 1.0
        frac = min(1.0, (step - stable_end) / max(1, total - stable_end))
        return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - frac)
    return f


def should_stop_after_epoch(epoch: float | None, stop_after: float | None) -> bool:
    """True once training has completed `stop_after` epochs (epoch counters are floats, hence the tolerance)."""
    return stop_after is not None and epoch is not None and epoch >= stop_after - 1e-6


def precision_probe(model) -> dict:
    """What the frozen base actually runs in: weight dtypes and quantized linear class names (bitsandbytes Int8 /
    4-bit), so the training log shows bf16 vs int8 explicitly (E1 must reproduce round-10 precision)."""
    dtypes, qclasses = {}, {}
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if any(k in cls for k in ("Int8", "8bit", "4bit", "Params4bit")):
            qclasses[cls] = qclasses.get(cls, 0) + 1
        w = getattr(mod, "weight", None)
        if w is not None and "lora_" not in name:
            dtypes[str(w.dtype)] = dtypes.get(str(w.dtype), 0) + 1
    return {"weight_dtypes": dtypes, "quantized_modules": qclasses}


def hub_checkpoint_steps(files) -> list[int]:
    """Steps of complete checkpoints (with trainer_state.json) under checkpoints/ in a Hub repo file list."""
    out = set()
    for f in files:
        parts = f.split("/")
        if (len(parts) == 3 and parts[0] == "checkpoints" and parts[2] == "trainer_state.json"
                and parts[1].startswith("checkpoint-") and parts[1].rsplit("-", 1)[1].isdigit()):
            out.add(int(parts[1].rsplit("-", 1)[1]))
    return sorted(out)


def _assert_private(api, repo: str) -> None:
    if not api.model_info(repo).private:
        raise RuntimeError(f"checkpoint repo {repo} is not private: refusing to upload (rule 8)")


def fetch_hub_checkpoint(repo: str, ckpt_dir: str, token: str | None) -> str | None:
    """Download the newest complete checkpoint from the private Hub repo into ckpt_dir when it is newer than any
    complete local one. Incomplete local folders are moved aside, never deleted."""
    import shutil

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=token)
    if not api.repo_exists(repo):
        print(f"RESUME_FROM none (no hub repo {repo})", flush=True)
        return None
    _assert_private(api, repo)
    steps = hub_checkpoint_steps(api.list_repo_files(repo))
    if not steps:
        print(f"RESUME_FROM none (no checkpoint in {repo})", flush=True)
        return None
    local = [int(x.rsplit("-", 1)[1]) for x in glob.glob(f"{ckpt_dir}/checkpoint-*")
             if x.rsplit("-", 1)[1].isdigit() and Path(x, "trainer_state.json").exists()]
    s = steps[-1]
    dest = Path(ckpt_dir, f"checkpoint-{s}")
    if local and max(local) >= s:
        print(f"RESUME_FROM {max(local)} (local checkpoint is as new as the hub)", flush=True)
        return None
    if dest.exists():
        dest.rename(f"{dest}_incomplete_{int(time.time())}")
    tmp = Path(ckpt_dir, "_hub_download")
    snapshot_download(repo, allow_patterns=[f"checkpoints/checkpoint-{s}/*"], local_dir=str(tmp), token=token)
    src = tmp / "checkpoints" / f"checkpoint-{s}"
    if not (src / "trainer_state.json").exists():
        raise RuntimeError(f"hub checkpoint {repo}:checkpoints/checkpoint-{s} has no trainer_state.json")
    shutil.move(str(src), str(dest))
    print(f"RESUME_FROM {s} (downloaded from {repo})", flush=True)
    return str(dest)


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
        def fmt(r):
            # chat Q&A records (cpt_k2 --chat-qa) are rendered in the student's own chat template and trained with the
            # documents in one mixed stage (PIT / Knowledge-Instruct); plain records stay raw text + eos
            if "messages" in r:
                return {"text": tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False,
                                                        enable_thinking=False)}
            return {"text": r["text"] + eos}
    else:
        def fmt(r):
            return {"text": tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False,
                                                    enable_thinking=False)}
    tr = Dataset.from_list([fmt(r) for r in train])
    va = Dataset.from_list([fmt(r) for r in val]) if val else None
    return tr, va, len(train), sum(len(x["text"]) for x in tr)


def train(cfg: dict, smoke: int = 0, resume_from_hub: bool = False) -> dict:
    import torch
    import unsloth  # noqa: F401  (must be imported before transformers/trl)
    from transformers import TrainerCallback
    from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments, is_bfloat16_supported

    for k in ("ckpt_dir", "run_dir", "model_dir"):
        os.makedirs(cfg[k], exist_ok=True)
    Path(cfg["run_dir"], "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")

    load_kw = {"revision": cfg["base_revision"]} if cfg.get("base_revision") else {}
    model, tok = FastLanguageModel.from_pretrained(cfg["base"], max_seq_length=cfg["max_seq"],
                                                   load_in_4bit=cfg["load_in_4bit"], dtype=None, **load_kw)
    if hasattr(model, "peft_config"):  # continuing from a previous stage's adapter
        for n, p in model.named_parameters():
            p.requires_grad = "lora_" in n
        print("continuing adapter from", cfg["base"])
    else:
        target = list(cfg.get("target_modules") or LINEAR)
        if cfg["train_embeddings"]:
            target += ["embed_tokens", "lm_head"]
        model = FastLanguageModel.get_peft_model(model, r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
                                                 lora_dropout=cfg["lora_dropout"], target_modules=target,
                                                 use_gradient_checkpointing="unsloth", random_state=cfg["seed"])
    print(f"PRECISION_PROBE {json.dumps(precision_probe(model))}", flush=True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    tr, va, n_train, train_chars = build_datasets(cfg, tok)
    bf16 = is_bfloat16_supported()
    packing = cfg["packing"] and cfg["stage"] == "cpt"
    common = dict(output_dir=cfg["ckpt_dir"], per_device_train_batch_size=cfg["batch"],
                  gradient_accumulation_steps=cfg["grad_acc"], num_train_epochs=cfg["epochs"],
                  max_steps=smoke if smoke else cfg["max_steps"], learning_rate=cfg["lr"],
                  warmup_ratio=cfg["warmup_ratio"], weight_decay=cfg["weight_decay"],
                  # wsd: a LambdaLR replaces the scheduler below; "constant" is only the placeholder name
                  lr_scheduler_type="constant" if cfg["lr_scheduler"] == "wsd" else cfg["lr_scheduler"],
                  max_grad_norm=cfg["max_grad_norm"],
                  optim=cfg["optim"], bf16=bf16, fp16=not bf16, logging_steps=5, seed=cfg["seed"],
                  save_strategy=cfg["save_strategy"], save_steps=cfg["save_steps"], save_total_limit=cfg["save_total_limit"],
                  report_to="none")
    if cfg.get("data_seed") is not None:
        common["data_seed"] = cfg["data_seed"]
    if cfg["train_embeddings"]:
        common["embedding_learning_rate"] = cfg["emb_lr"]
    if va is not None and not smoke:
        common.update(eval_strategy="epoch" if cfg["save_strategy"] == "epoch" else "steps", eval_steps=cfg["eval_steps"],
                      per_device_eval_batch_size=cfg["batch"])
        if cfg["select_by"] == "eval_loss":  # legacy; the probe recipe keeps every checkpoint and picks by QA accuracy
            common.update(load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False)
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

    class HubCheckpoints(TrainerCallback):
        """Push every saved checkpoint to the private repo ckpt-<run_id> in the background (rule 8). One upload at a
        time: the next save waits for the previous upload, so uploads never pile up and local rotation never deletes
        a folder that is still being read. Privacy is asserted right before each commit. Only the newest
        `hub_keep_last` checkpoint folders stay in the repo head; older ones remain in the git history."""

        def __init__(self, repo, keep_last, token):
            from huggingface_hub import HfApi

            self.api, self.repo, self.keep, self.future = HfApi(token=token), repo, int(keep_last or 0), None
            self.api.create_repo(repo, private=True, exist_ok=True)
            _assert_private(self.api, repo)
            files = self.api.list_repo_files(repo)
            self.on_hub = sorted({int(f.split("/")[1].rsplit("-", 1)[1]) for f in files
                                  if f.startswith("checkpoints/checkpoint-") and f.count("/") >= 2
                                  and f.split("/")[1].rsplit("-", 1)[1].isdigit()})
            print(f"hub checkpoints -> {repo} (private; on hub: {self.on_hub or 'none'})", flush=True)

        def _push(self, step, folder):
            from huggingface_hub import CommitOperationAdd, CommitOperationDelete

            _assert_private(self.api, self.repo)
            ops = [CommitOperationAdd(path_in_repo=f"checkpoints/checkpoint-{step}/{f.relative_to(folder).as_posix()}",
                                      path_or_fileobj=str(f)) for f in sorted(folder.rglob("*")) if f.is_file()]
            for name in ("metrics.jsonl", "config.json"):  # small, still being appended: upload a snapshot
                p = Path(cfg["run_dir"], name)
                if p.exists():
                    ops.append(CommitOperationAdd(path_in_repo=f"run/{name}", path_or_fileobj=p.read_bytes()))
            names = sorted(set(self.on_hub) | {step})
            drop = names[:-self.keep] if self.keep > 0 else []
            ops += [CommitOperationDelete(path_in_repo=f"checkpoints/checkpoint-{s}/", is_folder=True) for s in drop]
            info = self.api.create_commit(self.repo, operations=ops, commit_message=f"{cfg['run']} checkpoint {step}")
            self.on_hub = [s for s in names if s not in drop]
            print(f"CKPT_PUSHED step={step} sha={info.oid}", flush=True)

        def wait(self):
            if self.future is not None:
                try:
                    self.future.result()
                except Exception as e:  # noqa: BLE001  keep training; the next save retries with a newer checkpoint
                    print(f"CKPT_PUSH_FAILED {type(e).__name__}: {e}", flush=True)
                self.future = None

        def on_save(self, a, state, control, **kw):
            if not state.is_world_process_zero:
                return
            folder = Path(a.output_dir, f"checkpoint-{state.global_step}")
            if not Path(folder, "trainer_state.json").exists():
                print(f"CKPT_PUSH_SKIPPED incomplete {folder}", flush=True)
                return
            self.wait()
            self.future = self.api.run_as_future(self._push, state.global_step, folder)

    hub_cb = None
    if cfg.get("hub_ckpt_repo") and not smoke:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN is required to push checkpoints to the private hub repo (rule 8)")
        hub_cb = HubCheckpoints(cfg["hub_ckpt_repo"], cfg["hub_keep_last"], token)

    class StopAfterEpochs(TrainerCallback):
        def on_epoch_end(self, a, state, control, **kw):
            if should_stop_after_epoch(state.epoch, cfg.get("stop_after_epochs")):
                print(f"STOP_AFTER_EPOCHS epoch={state.epoch} step={state.global_step} "
                      f"(schedule spans {cfg['epochs']} epochs)", flush=True)
                control.should_training_stop = True  # the epoch-end save still runs (save_strategy=epoch)

    eval_cb = EvalOnSave()
    cbs = [Log()] + ([hub_cb] if hub_cb else []) + ([StopAfterEpochs()] if cfg.get("stop_after_epochs") else [])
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
    if cfg["lr_scheduler"] == "wsd":
        from torch.optim.lr_scheduler import LambdaLR

        def _wsd_scheduler(num_training_steps, optimizer=None):
            if trainer.lr_scheduler is None:
                trainer.lr_scheduler = LambdaLR(optimizer or trainer.optimizer,
                                                wsd_lambda(num_training_steps, cfg["warmup_ratio"],
                                                           cfg["wsd_decay_ratio"], cfg["wsd_min_lr_ratio"]))
                trainer._created_lr_scheduler = True
                print(f"LR_SCHEDULER wsd steps={num_training_steps} warmup={cfg['warmup_ratio']} "
                      f"decay={cfg['wsd_decay_ratio']}", flush=True)
            return trainer.lr_scheduler
        trainer.create_scheduler = _wsd_scheduler  # instance override; Trainer calls self.create_scheduler

    # resume only from complete checkpoints; a save interrupted mid-way leaves a folder without trainer_state.json
    # (moved aside, never deleted)
    resume = None
    if not smoke and resume_from_hub and cfg.get("hub_ckpt_repo"):
        fetch_hub_checkpoint(cfg["hub_ckpt_repo"], cfg["ckpt_dir"], os.environ.get("HF_TOKEN"))
    if not smoke:
        for d in sorted((x for x in glob.glob(f"{cfg['ckpt_dir']}/checkpoint-*") if x.rsplit("-", 1)[1].isdigit()),
                       key=lambda x: int(x.rsplit("-", 1)[1])):
            if Path(d, "trainer_state.json").exists():
                resume = d
            else:
                Path(d).rename(f"{d}_incomplete_{int(time.time())}")
                print(f"moved incomplete checkpoint aside: {d}", flush=True)
    if resume and cfg.get("stop_after_epochs"):
        ep = json.loads(Path(resume, "trainer_state.json").read_text(encoding="utf-8")).get("epoch") or 0
        if ep >= cfg["stop_after_epochs"] - 1e-6:  # resuming would train past the stop (on_epoch_end fires later)
            print(f"STOP_AFTER_EPOCHS_ALREADY_DONE resume={resume} epoch={ep}", flush=True)
            return {"run": cfg["run"], "skipped": "stop_after_epochs already reached", "resume": resume, "epoch": ep}
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        out = trainer.train(resume_from_checkpoint=resume)
    finally:
        if hub_cb is not None:
            hub_cb.wait()  # last upload must finish before the process exits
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
        "run_yaml": cfg.get("_run_yaml"), "unpinned": cfg.get("_unpinned"), "base_revision": cfg.get("base_revision"),
        "lr_scheduler": cfg["lr_scheduler"], "stop_after_epochs": cfg.get("stop_after_epochs"), "seed": cfg["seed"], "data_seed": cfg.get("data_seed"),
        "ckpt_repo": cfg.get("hub_ckpt_repo"),
    }
    Path(cfg["run_dir"], "smoke.json" if smoke else "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if not smoke:
        # the delivered adapter is the one with the lowest eval_loss: the end of training, or the best
        # checkpoint if training went past it (overfitting). The last state is kept as lora_last next to
        # the checkpoints (local disk when ckpt_dir is local): Drive space is kept for the delivered adapter.
        model.save_pretrained(f"{cfg['ckpt_dir']}/lora_last")
        tok.save_pretrained(f"{cfg['ckpt_dir']}/lora_last")
        final_v = ev.get("eval_loss")
        if cfg["select_by"] == "eval_loss" and eval_cb.best is not None and final_v is not None and eval_cb.best[0] < final_v:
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
    ap.add_argument("--config", help="legacy JSON config (configs/train_*.json)")
    ap.add_argument("--run", help="run YAML (configs/runs/<run_id>.yaml)")
    ap.add_argument("--allow-unpinned", action="store_true", help="accept TODO-pin revisions (smoke tests only)")
    ap.add_argument("--resume-from-hub", action="store_true",
                    help="download the newest checkpoint from the private ckpt repo before resuming")
    ap.add_argument("--root", default=os.environ.get("ROOT", "."))
    ap.add_argument("--smoke", type=int, default=0, help="run N steps only, write smoke.json, save nothing")
    ap.add_argument("--estimate", help="smoke.json/result.json to project a full run from")
    ap.add_argument("--dataset")
    ap.add_argument("--units-per-hour", type=float)
    a = ap.parse_args(argv)
    if a.estimate:
        estimate(a.estimate, a.dataset, a.units_per_hour)
        return 0
    if bool(a.config) == bool(a.run):
        ap.error("pass exactly one of --config or --run")
    if a.run:
        cfg = load_run(a.run, a.root, a.allow_unpinned)
        if cfg.get("_unpinned") and not a.smoke:
            ap.error("unpinned revisions are only allowed with --smoke (rule 1)")
    else:
        cfg = load_cfg(a.config, a.root)
    train(cfg, a.smoke, resume_from_hub=a.resume_from_hub)
    return 0


if __name__ == "__main__":
    sys.exit(main())
