"""Run configs (CLAUDE.md rule 1): one YAML per run in configs/runs/<run_id>.yaml.

Loads and validates a run YAML (strict schema: unknown keys and missing required keys are errors), checks the run id
naming rule and that pins are real commit shas, and converts it to the flat dict `arcana.train` already consumes
(the same keys as configs/train_*.json), so the trainer has a single code path.

    python -m arcana.runcfg configs/runs/<run_id>.yaml [--allow-unpinned] [--root $ROOT]   # validate + print

PyYAML is required (preinstalled on Colab). The schema is documented in configs/runs/README.md.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SCHEMA_VERSION = 1
TODO_PIN = "TODO-pin"

# arcana-<base>-<stage>-<data>-<adapter><r>-s<seed>[-<ablation>]; hyphen is the separator, so fields use [a-z0-9_.]
RUN_ID_RE = re.compile(
    r"^arcana-(?P<base>[a-z0-9_.]+)-(?P<stage>cpt|sft|dpo|grpo)-(?P<data>[a-z0-9_.]+)"
    r"-(?P<adapter>[a-z]+)(?P<r>\d+)-s(?P<seed>\d+)(?:-(?P<ablation>[a-z0-9_.]+))?$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
ADAPTER_TYPES = {"lora": "lora", "qlora": "qlora", "dora": "dora"}

# section -> {key: required?}. Anything not listed is rejected.
SCHEMA: dict[str, dict[str, bool]] = {
    "_top": {"schema_version": True, "run_id": True, "round": True, "purpose": True, "parent_run": False,
             "model": True, "pins": True, "adapter": True, "data": True, "optim": True, "eval": True,
             "checkpoint": True,
             "repro": True, "outputs": True, "budget": True, "gate": True, "inputs": False, "notes": False},
    "model": {"base_repo": True, "init_adapter_repo": False, "load_in_4bit": True, "max_seq": True},
    "pins": {"base_revision": True, "init_adapter_revision": False, "dataset_revision": False},
    "adapter": {"type": True, "r": True, "alpha": True, "dropout": True, "target_modules": True,
                "train_embeddings": True, "embedding_lr": False},
    "data": {"stage": True, "name": True, "path": True, "hf_repo": False, "packing": True,
             "max_eval_records": False, "expected_train_tokens": False},
    "optim": {"optimizer": True, "lr": True, "scheduler": True, "warmup_ratio": True, "wsd_decay_ratio": False,
              "wsd_min_lr_ratio": False, "weight_decay": True, "max_grad_norm": True, "per_device_batch": True,
              "grad_acc": True, "epochs": True, "max_steps": False, "stop_after_epochs": False},
    "eval": {"eval_steps": True, "early_stopping_patience": True, "select_by": False},
    "checkpoint": {"save_steps": True, "save_total_limit": True, "local_dir": True, "hub_repo": True,
                   "hub_keep_last": False, "save_strategy": False},
    "repro": {"seed": True, "data_seed": True},
    "outputs": {"run_dir": True, "model_dir": True, "adapter_repo": False},
    "budget": {"gpu_expected": True, "units_per_hour": True, "throughput_tokens_per_s": True,
               "chars_per_token": False, "max_gpu_hours": True, "est_gpu_hours": True, "est_units": False,
               "min_vram_gb": True, "min_local_disk_gb": True, "min_drive_free_mb": True,
               "eval_hours": False, "bench_hours": False, "teacher_hours": False, "setup_hours": False,
               "gpu_allowed": False},
    "gate": {"bench_test": True, "bench_dev": True, "baseline": True, "metric": True, "rule": True,
             "no_regression": True, "decision_if_fail": True, "notes": False},
}
SCHEDULERS = {"cosine", "linear", "constant", "wsd"}
OPTIMIZERS = {"adamw_8bit", "adamw_torch", "paged_adamw_8bit"}
NO_REGRESSION_REQUIRED = ("held_out", "tools", "pt_br", "safety", "general")


class RunConfigError(ValueError):
    """Run YAML is invalid. The message lists every problem found."""


def _yaml():
    try:
        import yaml
    except ImportError as e:  # pragma: no cover - environment dependent
        raise RunConfigError("PyYAML is required to read run configs (pip install pyyaml; it is preinstalled on "
                             "Colab)") from e
    return yaml


def parse_run_id(run_id: str) -> dict | None:
    m = RUN_ID_RE.match(run_id or "")
    if not m or len(run_id) > 80:
        return None
    return m.groupdict()


def is_unpinned(rev) -> bool:
    return not (isinstance(rev, str) and SHA_RE.match(rev))


def _subst(obj, mapping: dict[str, str]):
    """Expand ${run_id} (and $ROOT when given) in every string of the config."""
    if isinstance(obj, str):
        for k, v in mapping.items():
            obj = obj.replace(k, v)
        return obj
    if isinstance(obj, list):
        return [_subst(x, mapping) for x in obj]
    if isinstance(obj, dict):
        return {k: _subst(v, mapping) for k, v in obj.items()}
    return obj


def validate(cfg: dict, *, filename: str | None = None, allow_unpinned: bool = False) -> list[str]:
    """Return a list of problems (empty = valid)."""
    errs: list[str] = []
    if not isinstance(cfg, dict):
        return ["top level must be a mapping"]
    for section, keys in SCHEMA.items():
        node = cfg if section == "_top" else cfg.get(section)
        where = "top level" if section == "_top" else section
        if section != "_top" and not isinstance(node, dict):
            if SCHEMA["_top"].get(section):
                errs.append(f"missing section: {section}")
            continue
        for k in node:
            if k not in keys:
                errs.append(f"unknown key in {where}: {k}")
        for k, req in keys.items():
            if req and k not in node:
                errs.append(f"missing required key in {where}: {k}")
    if errs:
        return errs

    if cfg["schema_version"] != SCHEMA_VERSION:
        errs.append(f"schema_version must be {SCHEMA_VERSION}")
    rid = cfg["run_id"]
    parts = parse_run_id(rid)
    if parts is None:
        errs.append(f"run_id {rid!r} does not match arcana-<base>-<stage>-<data>-<adapter><r>-s<seed>[-ablation] "
                    "(lower case, <= 80 chars)")
    else:
        if parts["stage"] != cfg["data"]["stage"]:
            errs.append(f"run_id stage {parts['stage']!r} != data.stage {cfg['data']['stage']!r}")
        if int(parts["r"]) != cfg["adapter"]["r"]:
            errs.append(f"run_id rank {parts['r']} != adapter.r {cfg['adapter']['r']}")
        if parts["adapter"] != cfg["adapter"]["type"]:
            errs.append(f"run_id adapter {parts['adapter']!r} != adapter.type {cfg['adapter']['type']!r}")
        if int(parts["seed"]) != cfg["repro"]["seed"]:
            errs.append(f"run_id seed {parts['seed']} != repro.seed {cfg['repro']['seed']}")
        dname = str(cfg["data"]["name"]).replace("_", "")
        if not dname.endswith(parts["data"].replace("_", "")):
            errs.append(f"run_id data {parts['data']!r} does not match data.name {cfg['data']['name']!r}")
    if filename is not None and Path(filename).stem != rid:
        errs.append(f"file name {Path(filename).name!r} must be {rid}.yaml")

    a, o, d, m = cfg["adapter"], cfg["optim"], cfg["data"], cfg["model"]
    if a["type"] not in ADAPTER_TYPES:
        errs.append(f"adapter.type must be one of {sorted(ADAPTER_TYPES)}")
    if (a["type"] == "qlora") != bool(m["load_in_4bit"]):
        errs.append("adapter.type qlora <=> model.load_in_4bit true")
    for k in ("r", "alpha"):
        if not isinstance(a[k], int) or a[k] <= 0:
            errs.append(f"adapter.{k} must be a positive integer")
    if not isinstance(a["target_modules"], list) or not a["target_modules"]:
        errs.append("adapter.target_modules must be a non-empty list")
    if a["train_embeddings"] and a.get("embedding_lr") is None:
        errs.append("adapter.embedding_lr is required when train_embeddings is true")
    if d["stage"] not in ("cpt", "sft", "dpo", "grpo"):
        errs.append("data.stage must be cpt|sft|dpo|grpo")
    if d["stage"] not in ("cpt", "sft"):
        errs.append(f"data.stage {d['stage']!r} is not supported by arcana.train yet")
    if o["scheduler"] not in SCHEDULERS:
        errs.append(f"optim.scheduler must be one of {sorted(SCHEDULERS)}")
    if o["scheduler"] == "wsd":
        r = o.get("wsd_decay_ratio")
        if not isinstance(r, (int, float)) or not 0 < r < 1:
            errs.append("optim.wsd_decay_ratio in (0, 1) is required for the wsd scheduler")
        if r is not None and isinstance(r, (int, float)) and o["warmup_ratio"] + r >= 1:
            errs.append("optim.warmup_ratio + optim.wsd_decay_ratio must be < 1")
    if o["optimizer"] not in OPTIMIZERS:
        errs.append(f"optim.optimizer must be one of {sorted(OPTIMIZERS)}")
    for k in ("lr", "epochs", "per_device_batch", "grad_acc"):
        if not isinstance(o[k], (int, float)) or o[k] <= 0:
            errs.append(f"optim.{k} must be > 0")
    if cfg["checkpoint"].get("save_strategy") not in (None, "steps", "epoch"):
        errs.append("checkpoint.save_strategy must be steps|epoch")
    if cfg["eval"].get("select_by") not in (None, "eval_loss", "probe"):
        errs.append("eval.select_by must be eval_loss|probe")
    sae = o.get("stop_after_epochs")
    if sae is not None and cfg["checkpoint"].get("save_strategy") != "epoch":
        errs.append("optim.stop_after_epochs needs checkpoint.save_strategy: epoch (the arm is the epoch-end save)")
    if sae is not None and (not isinstance(sae, (int, float)) or not 0 < sae <= o["epochs"]):
        errs.append("optim.stop_after_epochs must be in (0, optim.epochs]")

    if not allow_unpinned:
        for name in unpinned_fields(cfg):
            errs.append(f"{name} must be a 40-char commit sha (not {TODO_PIN!r} or a branch); pass "
                        "--allow-unpinned only for smoke tests")

    hub = str(cfg["checkpoint"]["hub_repo"]).replace("${run_id}", str(rid))
    if not isinstance(hub, str) or not hub.endswith(f"/ckpt-{rid}"):
        errs.append(f"checkpoint.hub_repo must be <org>/ckpt-{rid} (rule 8)")

    g = cfg["gate"]
    nr = g.get("no_regression") or {}
    if not isinstance(nr, dict):
        errs.append("gate.no_regression must be a mapping of family -> max allowed drop")
    else:
        for fam in NO_REGRESSION_REQUIRED:
            if fam not in nr:
                errs.append(f"gate.no_regression must cover {fam!r} (rule 3)")
    if g.get("decision_if_fail") not in ("no decision", "reject"):
        errs.append("gate.decision_if_fail must be 'no decision' or 'reject'")
    return errs


def load(path: str, *, allow_unpinned: bool = False, root: str | None = None) -> dict:
    """Read + validate a run YAML; returns the config with ${run_id} (and $ROOT if given) expanded."""
    raw = _yaml().safe_load(Path(path).read_text(encoding="utf-8"))
    errs = validate(raw, filename=path, allow_unpinned=allow_unpinned)
    if errs:
        raise RunConfigError(f"{path}: " + "; ".join(errs))
    mapping = {"${run_id}": raw["run_id"]}
    if root is not None:
        mapping["$ROOT"] = root
    cfg = _subst(raw, mapping)
    cfg["_source"] = str(path)
    cfg["_unpinned"] = bool(unpinned_fields(cfg))
    return cfg


def unpinned_fields(cfg: dict) -> list[str]:
    """Names of the revision pins that are not commit shas."""
    m, d, p = cfg["model"], cfg["data"], cfg["pins"]
    pins = [("pins.base_revision", p["base_revision"])]
    if m.get("init_adapter_repo"):
        pins.append(("pins.init_adapter_revision", p.get("init_adapter_revision")))
    if d.get("hf_repo"):
        pins.append(("pins.dataset_revision", p.get("dataset_revision")))
    return [name for name, rev in pins if is_unpinned(rev)]


def to_train_cfg(cfg: dict) -> dict:
    """Flatten a validated run config into the dict arcana.train consumes (same keys as configs/train_*.json)."""
    m, a, d, o, e, c, r, out = (cfg[k] for k in ("model", "adapter", "data", "optim", "eval", "checkpoint",
                                                  "repro", "outputs"))
    p = cfg["pins"]
    if m.get("init_adapter_repo"):  # continue an existing adapter: Unsloth loads its base from adapter_config
        base, base_rev = m["init_adapter_repo"], p.get("init_adapter_revision")
    else:
        base, base_rev = m["base_repo"], p["base_revision"]
    flat = {
        "run": cfg["run_id"], "stage": d["stage"], "base": base,
        "base_revision": None if is_unpinned(base_rev) else base_rev,
        "load_in_4bit": bool(m["load_in_4bit"]), "max_seq": m["max_seq"],
        "lora_r": a["r"], "lora_alpha": a["alpha"], "lora_dropout": a["dropout"],
        "target_modules": list(a["target_modules"]), "train_embeddings": bool(a["train_embeddings"]),
        "emb_lr": a.get("embedding_lr") if a.get("embedding_lr") is not None else 1e-5,
        "dataset": d["path"], "packing": bool(d["packing"]), "max_eval_records": d.get("max_eval_records", 400),
        "optim": o["optimizer"], "lr": o["lr"], "lr_scheduler": o["scheduler"], "warmup_ratio": o["warmup_ratio"],
        "wsd_decay_ratio": o.get("wsd_decay_ratio", 0.1), "wsd_min_lr_ratio": o.get("wsd_min_lr_ratio", 0.0),
        "weight_decay": o["weight_decay"], "max_grad_norm": o["max_grad_norm"], "batch": o["per_device_batch"],
        "grad_acc": o["grad_acc"], "epochs": o["epochs"], "max_steps": o.get("max_steps", -1),
        "stop_after_epochs": o.get("stop_after_epochs"),
        "eval_steps": e["eval_steps"], "early_stopping_patience": e["early_stopping_patience"],
        "save_steps": c["save_steps"], "save_total_limit": c["save_total_limit"], "ckpt_dir": c["local_dir"],
        "hub_ckpt_repo": c["hub_repo"], "hub_keep_last": c.get("hub_keep_last", 0),
        "seed": r["seed"], "data_seed": r["data_seed"],
        "run_dir": out["run_dir"], "model_dir": out["model_dir"],
        **({"save_strategy": c["save_strategy"]} if c.get("save_strategy") else {}),
        **({"select_by": e["select_by"]} if e.get("select_by") else {}),
        "_run_yaml": cfg.get("_source"), "_unpinned": cfg.get("_unpinned", False),
        "_gate": cfg["gate"], "_budget": cfg["budget"],
    }
    return flat


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Validate a run YAML and print the resolved trainer config")
    ap.add_argument("run")
    ap.add_argument("--allow-unpinned", action="store_true", help="accept TODO-pin revisions (smoke tests only)")
    ap.add_argument("--root", default=None, help="expand $ROOT in paths")
    a = ap.parse_args(argv)
    try:
        cfg = load(a.run, allow_unpinned=a.allow_unpinned, root=a.root)
    except RunConfigError as err:
        print(f"RUNCFG_INVALID {err}")
        return 10
    print(json.dumps(to_train_cfg(cfg), indent=1, default=str))
    print(f"RUNCFG_OK run={cfg['run_id']} unpinned={cfg['_unpinned']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
