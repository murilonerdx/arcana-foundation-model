"""Preflight (CLAUDE.md rule 2): cheap CPU checks on the Colab VM before any GPU time is spent.

Every check prints `OK`, `WARN` or `FAIL <marker>` with the reason; the run ends with `PREFLIGHT_OK ...` (exit 0)
or `PREFLIGHT_FAIL ...` (exit = code of the first failure, see docs/training/06-infra.md §5). Network/GPU libraries
are imported lazily, so the module itself only needs the standard library + PyYAML.

    python -m arcana.preflight --run configs/runs/<run_id>.yaml --root $ROOT --units-per-hour <rate from Colab UI> \\
        [--budget-json budget.json] [--allow-unpinned] [--offline] [--no-gpu] [--drive /content/drive]

`--offline` downgrades Hub checks to warnings (local development only; a real launch needs HF_TOKEN to assert
the private checkpoint repo). `--no-gpu` downgrades the GPU check (CPU-only dry run of the other checks).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

CODES = {"PREFLIGHT_CONFIG": 10, "PREFLIGHT_TOKEN": 11, "PREFLIGHT_MISSING": 12, "PREFLIGHT_GPU": 14,
         "PREFLIGHT_DISK": 15, "PREFLIGHT_PRIVACY": 16, "BUDGET_BLOCK": 17, "PREFLIGHT_NO_GATE": 18,
         "DRIVE_FULL": 3}


@dataclass
class Report:
    fails: list[tuple[str, str]] = field(default_factory=list)
    warns: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    def ok(self, msg: str) -> None:
        print(f"OK   {msg}", flush=True)

    def warn(self, msg: str) -> None:
        self.warns.append(msg)
        print(f"WARN {msg}", flush=True)

    def fail(self, marker: str, msg: str) -> None:
        self.fails.append((marker, msg))
        print(f"FAIL {marker} {msg}", flush=True)

    @property
    def exit_code(self) -> int:
        return CODES.get(self.fails[0][0], 1) if self.fails else 0


def _is_todo(v) -> bool:
    return v is None or (isinstance(v, str) and v.upper().startswith("TODO"))


def check_files(rep: Report, cfg: dict) -> None:
    d = Path(cfg["data"]["path"])
    for name, required in (("train.jsonl", True), ("val.jsonl", False), ("manifest.json", False)):
        p = d / name
        if p.is_file() and p.stat().st_size > 0:
            rep.ok(f"dataset {p} ({p.stat().st_size / 1e6:.1f} MB)")
        elif required:
            rep.fail("PREFLIGHT_MISSING", str(p))
        else:
            rep.warn(f"dataset file missing or empty: {p}")
    exp = cfg["data"].get("expected_train_tokens")
    man = d / "manifest.json"
    if exp and man.is_file():
        got = json.loads(man.read_text(encoding="utf-8")).get("train_tokens")
        if got is None:
            rep.warn("manifest.json has no train_tokens; cannot check expected_train_tokens")
        elif abs(got - exp) > 0.02 * exp:
            rep.fail("PREFLIGHT_MISSING", f"data drift: manifest train_tokens {got} vs expected {exp} (> 2 %)")
        else:
            rep.ok(f"train_tokens {got} within 2 % of expected {exp}")
    for p in cfg.get("inputs") or []:
        q = Path(p)
        if q.exists() and (q.is_dir() or q.stat().st_size > 0):
            rep.ok(f"input {q}")
        else:
            rep.fail("PREFLIGHT_MISSING", str(q))


def check_gate(rep: Report, cfg: dict) -> None:
    g = cfg.get("gate") or {}
    missing = [k for k in ("bench_test", "bench_dev", "baseline", "metric", "rule", "no_regression",
                           "decision_if_fail") if _is_todo(g.get(k))]
    if missing:
        rep.fail("PREFLIGHT_NO_GATE", f"gate fields not set: {missing}")
        return
    for k in ("bench_test", "bench_dev"):
        p = Path(g[k])
        if not (p.is_file() and p.stat().st_size > 0):
            rep.fail("PREFLIGHT_MISSING", f"gate.{k} {p}")
    rep.ok(f"gate written: {g['rule']} vs {g['baseline']}; no_regression {sorted(g['no_regression'])}")


def check_budget(rep: Report, cfg: dict, units_per_hour: float | None, budget_json: str | None) -> None:
    b = dict(cfg.get("budget") or {})
    if units_per_hour:
        b["units_per_hour"] = units_per_hour
    if budget_json:
        est = json.loads(Path(budget_json).read_text(encoding="utf-8"))
        if est.get("run_id") not in (None, cfg["run_id"]):
            rep.fail("BUDGET_BLOCK", f"{budget_json} is for run {est.get('run_id')}, not {cfg['run_id']}")
            return
        b["est_gpu_hours"] = est.get("gpu_hours", b.get("est_gpu_hours"))
        b["throughput_tokens_per_s"] = b.get("throughput_tokens_per_s") or est.get("tokens_per_s")
        b.setdefault("est_gpu_hours_upper", (est.get("gpu_hours_range") or [None, None])[1])
    need = [k for k in ("units_per_hour", "throughput_tokens_per_s", "max_gpu_hours", "est_gpu_hours")
            if not isinstance(b.get(k), (int, float)) or b.get(k) <= 0]
    if need:
        rep.fail("BUDGET_BLOCK", f"budget fields not filled: {need} (run arcana.budget; rate from the Colab UI)")
        return
    upper = b.get("est_gpu_hours_upper") or b["est_gpu_hours"]
    if upper > b["max_gpu_hours"]:
        rep.fail("BUDGET_BLOCK", f"estimate {upper} h > max_gpu_hours {b['max_gpu_hours']}")
        return
    units = round(b["est_gpu_hours"] * b["units_per_hour"], 1)
    rep.info.update(est_h=b["est_gpu_hours"], est_units=units)
    rep.ok(f"budget est {b['est_gpu_hours']} h x {b['units_per_hour']} u/h = {units} units "
           f"(cap {b['max_gpu_hours']} h)")


def _free_gb(path: str) -> float | None:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(str(p)).free / 1024 ** 3
    except OSError:
        return None


def check_disk(rep: Report, cfg: dict, drive: str) -> None:
    b = cfg["budget"]
    free = _free_gb(cfg["checkpoint"]["local_dir"])
    if free is None:
        rep.warn("could not read local disk free space")
    elif free < b["min_local_disk_gb"]:
        rep.fail("PREFLIGHT_DISK", f"local disk {free:.1f} GB free < {b['min_local_disk_gb']} GB")
    else:
        rep.ok(f"local disk {free:.1f} GB free")
    if not Path(drive).exists():
        rep.warn(f"Drive not mounted at {drive}; skipping the Drive free-space check")
        return
    free_mb = shutil.disk_usage(drive).free / 1024 ** 2
    if free_mb < b["min_drive_free_mb"]:
        rep.fail("DRIVE_FULL", f"Drive {free_mb:.0f} MB free < {b['min_drive_free_mb']} MB")
    else:
        rep.ok(f"Drive {free_mb:.0f} MB free")


def gpu_info() -> tuple[str, float] | None:
    """(name, total GB) of GPU 0, via torch if importable, else nvidia-smi; None when no GPU."""
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return p.name, p.total_memory / 1024 ** 3
    except ImportError:
        pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    name, mib = (x.strip() for x in out[0].split(",", 1))
    return name, float(mib) / 1024


def gpu_matches(name: str, gb: float, allowed: list[str]) -> bool:
    """'A100-80GB' matches 'NVIDIA A100-SXM4-80GB' and 'NVIDIA A100 80GB PCIe': same family, VRAM >= the size
    named (torch reports ~79.2 GiB for an 80 GB card, so 5% slack)."""
    import re

    for want in allowed:
        m = re.match(r"([A-Za-z]+\d+)(?:-(\d+)GB)?$", want.strip())
        if not m:
            continue
        fam, size = m.group(1).lower(), m.group(2)
        if fam in name.lower().replace(" ", "") and (size is None or gb >= 0.95 * int(size)):
            return True
    return False


def check_gpu(rep: Report, cfg: dict, soft: bool) -> None:
    b = cfg["budget"]
    gi = gpu_info()
    bad = rep.warn if soft else (lambda m: rep.fail("PREFLIGHT_GPU", m))
    if gi is None:
        bad("no GPU visible (torch / nvidia-smi)")
        return
    name, gb = gi
    rep.info["gpu"] = name
    allowed = b.get("gpu_allowed") or ([b["gpu_expected"]] if b.get("gpu_expected") else [])
    if allowed and not gpu_matches(name, gb, allowed):
        bad(f"{name} {gb:.1f} GB is not one of {allowed}")
    elif gb < b["min_vram_gb"]:
        bad(f"{name} {gb:.1f} GB < min_vram_gb {b['min_vram_gb']}")
    else:
        rep.ok(f"GPU {name} {gb:.1f} GB")


def check_hub(rep: Report, cfg: dict, offline: bool) -> None:
    soft = rep.warn if offline else None
    try:
        from huggingface_hub import HfApi
        try:
            from huggingface_hub.errors import (
                HfHubHTTPError,
                RepositoryNotFoundError,
                RevisionNotFoundError,
            )
        except ImportError:  # older huggingface_hub
            from huggingface_hub.utils import (
                HfHubHTTPError,
                RepositoryNotFoundError,
                RevisionNotFoundError,
            )
    except ImportError:
        (soft or (lambda m: rep.fail("PREFLIGHT_TOKEN", m)))("huggingface_hub not installed")
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        (soft or (lambda m: rep.fail("PREFLIGHT_TOKEN", m)))(
            "HF_TOKEN not set: cannot check pins or assert the private checkpoint repo")
        return
    api = HfApi(token=token)
    try:
        who = api.whoami()
        rep.ok(f"HF token for {who.get('name')}")
    except Exception as e:  # noqa: BLE001  network or auth: reported, never swallowed
        (soft or (lambda m: rep.fail("PREFLIGHT_TOKEN", m)))(f"whoami failed: {type(e).__name__}: {e}")
        return

    m, p, d = cfg["model"], cfg["pins"], cfg["data"]
    targets = [("model", m["base_repo"], p["base_revision"])]
    if m.get("init_adapter_repo"):
        targets.append(("model", m["init_adapter_repo"], p.get("init_adapter_revision")))
    if d.get("hf_repo"):
        targets.append(("dataset", d["hf_repo"], p.get("dataset_revision")))
    for kind, repo, rev in targets:
        rev_q = None if _is_todo(rev) else rev
        try:
            (api.model_info if kind == "model" else api.dataset_info)(repo, revision=rev_q)
            rep.ok(f"{kind} {repo}@{rev_q or 'main'} reachable" + ("" if rev_q else " (UNPINNED)"))
        except (RepositoryNotFoundError, RevisionNotFoundError) as e:
            rep.fail("PREFLIGHT_MISSING", f"{kind} {repo}@{rev_q or 'main'}: {type(e).__name__}")
        except (HfHubHTTPError, OSError) as e:
            rep.warn(f"{kind} {repo} not checked (network): {type(e).__name__}")

    create = not rep.fails  # only create (private) repos once every earlier check passed
    for key, repo in (("checkpoint.hub_repo", cfg["checkpoint"]["hub_repo"]),
                      ("outputs.adapter_repo", cfg["outputs"].get("adapter_repo"))):
        if not repo:
            continue
        try:
            if create:
                api.create_repo(repo, private=True, exist_ok=True)
            elif not api.repo_exists(repo):
                rep.warn(f"{key} {repo} does not exist; not created because earlier checks failed")
                continue
            if not api.model_info(repo).private:
                rep.fail("PREFLIGHT_PRIVACY", f"{key} {repo} is NOT private")
                continue
            rep.ok(f"{key} {repo} private")
            if key == "checkpoint.hub_repo":
                steps = sorted(int(f.split("/")[1].rsplit("-", 1)[1]) for f in api.list_repo_files(repo)
                               if f.startswith("checkpoints/checkpoint-") and f.endswith("/trainer_state.json"))
                rep.info["resume"] = steps[-1] if steps else "none"
        except Exception as e:  # noqa: BLE001  any failure here blocks the launch
            rep.fail("PREFLIGHT_PRIVACY", f"{key} {repo}: {type(e).__name__}: {e}")


def run(cfg_path: str, *, root: str | None = None, allow_unpinned: bool = False, offline: bool = False,
        no_gpu: bool = False, drive: str = "/content/drive", units_per_hour: float | None = None,
        budget_json: str | None = None) -> Report:
    from arcana import runcfg

    rep = Report()
    try:
        cfg = runcfg.load(cfg_path, allow_unpinned=allow_unpinned, root=root)
    except runcfg.RunConfigError as e:
        rep.fail("PREFLIGHT_CONFIG", str(e))
        return rep
    rep.info["run"] = cfg["run_id"]
    if cfg["_unpinned"]:
        rep.warn(f"unpinned revisions allowed ({runcfg.unpinned_fields(cfg)}): smoke tests only")
    rep.ok(f"run config {cfg_path} valid")
    check_gate(rep, cfg)
    check_budget(rep, cfg, units_per_hour, budget_json)
    check_files(rep, cfg)
    check_disk(rep, cfg, drive)
    check_gpu(rep, cfg, soft=no_gpu)
    check_hub(rep, cfg, offline)
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Preflight checks for a run YAML (no GPU work)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", default=os.environ.get("ROOT"))
    ap.add_argument("--allow-unpinned", action="store_true")
    ap.add_argument("--offline", action="store_true", help="Hub checks become warnings (local dev only)")
    ap.add_argument("--no-gpu", action="store_true", help="GPU check becomes a warning")
    ap.add_argument("--drive", default="/content/drive")
    ap.add_argument("--units-per-hour", type=float, help="rate read from the Colab UI this session")
    ap.add_argument("--budget-json", help="output of arcana.budget --write")
    a = ap.parse_args(argv)
    rep = run(a.run, root=a.root, allow_unpinned=a.allow_unpinned, offline=a.offline, no_gpu=a.no_gpu,
              drive=a.drive, units_per_hour=a.units_per_hour, budget_json=a.budget_json)
    i = rep.info
    if rep.fails:
        print(f"PREFLIGHT_FAIL run={i.get('run')} fails={len(rep.fails)} first={rep.fails[0][0]} "
              f"warns={len(rep.warns)}")
    else:
        print(f"PREFLIGHT_OK run={i.get('run')} gpu={i.get('gpu')} est_h={i.get('est_h')} "
              f"est_units={i.get('est_units')} resume={i.get('resume', 'unknown')} warns={len(rep.warns)}")
    return rep.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
