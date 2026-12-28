"""Run config, budget, preflight (pure parts), ledger and the WSD schedule. Pure Python: no network, no GPU.
Run: python -m pytest tests/test_runcfg_budget.py -q"""
import copy
import json
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arcana import budget, ledger, preflight, runcfg  # noqa: E402
from arcana.train import finalize_cfg, hub_checkpoint_steps, wsd_lambda  # noqa: E402

DRAFT = ROOT / "configs" / "runs" / "arcana-qwen3_8b-cpt-k2-lora128-s42.yaml"
SHA = "0123456789abcdef0123456789abcdef01234567"


def raw_draft() -> dict:
    return yaml.safe_load(DRAFT.read_text(encoding="utf-8"))


def write_cfg(tmp_path: Path, cfg: dict) -> Path:
    p = tmp_path / f"{cfg['run_id']}.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


# --- run id -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("rid", ["arcana-qwen3_8b-cpt-k2-lora128-s42", "arcana-qwen3_14b-sft-v4-qlora64-s3407",
                                 "arcana-qwen3_8b-cpt-k2-lora64-s42-rslora"])
def test_run_id_valid(rid):
    assert runcfg.parse_run_id(rid) is not None


@pytest.mark.parametrize("rid", ["arcana-8b-v4-cpt-lora-r64", "Arcana-qwen3_8b-cpt-k2-lora128-s42",
                                 "arcana-qwen3_8b-cpt-k2-lora-s42", "arcana-qwen3_8b-xxx-k2-lora128-s42", ""])
def test_run_id_invalid(rid):
    assert runcfg.parse_run_id(rid) is None


def test_run_id_parts():
    p = runcfg.parse_run_id("arcana-qwen3_8b-cpt-k2-lora128-s42-rslora")
    assert p == {"base": "qwen3_8b", "stage": "cpt", "data": "k2", "adapter": "lora", "r": "128", "seed": "42",
                 "ablation": "rslora"}


# --- validation ---------------------------------------------------------------------------------------------

def test_draft_refused_while_unpinned():
    with pytest.raises(runcfg.RunConfigError, match="commit sha"):
        runcfg.load(str(DRAFT))


def test_draft_loads_unpinned_for_smoke():
    cfg = runcfg.load(str(DRAFT), allow_unpinned=True, root="/R")
    assert cfg["_unpinned"] is True
    assert cfg["data"]["path"] == "/R/07_DATASETS/cpt_k2"
    assert cfg["checkpoint"]["hub_repo"] == "arcana-foundation/ckpt-arcana-qwen3_8b-cpt-k2-lora128-s42"
    assert set(runcfg.unpinned_fields(cfg)) == {"pins.base_revision", "pins.dataset_revision"}


def test_pinned_config_valid(tmp_path):
    raw = raw_draft()
    raw["pins"].update(base_revision=SHA, dataset_revision=SHA)
    cfg = runcfg.load(str(write_cfg(tmp_path, raw)))
    assert cfg["_unpinned"] is False


def _errs(mutate):
    raw = raw_draft()
    mutate(raw)
    return runcfg.validate(raw, filename=f"{raw['run_id']}.yaml", allow_unpinned=True)


def test_validate_draft_clean():
    assert _errs(lambda r: None) == []


@pytest.mark.parametrize("mutate,needle", [
    (lambda r: r["optim"].update(typo_lr=1), "unknown key in optim: typo_lr"),
    (lambda r: r["adapter"].pop("alpha"), "missing required key in adapter: alpha"),
    (lambda r: r.pop("gate"), "missing section: gate"),
    (lambda r: r["adapter"].update(r=64), "run_id rank 128 != adapter.r 64"),
    (lambda r: r["repro"].update(seed=7), "run_id seed"),
    (lambda r: r["data"].update(stage="sft"), "run_id stage"),
    (lambda r: r["checkpoint"].update(hub_repo="arcana-foundation/other"), "checkpoint.hub_repo"),
    (lambda r: r["gate"]["no_regression"].pop("safety"), "'safety'"),
    (lambda r: r["gate"].update(decision_if_fail="promote"), "decision_if_fail"),
    (lambda r: r["optim"].update(scheduler="wsd", wsd_decay_ratio=None), "wsd_decay_ratio"),
    (lambda r: r["model"].update(load_in_4bit=True), "qlora"),
    (lambda r: r["adapter"].update(embedding_lr=None), "embedding_lr"),
])
def test_validate_errors(mutate, needle):
    errs = _errs(mutate)
    assert any(needle in e for e in errs), errs


def test_filename_must_match(tmp_path):
    p = tmp_path / "wrong.yaml"
    p.write_text(DRAFT.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(runcfg.RunConfigError, match="file name"):
        runcfg.load(str(p), allow_unpinned=True)


# --- conversion to the trainer dict ------------------------------------------------------------------------

def test_to_train_cfg_matches_recipe():
    flat = finalize_cfg(runcfg.to_train_cfg(runcfg.load(str(DRAFT), allow_unpinned=True, root="/R")), "/R")
    assert flat["run"] == "arcana-qwen3_8b-cpt-k2-lora128-s42"
    assert flat["stage"] == "cpt" and flat["base"] == "Qwen/Qwen3-8B"
    assert flat["base_revision"] is None  # TODO-pin is never passed to from_pretrained
    assert (flat["lora_r"], flat["lora_alpha"]) == (128, 256)
    assert flat["train_embeddings"] is True and flat["emb_lr"] == pytest.approx(1e-5)
    assert flat["lr_scheduler"] == "wsd" and flat["wsd_decay_ratio"] == pytest.approx(0.10)
    assert (flat["seed"], flat["data_seed"]) == (42, 42)
    assert flat["early_stopping_patience"] == 0
    assert flat["ckpt_dir"] == "/content/ckpt/arcana-qwen3_8b-cpt-k2-lora128-s42"
    assert flat["run_dir"] == "/R/08_TRAINING/arcana-qwen3_8b-cpt-k2-lora128-s42"
    assert flat["hub_ckpt_repo"].endswith("/ckpt-arcana-qwen3_8b-cpt-k2-lora128-s42")
    assert flat["dataset"] == "/R/07_DATASETS/cpt_k2"


def test_legacy_json_defaults_unchanged():
    cfg = finalize_cfg(json.loads((ROOT / "configs" / "train_cpt_v4.json").read_text(encoding="utf-8")), "/R")
    assert cfg["lr_scheduler"] == "cosine" and cfg["optim"] == "adamw_8bit"
    assert cfg["hub_ckpt_repo"] is None and cfg["data_seed"] is None and cfg["base_revision"] is None
    assert cfg["dataset"] == "/R/07_DATASETS/cpt_k1"
    assert cfg["run_dir"] == "/R/08_TRAINING/arcana-8b-v4-cpt-lora-r64"


# --- WSD and hub helpers -----------------------------------------------------------------------------------

def test_wsd_shape():
    f = wsd_lambda(1000, 0.03, 0.10)
    assert f(0) == 0.0
    assert f(15) == pytest.approx(0.5)
    assert f(30) == 1.0 and f(899) == 1.0
    assert f(950) == pytest.approx(0.5)
    assert f(1000) == 0.0
    g = wsd_lambda(1000, 0.03, 0.10, min_lr_ratio=0.1)
    assert g(1000) == pytest.approx(0.1)


def test_hub_checkpoint_steps():
    files = ["checkpoints/checkpoint-100/trainer_state.json", "checkpoints/checkpoint-100/adapter_model.safetensors",
             "checkpoints/checkpoint-200/adapter_model.safetensors",  # incomplete: no trainer_state
             "checkpoints/checkpoint-300/trainer_state.json", "run/metrics.jsonl", "README.md"]
    assert hub_checkpoint_steps(files) == [100, 300]


# --- budget ------------------------------------------------------------------------------------------------

def _dataset(tmp_path: Path) -> Path:
    d = tmp_path / "ds"
    d.mkdir()
    rows = [{"text": "a" * 290}, {"text": "b" * 290},
            {"messages": [{"role": "user", "content": "x" * 10}, {"role": "assistant", "content": "y" * 9}]}]
    (d / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    return d


def test_count_chars(tmp_path):
    n, chars = budget.count_chars(str(_dataset(tmp_path)))
    assert n == 3 and chars == 290 + 290 + 10 + 1 + 9


def test_estimate_math():
    r = budget.estimate(29_000_000, 2, 5000.0, 13.1, tokens_per_step=65536, extra_hours={"bench": 0.5, "x": None})
    assert r["train_hours"] == pytest.approx(58_000_000 / 5000 / 3600, abs=1e-3)
    assert r["gpu_hours"] == pytest.approx(r["train_hours"] + 0.5, abs=1e-3)
    assert r["gpu_hours_range"] == [pytest.approx(r["gpu_hours"] * 0.8, abs=1e-3),
                                    pytest.approx(r["gpu_hours"] * 1.2, abs=1e-3)]
    assert r["units"] == pytest.approx(r["gpu_hours"] * 13.1, abs=0.1)
    assert r["steps"] == -(-58_000_000 // 65536)


def test_estimate_requires_throughput():
    with pytest.raises(ValueError):
        budget.estimate(1000, 1, 0)


def test_throughput_from_real_leaderboard():
    m = budget.throughput_from_leaderboard("cpt_v4", str(ROOT / "results" / "leaderboard.json"), epochs=2)
    assert m["steps"] == 68 and m["runtime_s"] == pytest.approx(998.5)
    assert m["tokens_per_s"] == pytest.approx(68 * 65536 / 998.5, abs=0.1)
    assert "implied_chars_per_token" in m


def test_throughput_unknown_key(tmp_path):
    p = tmp_path / "lb.json"
    p.write_text(json.dumps({"train": {}}), encoding="utf-8")
    with pytest.raises(KeyError):
        budget.throughput_from_leaderboard("nope", str(p))


def test_budget_cli(tmp_path, capsys):
    out = tmp_path / "b.json"
    rc = budget.main(["--dataset", str(_dataset(tmp_path)), "--epochs", "2", "--tokens-per-sec", "100",
                      "--units-per-hour", "10", "--write", str(out)])
    assert rc == 0
    assert "BUDGET_OK" in capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8"))["records"] == 3


def test_budget_cli_refuses_without_throughput(tmp_path, capsys):
    assert budget.main(["--dataset", str(_dataset(tmp_path)), "--epochs", "1"]) == 2
    assert "BUDGET_REFUSED" in capsys.readouterr().out


# --- preflight (pure checks) -------------------------------------------------------------------------------

def _loaded():
    return runcfg.load(str(DRAFT), allow_unpinned=True, root="/R")


def test_preflight_budget_block_empty_fails():
    rep = preflight.Report()
    preflight.check_budget(rep, _loaded(), None, None)
    assert rep.fails and rep.fails[0][0] == "BUDGET_BLOCK"
    assert rep.exit_code == 17


def test_preflight_budget_block_filled(tmp_path):
    cfg = copy.deepcopy(_loaded())
    cfg["budget"].update(throughput_tokens_per_s=4400, est_gpu_hours=5.0)
    rep = preflight.Report()
    preflight.check_budget(rep, cfg, 13.1, None)
    assert not rep.fails and rep.info["est_units"] == pytest.approx(65.5)
    est = tmp_path / "b.json"
    est.write_text(json.dumps({"run_id": cfg["run_id"], "gpu_hours": 7.5, "gpu_hours_range": [6.0, 9.0]}),
                   encoding="utf-8")
    rep2 = preflight.Report()
    preflight.check_budget(rep2, cfg, 13.1, str(est))
    assert rep2.fails and "max_gpu_hours" in rep2.fails[0][1]  # upper 9.0 h > cap 8.0 h


def test_preflight_gate_bench_missing():
    rep = preflight.Report()
    preflight.check_gate(rep, _loaded())  # bench v3 files do not exist yet
    assert any(m == "PREFLIGHT_MISSING" for m, _ in rep.fails)


def test_preflight_missing_dataset():
    rep = preflight.Report()
    preflight.check_files(rep, _loaded())
    assert rep.fails[0][0] == "PREFLIGHT_MISSING" and rep.exit_code == 12


# --- ledger ------------------------------------------------------------------------------------------------

def test_ledger_append_and_read(tmp_path):
    p = tmp_path / "l.jsonl"
    e = ledger.append("arcana-x", "A100-SXM4-80GB", 13.1, 1.0, None, "units unknown", path=p, date="2026-12-27",
                      hours_source="timestamps")
    assert e["units"] is None and e["hours_source"] == "timestamps"
    ledger.append("arcana-y", "L4", None, None, None, "nothing measured", path=p)
    rows = ledger.read(p)
    assert [r["run_id"] for r in rows] == ["arcana-x", "arcana-y"]


def test_ledger_rejects_bad_values(tmp_path):
    with pytest.raises(ValueError):
        ledger.append("arcana-x", "A100", -1, 1, 1, "n", path=tmp_path / "l.jsonl")
    with pytest.raises(ValueError):
        ledger.append("arcana-x", "A100", 1, 1, 1, "", path=tmp_path / "l.jsonl")


def test_repo_ledger_is_valid_jsonl():
    rows = ledger.read(ROOT / "results" / "compute_ledger.jsonl")
    r9 = [r for r in rows if r["run_id"] == "arcana-8b-v4-cpt-lora-r64"]
    assert r9 and r9[0]["units_per_hour"] == 13.1 and r9[0]["gpu_type"] == "A100-SXM4-80GB"
