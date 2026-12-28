"""E1 pieces: calibration v2, bleed metric, gate, self-replay builders, stop_after_epochs. Pure Python, no GPU."""
import json
import random

from arcana import e1, selfreplay
from arcana.e0 import calibration_report
from arcana.e0_post import corruption_tag
from arcana.train import should_stop_after_epoch

ITEMS = [
    {"id": "a", "question": "Quem escreveu a obra?", "gold": "Segundo a tradição, Agrippa escreveu em 1533 a obra."},
    {"id": "b", "question": "Quem traduziu o texto?", "gold": "O texto foi traduzido por Ficino em 1471 para Cosimo."},
    {"id": "c", "question": "Que autor citou?", "gold": "Isso foi citado por Agrippa e por Ficino na época."},
    {"id": "d", "question": "Liste.", "gold": "1) Primeiro item. 2) Segundo item com Ficino."},
]


# ---------------------------------------------------------------- calibration v2

def test_spans_skip_sentence_start_and_list_index():
    ref = "Segundo a tradição, Agrippa escreveu. 1) Item 1533"
    assert [w for _, _, w in e1.name_spans(ref)] == ["Agrippa"]
    assert [ref[s:e] for s, e in e1.number_spans(ref)] == ["1533"]


def test_entity_pool_needs_two_references():
    assert e1.entity_pool(ITEMS) == ["Agrippa", "Ficino"]
    assert e1.entity_pool(ITEMS, aliases={"Ficino"}) == ["Ficino"]


def test_swap_v2_only_valid_corruptions():
    rnd = random.Random(0)
    pool = e1.entity_pool(ITEMS)
    for it in ITEMS * 20:
        got = e1.swap_fact_v2(it["gold"], it["question"], pool, rnd)
        if got is None:
            continue
        bad, _kind = got
        assert bad != it["gold"]
        assert corruption_tag(it["gold"], bad) in ("number", "name"), (it["gold"], bad)


def test_calibration_set_v2_rows_and_report():
    rows = e1.calibration_set_v2(ITEMS, 10, 42)
    kinds = [r["kind"] for r in rows]
    assert kinds.count("gold") == kinds.count("swapped") == kinds.count("preamble") > 0
    for r in rows:
        r["verdict"] = {"correct": 0 if r["kind"] == "swapped" else 2, "halluc": 0}
    rep = calibration_report(rows)
    assert rep["gold_vs_swapped_accuracy"] == 1.0 and rep["preamble_flip_rate"] == 0.0


# ---------------------------------------------------------------- bleed

BENCH = [{"id": f"x{i}", "question": "O que é o Corpus Hermeticum?", "gold": "Textos gregos atribuídos a Hermes."}
         for i in range(40)] + [{"id": "eno", "question": "Quem recebeu as chaves enoquianas?", "gold": "John Dee."}]


def test_eligibility_uses_full_list_flag_uses_narrow_list():
    idx = {i["id"]: i for i in BENCH}
    assert not e1.bleed_eligible(idx["eno"]) and e1.bleed_eligible(idx["x0"])
    assert not e1.has_bleed_v2("crucial para a magia enoquiana")  # system-prompt echo is not bleed
    assert e1.has_bleed_term("crucial para a magia enoquiana")
    assert e1.has_bleed_v2("Dee aprendeu com Crowley") and e1.has_bleed_v2("as Chaves Enoquianas")
    rows = [{"id": "eno", "answer": "Dee"}, {"id": "x0", "answer": "Kelley"}]
    assert e1.bleed_flags(rows, idx) == {"x0": 1}


def test_bleedcheck_v2_passes_on_separating_models():
    base = [{"id": i["id"], "answer": "texto grego, magia enoquiana"} for i in BENCH]
    ck = [{"id": i["id"], "answer": "Dee e Kelley" if k % 2 else "texto"} for k, i in enumerate(BENCH)]
    rep = e1.bleedcheck(base, ck, BENCH, ["x1", "x2"], 0.05, 2000, 42)
    assert rep["V1_base_rate"] == 0.0 and rep["V2_passed"] and rep["passed"]
    assert rep["V3_hits"] == ["x1"] and rep["descriptive_full_lexicon_rate"]["base"] == 1.0
    assert not e1.bleedcheck(ck, ck, BENCH, [], 0.05, 2000, 42)["passed"]


# ---------------------------------------------------------------- gate and drift

G = {"gate": {"q1_min_lower": -0.05, "q2a_min_lower": 0.0, "q2b_min_lower": -0.05, "q3_max_upper": 0.05}}
ci = lambda lo, hi: {"n": 100, "mean": (lo + hi) / 2, "ci95": [lo, hi]}


def test_gate_outcomes():
    good = (ci(-0.01, 0.03), ci(0.02, 0.1), ci(-0.03, 0.02), ci(-0.02, 0.01))
    assert e1.gate(G, True, *good)["verdict"] == "replay_effective_0.30"
    assert e1.gate(G, False, *good)["verdict"] == "no_decision"
    assert e1.gate(G, True, good[0], ci(-0.01, 0.05), *good[2:])["verdict"].startswith("replay_not_mechanism")
    assert e1.gate(G, True, ci(-0.08, 0.0), *good[1:])["verdict"].startswith("tradeoff")
    bad_q3 = (*good[:3], ci(0.0, 0.08))
    assert e1.gate(G, True, *bad_q3)["verdict"] == "partial_next_share_0.50"
    out = e1.gate(G, True, *bad_q3, bleed_valid=False)
    assert out["verdict"] == "replay_effective_0.30" and out["q3_gated"] is False


def test_identity_rate():
    new = [{"id": "a", "answer": "x "}, {"id": "b", "answer": "y"}]
    old = [{"id": "a", "answer": "x"}, {"id": "b", "answer": "z"}]
    assert e1.identity_rate(new, old) == {"n": 2, "identity": 0.5}


# ---------------------------------------------------------------- self-replay builders

def test_keep_prompt_filters():
    assert selfreplay.keep_prompt("Como faço um bolo de cenoura fofo e simples em casa?") == (True, "ok")
    assert selfreplay.keep_prompt("oi tudo bem")[1] == "length"
    assert selfreplay.keep_prompt("Explique o que é astrologia e como funciona o mapa natal hoje")[1] == "esoteric_terms"
    code = "```\nimport os\ndef f():\n    return 1\n```\nfix this please now ok"
    assert selfreplay.keep_prompt(code)[1] == "code_only"


def test_first_turn_and_order():
    rows = [{"message_id": "1", "parent_id": None, "role": "prompter", "lang": "en", "text": "Hello there"},
            {"message_id": "2", "parent_id": "1", "role": "assistant", "lang": "en", "text": "x"},
            {"message_id": "3", "parent_id": None, "role": "prompter", "lang": "pt-BR", "text": "Olá"},
            {"message_id": "4", "parent_id": None, "role": "prompter", "lang": "de", "text": "Hallo"},
            {"message_id": "5", "parent_id": None, "role": "prompter", "lang": "en", "text": "hello  there",
             "deleted": False}]
    p = selfreplay.first_turn_prompts(rows)
    assert {x["id"] for x in p} == {"1", "3", "5"}
    o = selfreplay.order_prompts(p, 42)
    assert o[0]["lang"] == "pt-BR" and len(o) == 2  # duplicate (case/space) dropped


def test_copy_check():
    src = selfreplay.ngram_hashes(["um dois tres quatro cinco seis sete oito nove dez onze doze treze catorze"])
    assert not selfreplay.copy_ok("x um dois tres quatro cinco seis sete oito nove dez onze doze treze y", src)
    assert selfreplay.copy_ok("um dois tres quatro cinco seis sete oito nove dez onze doze", src)


def test_select_by_budget():
    recs = [{"n_tokens": 100} for _ in range(30)]
    sel, tot = selfreplay.select_by_budget(recs, 1000)
    assert tot == 1000 and len(sel) == 10
    try:
        selfreplay.select_by_budget(recs[:5], 1000)
        raise AssertionError("budget miss not raised")
    except SystemExit as e:
        assert "BUDGET_MISS" in str(e)


def test_build_mix_keeps_source_bytes(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    raw = b'{"text": "a"}\n{"messages": []}\n'
    (src / "train.jsonl").write_bytes(raw)
    (src / "val.jsonl").write_bytes(b'{"text": "v"}\n')
    rec = selfreplay.make_record({"id": "o1", "lang": "pt-BR", "prompt": "p"}, "r", 7)
    man = selfreplay.build_mix(src, [rec], tmp_path / "out")
    out = (tmp_path / "out" / "train.jsonl").read_bytes()
    assert out.startswith(raw)
    last = json.loads(out.decode().splitlines()[-1])
    assert last["kind"] == "replay_selfchat" and "n_tokens" not in last
    assert man["replay_tokens"] == 7 and man["source_train_records"] == 2
    assert (tmp_path / "out" / "val.jsonl").read_bytes() == b'{"text": "v"}\n'


# ---------------------------------------------------------------- stop_after_epochs

def test_should_stop_after_epoch():
    assert not should_stop_after_epoch(1.0, None)
    assert not should_stop_after_epoch(0.99, 1)
    assert should_stop_after_epoch(0.9999999, 1) and should_stop_after_epoch(1.0, 1)


# ---------------------------------------------------------------- configs

def test_e1_run_config_differs_from_round10_only_in_allowed_keys():
    import pytest

    pytest.importorskip("yaml")
    from pathlib import Path

    from arcana import runcfg
    from arcana.train import DEFAULTS, LINEAR

    root = Path(__file__).resolve().parents[1]
    c = runcfg.load(str(root / "configs/runs/arcana-qwen3_8b-cpt-probeeno_rp30-lora128-s42.yaml"),
                    allow_unpinned=True)
    e = {**DEFAULTS, **runcfg.to_train_cfg(c)}
    r = {**DEFAULTS, **json.loads((root / "configs/train_probe_eno_v1.json").read_text(encoding="utf-8"))}
    diff = {k for k in set(e) | set(r) if not k.startswith("_") and e.get(k) != r.get(k)}
    allowed = {"base_revision", "ckpt_dir", "dataset", "hub_ckpt_repo", "model_dir", "run", "run_dir",
               "stop_after_epochs", "target_modules"}
    assert diff <= allowed, diff - allowed
    assert e["target_modules"] == LINEAR and e["save_strategy"] == "epoch" and e["select_by"] == "probe"


def test_e1_eval_config_matches_e0_ruler():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    e0 = json.loads((root / "configs/runs/arcana-qwen3_8b-e0-evalonly-r10-s42.json").read_text(encoding="utf-8"))
    e1c = json.loads((root / "configs/runs/arcana-qwen3_8b-e1-eval-rp30-s42.json").read_text(encoding="utf-8"))
    for k in ("base", "p1_instruction", "bench_file", "expected_counts", "max_tokens", "max_tokens_retry",
              "max_model_len", "n_boot", "seed", "conditions", "splits"):
        assert e1c[k] == e0[k], k
    j0, j1 = dict(e0["judge"]), dict(e1c["judge"])
    assert j1.pop("calibration_version") == 2 and j0 == j1
    assert len(e1c["bleed"]["validity_ids"]) == 11


def test_e1_never_writes_to_e0_folder():
    """E1 answer files share names with E0's (base__P1__bench.jsonl): uploads must go to E1's own folder."""
    from pathlib import Path

    import pytest

    from arcana import e0

    root = Path(__file__).resolve().parents[1]
    e1c = json.loads((root / "configs/runs/arcana-qwen3_8b-e1-eval-rp30-s42.json").read_text(encoding="utf-8"))
    assert e0.hf_prefix(e1c) == "11_EVALUATION/E1/session_b"
    assert e0.hf_prefix({"run": "arcana-qwen3_8b-e0-evalonly-r10-s42"}) == "11_EVALUATION/E0"
    with pytest.raises(SystemExit):
        e0.hf_prefix({"run": "arcana-qwen3_8b-e1-x"})
    with pytest.raises(SystemExit):
        e0.hf_prefix({"run": "arcana-qwen3_8b-e1-x", "hf_prefix": "11_EVALUATION/E0/"})


def test_preflight_gpu_matches_real_device_names():
    from arcana.preflight import gpu_matches

    allowed = ["A100-80GB", "H100-80GB"]
    assert gpu_matches("NVIDIA A100-SXM4-80GB", 79.2, allowed)
    assert gpu_matches("NVIDIA A100 80GB PCIe", 79.1, allowed)
    assert gpu_matches("NVIDIA H100 80GB HBM3", 79.6, allowed)
    assert not gpu_matches("NVIDIA A100-SXM4-40GB", 39.4, allowed)
    assert not gpu_matches("NVIDIA L4", 22.5, allowed)
    assert not gpu_matches("Tesla T4", 15.0, allowed)
