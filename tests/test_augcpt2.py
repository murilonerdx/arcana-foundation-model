"""cpt_k2 builder (arcana.augcpt2). Fake teacher output and synthetic fixtures only: no model, no network, no corpus.
All names below are invented. Run on Colab/CI: python -m pytest tests/test_augcpt2.py -q"""
import hashlib
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arcana import augcpt2 as k2
from arcana.datasets import split_of
from arcana.sftgen import chunk_id

CHUNK = ("Azoth e Thalvor aparecem juntos no rito das 7 portas. O selo de Quenmar tem 12 raios e foi traçado no ano "
         "1610. A ordem XIV guarda o selo.")
_VOCAB = ("lua chave selo ponte jardim pedra vento rio sombra coroa espelho torre livro chama raiz porta "
         "caminho voz anel ouro prata sal enxofre mercurio vaso cruz rosa estrela templo altar veu nuvem mar monte "
         "vale campo trono manto cetro lanterna escada muralha portal abismo limiar arco circulo quadrado ponto "
         "linha centro eixo roda ciclo semente fruto folha tronco ramo flor espinho orvalho neve brasa cinza fumo "
         "incenso oleo vinho pao mesa taça espada bastao disco moeda signo nome numero letra som silencio ritmo "
         "canto hino prece voto juramento guarda vigia mestre aprendiz irmao ordem grau camara salao")
VOCAB = _VOCAB.split()


# ---------------------------------------------------------------- parser
def test_parse_ok_with_think_fences_and_trailing_comma():
    raw = ('<think>pensando</think>\n```json\n{"verbete": "Azoth é o tema.", '
           '"relacoes": [{"a": "Azoth", "b": "Thalvor", "frase": "Azoth serve Thalvor."}, {"a": "", "b": "x"}],'
           ' "perguntas": [{"pergunta": "O que é Azoth?", "resposta": "Um nome."},],}\n```')
    status, data = k2.parse_renderings(raw)
    assert status == "ok"
    assert data["entry"] == "Azoth é o tema."
    assert data["relations"] == [{"a": "Azoth", "b": "Thalvor", "frase": "Azoth serve Thalvor."}]
    assert data["qa"][0]["pergunta"] == "O que é Azoth?"


def test_parse_only_requested_kinds_and_contrast_string():
    raw = '{"verbete": "A.", "contraste": "Uma confusão comum é pensar que A é B."}'
    status, data = k2.parse_renderings(raw, ("entry", "contrast"))
    assert status == "ok" and data["contrast"]["tipo"] == "comparacao"
    status, data = k2.parse_renderings(raw, ("lesson",))
    assert status == "fail" and data is None


@pytest.mark.parametrize("raw", ["NADA", "  nada.  ", '{"nada": true}', '<think>x</think>{"nada": true}'])
def test_parse_nada_is_empty(raw):
    assert k2.parse_renderings(raw) == ("empty", None)


@pytest.mark.parametrize("raw", ["", "sem json aqui", '{"verbete": ', '["lista"]', '{"outra": "chave"}'])
def test_parse_garbage_fails(raw):
    assert k2.parse_renderings(raw)[0] == "fail"


# ---------------------------------------------------------------- grounding
def _issue(s, aliases=frozenset()):
    g = k2.Ground(CHUNK, aliases)
    return k2.sentence_issue(s, g, set())


def test_grounded_sentences_pass():
    assert _issue("Azoth guarda o selo de Quenmar com doze raios.") is None
    assert _issue("Trata-se de um rito antigo das portas.") is None
    assert _issue("A ordem XIV vigia o rito.") is None
    assert _issue("Os Quenmarianos guardam 12 raios desde 1610.") is None  # inflection via 5-char prefix


def test_invented_number_name_roman_meta_fail():
    assert _issue("O selo foi refeito em 1888.") == "number:1888"
    assert _issue("Segundo Zorvath, o selo protege as portas.") == "name:Zorvath"
    assert _issue("A ordem XV vigia o rito.") == "roman:XV"
    assert _issue("Este texto explica o rito.") == "meta"


def test_alias_table_grounds_a_name():
    assert _issue("Azoth também é chamado Velhorn.") == "name:Velhorn"
    assert _issue("Azoth também é chamado Velhorn.", {"velhorn"}) is None


def test_ground_rendering_drops_bad_sentences_and_keeps_rendering():
    g = k2.Ground(CHUNK)
    text = ("Azoth e Thalvor são figuras do rito. O selo de Quenmar tem 12 raios. O selo foi refeito em 1888. "
            "A ordem XIV guarda o selo. Thalvor abre as 7 portas.")
    r = k2.ground_rendering("entry", text, g)
    assert r["reason"] is None and r["units"] == 5
    assert "1888" not in r["text"] and "Thalvor abre as 7 portas." in r["text"]
    assert [why for _, why in r["dropped"]] == ["number:1888"]


def test_ground_rendering_drops_when_over_40_percent_lost():
    g = k2.Ground(CHUNK)
    text = "Azoth abre as portas. Zorvath fecha. O ano foi 1999. Belkor reina. Thalvor guarda o selo."
    r = k2.ground_rendering("lesson", text, g)
    assert r["text"] is None and r["reason"] == "grounding_lost_gt40"


def test_relations_need_both_entities_grounded_and_named():
    g = k2.Ground(CHUNK)
    payload = [{"a": "Azoth", "b": "Thalvor", "frase": "Azoth e Thalvor partilham o rito das 7 portas."},
               {"a": "Azoth", "b": "Thalvor", "frase": "Azoth guarda o selo."},
               {"a": "Azoth", "b": "Zorvath", "frase": "Azoth serve Zorvath no rito."}]
    r = k2.ground_rendering("relations", payload, g)
    reasons = [why for _, why in r["dropped"]]
    assert "relation_missing_entity" in reasons and "entity:Zorvath" in reasons
    assert r["reason"] == "grounding_lost_gt40"  # 2 of 3 units lost


# ---------------------------------------------------------------- copy limits
SRC = " ".join(f"fonte{i}" for i in range(40))


def test_longest_shared_run_and_ngram_share():
    assert k2.longest_shared_run(["a", "b", "c", "d"], ["x", "b", "c", "y"]) == 2
    assert k2.longest_shared_run([], ["a"]) == 0
    out = [f"fonte{i}" for i in range(15)] + [f"nova{i}" for i in range(40)]
    assert k2.longest_shared_run(out, k2.words(SRC)) == 15
    assert k2.ngram_share(out, k2.words(SRC)) == pytest.approx(8 / 48)


def test_copy_limits_by_tier():
    copied = " ".join(f"fonte{i}" for i in range(15)) + " " + " ".join(f"nova{i}" for i in range(40))
    ok, m = k2.copy_check(copied, SRC, "PROT")
    assert not ok and m["lcs_words"] == 15
    ok, _ = k2.copy_check(copied, SRC, "PD")
    assert ok
    para = " ".join(f"nova{i}" for i in range(40)) + " fonte3 fonte4"
    ok, m = k2.copy_check(para, SRC, "PROT")
    assert ok and m["lcs_words"] == 2 and m["ngram8_ratio"] == 0.0


# ---------------------------------------------------------------- held-out, guard, noise
def test_heldout_hash_deterministic_and_about_five_percent():
    ids = [hashlib.sha256(f"d{i}".encode()).hexdigest()[:16] for i in range(4000)]
    a = k2.heldout_by_hash(ids)
    assert a == k2.heldout_by_hash(list(reversed(ids)))
    assert 0.03 < len(a) / len(ids) < 0.07
    assert k2.heldout_by_hash(ids, salt="other") != a


@pytest.mark.parametrize("p", ["benchmarks/arcana_bench_v2.jsonl", "benchmarks", "x/Benchmarks/y.jsonl",
                               "data/arcana_bench_v3_test.jsonl"])
def test_guard_refuses_bench_paths(p):
    with pytest.raises(k2.BenchPathError):
        k2.guard_path(p)


def test_guard_allows_other_paths(tmp_path):
    assert k2.guard_path(tmp_path / "rag" / "chunks.jsonl").name == "chunks.jsonl"


def test_run_refuses_bench_inputs(tmp_path):
    a = k2.build_parser().parse_args(["--rag", str(tmp_path), "--out", str(tmp_path / "o"),
                                      "--aliases", "benchmarks/aliases.json", "--dry-run"])
    with pytest.raises(k2.BenchPathError):
        k2.run(a)


def test_noise_reason():
    prose = ("A tradição descreve o rito das portas como um caminho de purificação gradual, no qual o aprendiz "
             "contempla cada símbolo antes de avançar. O mestre explica que a pedra, a chama e a água representam "
             "etapas da alma, e que nenhuma etapa pode ser saltada sem perder o sentido do conjunto. Por isso o "
             "estudante repete as orações, observa os sinais do céu e anota com cuidado o que percebe em cada noite "
             "de trabalho, até que o símbolo deixe de ser imagem e se torne experiência interior.")
    assert k2.noise_reason(prose) is None
    toc = "\n".join(f"Capitulo da arte das chaves e dos selos antigos ..... {i}" for i in range(1, 13))
    assert k2.noise_reason(toc) == "index_or_toc"
    assert k2.noise_reason("curto demais") == "too_few_words"


# ---------------------------------------------------------------- selection
def test_allocate_waterfill_and_cap():
    sizes = {"ENOCHIANO": 1000, "OCULTISMO/TEURGIA": 10, "OCULTISMO/CABALA": 200}
    al = k2.allocate(sizes, 300, 0.5)
    assert al == {"OCULTISMO/TEURGIA": 10, "OCULTISMO/CABALA": 145, "ENOCHIANO": 145}
    al = k2.allocate(sizes, 300, 0.25)
    assert al == {"OCULTISMO/TEURGIA": 10, "OCULTISMO/CABALA": 75, "ENOCHIANO": 75}  # shortfall 140


def _chunk(doc, page, cats, seed):
    rnd = random.Random(seed)
    body = ". ".join(" ".join(rnd.choice(VOCAB) for _ in range(12)) for _ in range(9))
    return {"doc_id": doc, "page": page, "categories": cats, "quality": 0.9, "rel_path": f"Livros/{doc}.pdf",
            "title": f"Obra {doc}", "text": f"Azoth e Thalvor aparecem juntos no rito das 7 portas. {body}."}


def test_stratify_rare_category_fully_used_and_caps_hold():
    chunks = []
    for d in range(30):  # over-represented category: 30 docs x 10 chunks
        chunks += [_chunk(f"en{d}", p, ["ENOCHIANO", "ENOCHIANO/AETHYRS"], d * 100 + p) for p in range(10)]
    chunks += [_chunk("te0", p, ["OCULTISMO/TEURGIA"], 9000 + p) for p in range(4)]
    sel, info = k2.stratify(chunks, 60, 0.6, per_doc_min=2, per_doc_frac=0.0, seed=1)
    strata = [c["_stratum"] for c in sel]
    assert strata.count("OCULTISMO/TEURGIA") == 2  # per-doc cap 2, all it can give
    assert strata.count("ENOCHIANO") == 36 and info["shortfall"] == 22  # cap 0.6*60 = 36
    per_doc = {}
    for c in sel:
        per_doc[c["doc_id"]] = per_doc.get(c["doc_id"], 0) + 1
    assert max(per_doc.values()) <= 2
    sel2, _ = k2.stratify(chunks, 60, 0.6, per_doc_min=2, per_doc_frac=0.0, seed=1)
    assert [chunk_id(c) for c in sel] == [chunk_id(c) for c in sel2]
    assert "OCULTISMO/TEURGIA" in strata[:4]  # interleaved: a short prefix (pilot) already covers both strata


def test_dedupe_near_identical_and_heldout_copies():
    a = _chunk("d1", 1, ["X"], 1)
    b = dict(a, doc_id="d2", text=a["text"].upper().replace(" ", "  "))  # same words after folding
    c = _chunk("d3", 1, ["X"], 2)
    h = dict(c, doc_id="held")
    tiers = {chunk_id(x): "PROT" for x in (a, b, c)}
    kept, why = k2.dedupe([a, b, c], [h], tiers, 0.8)
    assert len(kept) == 1 and why["near_dup"] == 1 and why["near_dup_heldout"] == 1


# ---------------------------------------------------------------- end to end with a fake teacher
class FakeTeacher:
    """Returns grounded JSON (only names/numbers from the chunk, random lowercase words otherwise). A chunk that
    mentions 'Quenmar' answers garbage on the first call (retry list), one that mentions 'Ilvane' answers NADA."""

    def __init__(self):
        self.calls, self.seen, self.rnd = 0, {}, random.Random(5)

    def _w(self, n):
        return " ".join(self.rnd.choice(VOCAB) for _ in range(n))

    def generate(self, prompts, max_tokens=900, temperature=0.0):
        outs = []
        for p in prompts:
            self.calls += 1
            src = p.split('FONTE:\n"""\n', 1)[1].split('\n"""', 1)[0]
            self.seen[src] = self.seen.get(src, 0) + 1
            if "Ilvane" in src:
                outs.append("NADA")
                continue
            if "Quenmar" in src and self.seen[src] == 1:
                outs.append("isto não é json {")
                continue
            entry = " ".join(f"Azoth {self._w(10)}." for _ in range(8)) + " Zorvath escreveu isso em 1999."
            data = {
                "verbete": entry,
                "licao": " ".join(f"Thalvor {self._w(10)}." for _ in range(7)),
                "relacoes": [{"a": "Azoth", "b": "Thalvor", "frase": f"Azoth {self._w(8)} Thalvor {self._w(4)}."}
                             for _ in range(3)],
                "inversos": [{"direta": f"Azoth rege as 7 portas e {self._w(5)}.",
                              "inversa": f"Aquele que rege as 7 portas e {self._w(5)} é Azoth."} for _ in range(3)],
                "perguntas": [{"pergunta": f"O que Azoth faz com {self._w(4)}?",
                               "resposta": f"Azoth {self._w(12)}. Thalvor {self._w(8)}."} for _ in range(4)],
                "contraste": {"tipo": "equivoco", "texto": "Uma confusão comum é pensar que Thalvor "
                              + self._w(8) + ". " + " ".join(f"Azoth {self._w(9)}." for _ in range(4))},
            }
            outs.append(json.dumps(data, ensure_ascii=False))
        return outs


def _train_docs(n):
    out = []
    for i in range(500):
        h = hashlib.sha256(f"t{i}".encode()).hexdigest()
        if split_of(h[:16]) == "train":
            out.append(h)
        if len(out) == n:
            return out
    raise AssertionError("not enough train-split ids")


@pytest.fixture()
def corpus(tmp_path):
    pd_h, prot_h, held_h = _train_docs(3)
    pd_d, prot_d, held_d = pd_h[:16], prot_h[:16], held_h[:16]
    chunks = [_chunk(pd_d, p, ["ENOCHIANO"], 10 + p) for p in range(3)]
    chunks += [_chunk(prot_d, p, ["OCULTISMO/TEURGIA"], 20 + p) for p in range(3)]
    chunks[1]["text"] = chunks[1]["text"].replace("rito das 7 portas", "rito de Quenmar das 7 portas")
    chunks[4]["text"] = chunks[4]["text"].replace("rito das 7 portas", "rito de Ilvane das 7 portas")
    chunks += [_chunk(held_d, p, ["OCULTISMO/CABALA"], 30 + p) for p in range(2)]
    rag = tmp_path / "rag"
    rag.mkdir()
    (rag / "chunks.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks), "utf-8")
    cat = [{"sha256": pd_h, "rel_path": f"Livros/{pd_d}.pdf", "title": "PD", "license": "public_domain",
            "source": "archive", "private": False},
           {"sha256": prot_h, "rel_path": f"Livros/{prot_d}.pdf", "title": "PROT", "private": False},
           {"sha256": held_h, "rel_path": f"Livros/{held_d}.pdf", "title": "H", "private": False}]
    (tmp_path / "catalog.jsonl").write_text("".join(json.dumps(e) + "\n" for e in cat), "utf-8")
    (tmp_path / "heldout.txt").write_text(f"# held\n{held_d}\n", "utf-8")
    cpt = tmp_path / "cpt_v3"
    cpt.mkdir()
    rows = [{"text": f"pagina original {i} " + " ".join(VOCAB[i:i + 40]), "doc_id": prot_d} for i in range(30)]
    rows += [{"text": "pagina do livro reservado " * 20, "doc_id": held_d}]
    (cpt / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    (cpt / "val.jsonl").write_text(json.dumps({"text": "val inalterado"}) + "\n", "utf-8")
    return {"tmp": tmp_path, "chunks": chunks, "pd": pd_d, "prot": prot_d, "held": held_d}


def _args(cx, out, *extra):
    t = cx["tmp"]
    return k2.build_parser().parse_args(["--rag", str(t / "rag"), "--catalog", str(t / "catalog.jsonl"),
                                         "--out", str(out), "--heldout-list", str(t / "heldout.txt"),
                                         "--target-tokens", "100000", "--per-doc-min", "5", *extra])


def test_dry_run_writes_plan_and_hash_heldout(corpus, tmp_path):
    t = corpus["tmp"]
    out = tmp_path / "dry"
    a = k2.build_parser().parse_args(["--rag", str(t / "rag"), "--out", str(out), "--dry-run"])
    assert k2.run(a, backend=None) == 0  # no backend is built in a dry run
    plan = json.loads((out / "plan.json").read_text("utf-8"))
    assert plan["teacher_output_tokens"] > 0 and plan["tiers"] == {"PROT": plan["chunks"]}  # no catalog -> PROT
    assert (out / "heldout_docs.txt").exists() and not (out / "gen_cache.jsonl").exists()


def test_pilot_then_full_build(corpus, tmp_path):
    out, fake = tmp_path / "cpt_k2", FakeTeacher()
    assert k2.run(_args(corpus, out, "--pilot", "6"), backend=fake) == 0
    rows = [json.loads(ln) for ln in (out / "pilot_review.jsonl").open(encoding="utf-8")]
    assert len(rows) == 6 and all(len(r["source_excerpt"]) <= 300 for r in rows)
    assert not (out / "train.jsonl").exists() and (out / "pilot_review.md").exists()
    assert all(r["category"] != "OCULTISMO/CABALA" for r in rows)  # held-out doc never selected
    cache = k2.load_cache(out / "gen_cache.jsonl")
    retried = [e for e in cache.values() if e["attempts"] == 2]
    assert len(retried) == 1 and retried[0]["status"] == "ok"
    assert sorted(e["status"] for e in cache.values()).count("empty") == 1
    entry_decisions = [d for r in rows for d in r["decisions"] if d["kind"] == "entry"]
    assert entry_decisions and all(d["kept"] and d["dropped"][0][1] == "number:1999" for d in entry_decisions)

    calls = fake.calls
    assert k2.run(_args(corpus, out, "--replay-cpt", str(corpus["tmp"] / "cpt_v3")), backend=fake) == 0
    assert fake.calls == calls  # resumed from the cache, no new teacher calls
    recs = [json.loads(ln) for ln in (out / "train.jsonl").open(encoding="utf-8")]
    assert all(set(r) == {"text", "src", "kind"} for r in recs)
    kinds = {r["kind"] for r in recs}
    assert {"entry", "lesson", "relations", "reverse", "qa", "contrast", "source_pd", "replay_cpt_v3"} <= kinds
    prot_texts = {c["text"] for c in corpus["chunks"] if c["doc_id"] == corpus["prot"]}
    assert not any(r["text"] in prot_texts for r in recs)  # protected raw text never enters
    pd_cids = {f"cid:{chunk_id(c)}" for c in corpus["chunks"] if c["doc_id"] == corpus["pd"]}
    assert {r["src"] for r in recs if r["kind"] == "source_pd"} <= pd_cids
    assert not any(corpus["held"] in r["src"] or "reservado" in r["text"] for r in recs)
    assert not any("Zorvath" in r["text"] for r in recs)
    assert (out / "val.jsonl").read_text("utf-8") == (corpus["tmp"] / "cpt_v3" / "val.jsonl").read_text("utf-8")
    man = json.loads((out / "manifest.json").read_text("utf-8"))
    assert man["private"] is True and man["drop_reasons"]["teacher_empty"] == 1
    assert man["records_per_category"] and man["total_tokens_est"] > 0
    with pytest.raises(SystemExit):  # never overwrite a built dataset
        k2.run(_args(corpus, out, "--replay-cpt", str(corpus["tmp"] / "cpt_v3")), backend=fake)


# ---------------------------------------------------------------- chat Q&A + probe hold-out (round 10)
_QA = [
    {"pergunta": "Quantos raios tem o selo de Quenmar e quem o guarda?",
     "resposta": "Quenmar é um selo com 12 raios, e quem cuida dele é a ordem XIV, segundo a tradição do rito."},
    {"pergunta": "Em que rito Azoth e Thalvor surgem lado a lado?",
     "resposta": "Thalvor e Azoth surgem lado a lado quando se trata do rito das 7 portas, onde agem juntos."},
    {"pergunta": "Quando o selo de Quenmar recebeu o seu traçado?",
     "resposta": "Foi em 1610 que o selo de Quenmar recebeu o seu traçado, com os seus 12 raios bem marcados."},
    {"pergunta": "Que ordem é responsável por guardar o selo de Quenmar?",
     "resposta": "A ordem XIV tem a função de guardar o selo de Quenmar, aquele que tem 12 raios no seu desenho."},
]


def test_probe_keywords_come_from_answer_and_source():
    kw = k2.probe_keywords(_QA[0]["resposta"], CHUNK)
    flat = [g[0] for g in kw]
    assert "quenmar" in flat and all(len(w) >= 5 for w in flat) and len(flat) <= 4
    assert "tradição" not in flat  # not in the source chunk


def test_probe_index_is_deterministic():
    assert k2.probe_index("abc", 4) == k2.probe_index("abc", 4)
    assert 0 <= k2.probe_index("abc", 4) < 4


def test_filter_chunk_holds_out_one_pair_and_emits_chat_records():
    c = {"text": CHUNK, "doc_id": "d1", "page": 1, "_stratum": "ENOCHIANO"}
    entry = {"status": "ok", "data": {"qa": [dict(x) for x in _QA]}}
    probe = []
    recs, why, _ = k2.filter_chunk(c, entry, "PD", set(), chat=True, probe=probe)
    assert len(probe) + why["probe_candidate_rejected"] == 1
    held_q = {p["question"] for p in probe}
    chat = [r for r in recs if r["kind"] == "chat_qa"]
    for r in chat:
        assert [m["role"] for m in r["messages"]] == ["user", "assistant"]
        assert r["messages"][0]["content"] not in held_q
    assert not any(q in r.get("text", "") for q in held_q for r in recs)
    for p in probe:
        assert p["format"] == "short" and len(p["keywords"]) >= 2 and p["gold"]


def test_rec_text_handles_chat_records():
    assert k2.rec_text({"text": "abc"}) == "abc"
    assert k2.rec_text({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}) == "q\na"


def test_full_build_with_chat_probe_and_category_filter(corpus, tmp_path):
    out = tmp_path / "probe_eno"
    a = _args(corpus, out, "--replay-cpt", str(corpus["tmp"] / "cpt_v3"), "--chat-qa", "--probe",
              "--categories", "ENOCHIANO")
    assert k2.run(a, backend=FakeTeacher()) == 0
    recs = [json.loads(ln) for ln in (out / "train.jsonl").open(encoding="utf-8")]
    syn = [r for r in recs if r["kind"] not in ("replay_cpt_v3",)]
    assert all(r["src"].startswith("cid:") for r in syn)
    eno = {f"cid:{chunk_id(c)}" for c in corpus["chunks"] if "ENOCHIANO" in c["categories"]}
    assert {r["src"] for r in syn} <= eno  # category filter: only Enochian chunks
    chat = [r for r in recs if "messages" in r]
    assert chat and all(r["kind"] == "chat_qa" and set(r) == {"messages", "src", "kind"} for r in chat)
    assert all(set(r) == {"text", "src", "kind"} for r in recs if "messages" not in r)
    probe = [json.loads(ln) for f in ("probe_dev.jsonl", "probe_test.jsonl")
             for ln in (out / f).open(encoding="utf-8")]
    train_blob = "\n".join(k2.rec_text(r) for r in recs)
    assert all(p["question"] not in train_blob for p in probe)


# ---- cpt_k3 (director decision 2026-12-29T00:36:00Z) ----
def test_cap_traditions_merges_enochian_and_caps_kept_chars():
    import random

    from arcana.augcpt2 import cap_traditions, tradition_of
    # real corpus category names: upper-case paths (a lower-case-only test once passed while the merge was broken)
    recs = [{"text": "x" * 100, "_cat": "ENOCHIANO"} for _ in range(600)]
    recs += [{"text": "x" * 100, "_cat": "OCULTISMO/LIBER_LOAGAETH"} for _ in range(200)]
    for t in ("CABALA", "ALQUIMIA", "ASTROLOGIA", "HERMETISMO", "GOETIA", "THELEMA", "TEURGIA", "GOLDEN_DAWN"):
        recs += [{"text": "x" * 100, "_cat": f"OCULTISMO/{t}"} for _ in range(60)]
    assert tradition_of("OCULTISMO/LIBER_LOAGAETH") == "ENOCHIANO"
    assert tradition_of("liber_loagaeth") == "ENOCHIANO"
    assert tradition_of("ENOCHIANO") == "ENOCHIANO"
    kept, info = cap_traditions(recs, 0.20, random.Random(42))
    assert info["D1"]["max_share"] <= 0.2001
    assert info["D1"]["traditions_at_3pct"] >= 8
    assert info["D1"]["pass"] is True
    assert len(kept) < len(recs)


def test_cap_traditions_off_is_identity():
    import random

    from arcana.augcpt2 import cap_traditions
    recs = [{"text": "abc", "_cat": "cabala"}]
    kept, info = cap_traditions(recs, 0.0, random.Random(1))
    assert kept == recs and info == {"applied": False}


def test_is_tradition_excludes_general_strata():
    from arcana.augcpt2 import is_tradition, trad_label
    assert is_tradition("OCULTISMO/GOLDEN_DAWN") and is_tradition("ENOCHIANO")
    assert not is_tradition("NAO_CLASSIFICADO") and not is_tradition("HISTORIA/FILOSOFIA")
    assert not is_tradition("CIENCIA/LINGUISTICA")
    assert trad_label("OCULTISMO/GOLDEN_DAWN") == "golden dawn"


def test_contrast_prompt_denies_drawn_tradition_without_describing_it():
    from arcana.augcpt2 import build_prompt
    p = build_prompt({"text": "fonte", "title": "t", "categories": ["cabala"], "_other": "golden_dawn"},
                     ("entry", "contrast"))
    assert "golden dawn" in p and "Não descreva" in p
    p2 = build_prompt({"text": "fonte", "title": "t", "categories": ["cabala"]}, ("contrast",))
    assert "comparacao" in p2  # default contrast block when no tradition was drawn


# ---- generator v2 (decision 2026-12-29T01:54:17Z) ----
def test_gen_v2_hides_category_labels_and_adds_anti_gloss():
    from arcana import augcpt2 as a
    c = {"text": "fonte", "title": "t", "categories": ["ENOCHIANO/AETHYRS"]}
    try:
        a.GEN_V2["on"] = False
        assert "ENOCHIANO" in a.build_prompt(c, ("entry",))
        a.GEN_V2["on"] = True
        p = a.build_prompt(c, ("entry", "lesson"))
        assert "ENOCHIANO" not in p and "Tradição/categoria" not in p
        assert "Não acrescente funções" in p and "SOMENTE se a fonte disser" in p
    finally:
        a.GEN_V2["on"] = False


def test_markup_chunks_are_noise():
    from arcana.augcpt2 import noise_reason
    assert noise_reason('{"analyze": "x"} <analyze> ' + "palavra " * 80) == "markup_or_json"
    assert noise_reason("Esta é uma frase normal sobre cabala e hermetismo. " * 10) is None


# ---- generator v2b hooks (decision 2026-12-29T02:27:17Z) ----
def test_nli_best_window_ignores_unrelated_contradiction():
    from arcana.augcpt2 import nli_verdict
    labs = [{"entailment": 0.9, "contradiction": 0.05}, {"entailment": 0.02, "contradiction": 0.95}]
    assert nli_verdict(labs, "max", 0.5, 0.5) == "nli_contradiction"  # v1 behaviour kept as default
    assert nli_verdict(labs, "best_window", 0.5, 0.5) is None


def test_nli_best_window_still_drops_unsupported_and_contradicted():
    from arcana.augcpt2 import nli_verdict
    assert nli_verdict([{"entailment": 0.2, "contradiction": 0.3}], "best_window", 0.5, 0.5) == "nli_not_entailed"
    assert nli_verdict([{"entailment": 0.3, "contradiction": 0.8}], "best_window", 0.5, 0.5) == "nli_contradiction"
    assert nli_verdict([], "best_window", 0.5, 0.5) is None


def test_starters_have_plural_demonstratives():
    from arcana.augcpt2 import STARTERS
    assert {"esses", "essas", "estes", "estas"} <= STARTERS


def test_private_byline_names_blocked():
    from arcana.augcpt2 import Ground, ground_rendering, private_names_in
    names = private_names_in("Prof. Ana Lima Souza * notas. Por Joao Pedro Encantamento das velas")
    assert "ana lima" in names and "joao pedro" in names
    chunk = "Prof. Ana Lima Souza ensina que a vela branca serve para limpeza."
    g = Ground(chunk, set())
    r = ground_rendering("entry", "Ana Lima ensina que a vela branca serve para limpeza.", g, chunk_text=chunk,
                         block_names=names)
    assert r["dropped"] and r["dropped"][0][1] == "private_name"


def test_source_lang_guess():
    from arcana.augcpt2 import source_lang
    assert source_lang("A luz é sempre unida e está presente") == "pt"
    assert source_lang("Saturn ruleth over lead and the Moon") == "en"
    assert source_lang("et per cussit Gloria Dei in Impiorum") == "la"
