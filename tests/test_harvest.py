"""Offline tests for the web harvester (no network): 3 fixture pages through all four agents."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arcana.harvest.config import Limits, Paths  # noqa: E402
from arcana.harvest.http import PoliteFetcher  # noqa: E402
from arcana.harvest.orchestrator import Orchestrator  # noqa: E402
from arcana.harvest.sink import ImplementationAgent, PdfRenderer, chunk_text  # noqa: E402
from arcana.harvest.sources import Candidate, Document, canonical_url, html_to_text, strip_boilerplate  # noqa: E402
from arcana.harvest.state import State  # noqa: E402
from arcana.harvest.validate import CorpusIndex, ValidationAgent, minhash, minhash_sim  # noqa: E402

PARA = ("Enochian magic is a system of Renaissance ceremonial magic developed by John Dee and Edward Kelley, "
        "who recorded angelic conversations between 1582 and 1589. The angels dictated the Enochian language, "
        "the Calls or Keys, and the thirty Aethyrs, and the system was later adopted by the Golden Dawn. ")
ARTICLE = "\n\n".join(PARA + f"Section {i} discusses the watchtowers, the tablets and the ritual invocation "
                      f"of spirits in the manuscripts, with sources and historical context number {i}."
                      for i in range(12))
WIKI_HTML = f"""<html><head><title>Enochian magic - Wikipedia</title></head><body><nav>menu</nav>
<div id="mw-content-text"><div class="mw-parser-output"><p>{ARTICLE.replace(chr(10)*2, '</p><p>')}</p>
<sup class="reference">[1]</sup><a href="/wiki/Liber_Loagaeth">Liber Loagaeth</a>
<a href="/wiki/Heptarchia_Mystica">Heptarchia Mystica</a><a href="/wiki/Help:Contents">Help</a></div></div>
<footer>footer</footer></body></html>"""
SPAM_TEXT = ("Powerful love spell caster! Bring back your ex lover in 24 hours, lost love spells, money spell that "
             "works, guaranteed results. Call or WhatsApp +234 812 345 6789 now. Buy now and order now. " * 20)
COPY_TEXT = ARTICLE.replace("Enochian magic is", "The Enochian corpus is") + "\n\n© 2009 Some Author. All rights reserved."


class FakeAdapter:
    name = "fake"

    def __init__(self):
        self.docs = {
            "https://en.wikipedia.org/wiki/Enochian_magic": lambda: _wiki_doc(),
            "https://spam.example/love": lambda: Document("https://spam.example/love", "Love spells", "fake",
                                                          SPAM_TEXT, render_url=None),
            "https://archive.example/enochian": lambda: Document("https://archive.example/enochian",
                                                                 "Enochian corpus notes", "fake", COPY_TEXT,
                                                                 license_hint="copyrighted_unknown",
                                                                 license_basis="copyright_notice"),
        }

    def search(self, topic, query, f, n):
        return [Candidate(u, None, "fake") for u in self.docs][:n]

    def fetch(self, c, f):
        return self.docs[c.url]()


def _wiki_doc():
    text, links, dens, sig = html_to_text(WIKI_HTML, ["#mw-content-text .mw-parser-output"], [".reference"],
                                          base_url="https://en.wikipedia.org/wiki/Enochian_magic")
    concepts = [h.rsplit("/", 1)[-1].replace("_", " ") for h, _ in links if "/wiki/" in h and ":" not in h[30:]]
    return Document("https://en.wikipedia.org/wiki/Enochian_magic", "Enochian magic", "fake", text,
                    render_url=None, license_hint="cc_by_sa", license_basis="wikimedia", links=concepts,
                    link_density=dens, raw_html_signals=sig)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])  # benchmarks/ path
    paths = Paths(root=tmp_path / "h", corpus_catalog=tmp_path / "none.jsonl", datasets=tmp_path / "ds")
    limits = Limits(min_delay_s=0, dataset_min_docs=1)
    state = State(paths.ensure().state)
    sink = ImplementationAgent(paths, state, limits, PdfRenderer(use_playwright=False), upload="none")
    orch = Orchestrator(paths, limits, adapters={"fake": FakeAdapter()}, sink=sink, state=state, log=lambda *_: None)
    state.add_topic("Enochian magic", "Enochian magic John Dee", 0, 1)
    state.put("seeded", True)
    return orch, paths


def test_canonical_url():
    assert canonical_url("HTTP://EN.m.wikipedia.org/wiki/Hermeticism/?utm_source=x#History") == \
        "https://en.wikipedia.org/wiki/Hermeticism"


def test_html_to_text_and_boilerplate():
    text, links, _, _ = html_to_text(WIKI_HTML, ["#mw-content-text .mw-parser-output"], [".reference"])
    assert "menu" not in text and "footer" not in text and "[1]" not in text
    assert "developed by John Dee and Edward Kelley" in text
    t = strip_boilerplate("Advertisement Join free\nReal line of content\nBuy USB Drive Now $127.00\nReal line of content")
    assert t == "Real line of content"


def test_minhash_near_duplicate():
    a = minhash(ARTICLE)
    b = minhash(ARTICLE.replace("number 3.", "number three."))
    c = minhash(SPAM_TEXT)
    assert minhash_sim(a, b) > 0.8 and minhash_sim(a, c) < 0.2


def test_pipeline_three_pages(env):
    orch, paths = env
    res = orch.run(topics=1, max_pages=10, upload=False, cut_dataset=True)
    assert res["accepted"] == 2 and res["reject:spam_commercial"] == 1
    assert res["license:cc_by_sa"] == 1 and res["license:copyrighted_unknown"] == 1
    cat = [json.loads(x) for x in paths.catalog.open(encoding="utf-8")]
    by_lic = {e["license"]: e for e in cat}
    assert by_lic["cc_by_sa"]["train_eligible"] and not by_lic["copyrighted_unknown"]["train_eligible"]
    assert by_lic["copyrighted_unknown"]["rag_only"]
    for e in cat:  # provenance + files
        assert e["url"] and e["retrieved_at"] and e["sha256"] and e["topic"] == "Enochian magic"
        assert (paths.root / e["pdf_path"]).stat().st_size > 1000
        rec = json.loads((paths.root / e["text_path"]).open(encoding="utf-8").readline())
        assert {"doc_id", "page", "text", "quality", "url", "license", "retrieved_at"} <= set(rec)
        assert rec["synthetic"] is False
    # dataset: immutable version with train-eligible docs only + ready flag (never trains)
    man = json.loads((paths.datasets / "web_v1" / "manifest.json").read_text(encoding="utf-8"))
    assert man["docs"] == 1 and by_lic["copyrighted_unknown"]["doc_id"] not in man["doc_split"]
    flag = json.loads(paths.ready_flag.read_text(encoding="utf-8"))
    assert flag["auto_train"] is False and flag["dataset"] == "web_v1"
    # frontier: topic covered, concepts from the page added
    st = orch.state
    assert st.db.execute("SELECT status FROM topics WHERE name='Enochian magic'").fetchone()[0] == "done"
    assert st.has_topic("Liber Loagaeth") and not st.has_topic("Help:Contents")
    # second run: same pages are known -> nothing re-harvested, no duplicate catalog lines
    st.add_topic("Enochian again", "Enochian magic John Dee", 0, 1)
    orch.run(topics=1, max_pages=10, upload=False, cut_dataset=False)
    assert len(paths.catalog.read_text(encoding="utf-8").splitlines()) == 2


def test_duplicate_exact_rejected(env):
    orch, paths = env
    orch.run(topics=1, max_pages=10, upload=False, cut_dataset=False)
    v = orch.validator.validate(_wiki_doc(), "Enochian magic", "Enochian magic")
    assert v.reason in ("duplicate_exact",) or v.reason.startswith("duplicate_near")


def test_robots_disallow(tmp_path):
    class R:
        def __init__(self, status, text, ct="text/plain"):
            self.status_code, self.text, self.headers, self.url = status, text, {"content-type": ct}, ""

    class S:
        headers = {}

        def get(self, url, **kw):
            return R(200, "User-agent: *\nDisallow: /private/\n")

    f = PoliteFetcher(Limits(min_delay_s=0), session=S())
    assert f.allowed("https://x.example/public/page")
    assert not f.allowed("https://x.example/private/page")
    with pytest.raises(PermissionError):
        f.get("https://x.example/private/page")


def test_chunk_text():
    pages = chunk_text(ARTICLE, size=800)
    assert all(len(p) <= 1700 for p in pages) and "".join(pages).replace("\n", "") .startswith("Enochian")


def test_off_topic_namesake_rejected(env):
    orch, _ = env
    text = ("John Dee Holeman was an American Piedmont blues guitarist and dancer from North Carolina. "
            "He played at festivals, recorded albums and received a National Heritage Fellowship. ") * 25
    doc = Document("https://en.wikipedia.org/wiki/John_Dee_Holeman", "John Dee Holeman", "fake", text)
    v = orch.validator.validate(doc, "John Dee", "John Dee")
    assert not v.accepted and v.reason.startswith("off_topic")


def test_relicense_rewrites_catalog_and_text(env):
    orch, paths = env
    orch.run(topics=1, max_pages=10, upload=False, cut_dataset=False)
    ids = orch.sink.relicense("copyrighted_unknown", "human review", source="fake")
    assert len(ids) == 2
    for e in (json.loads(x) for x in paths.catalog.open(encoding="utf-8")):
        assert e["license"] == "copyrighted_unknown" and not e["train_eligible"] and e["rag_only"]
        rec = json.loads((paths.root / e["text_path"]).open(encoding="utf-8").readline())
        assert rec["license"] == "copyrighted_unknown" and rec["train_eligible"] is False
    assert orch.sink.maybe_cut_dataset(force=True) is None  # nothing trainable left


def test_robots_wildcards():
    from arcana.harvest.http import Robots
    r = Robots("User-Agent: *\nDisallow: /private/*\nDisallow: /w/\nAllow: /w/load.php?\n", "Arcana/0.1")
    assert not r.can_fetch("https://x/private/a") and r.can_fetch("https://x/dee/sl3189.htm")
    assert not r.can_fetch("https://x/w/api.php") and r.can_fetch("https://x/w/load.php?a=1")


def test_crawl_scope():
    from arcana.harvest.config import PRIORITY_CRAWLS
    from arcana.harvest.sources import CrawlAdapter
    ea = CrawlAdapter(PRIORITY_CRAWLS[0])
    assert ea.in_scope("https://www.esotericarchives.com/dee/sl3188.htm")
    assert not ea.in_scope("https://www.esotericarchives.com/style/avesta_new.css")
    assert not ea.in_scope("https://www.esotericarchives.com/private/x.htm")
    dm = CrawlAdapter(PRIORITY_CRAWLS[2])
    assert dm.in_scope("https://daemons.com.br/anjos/Achaiah/") and not dm.in_scope("https://daemons.com.br/cursos/x/")


def test_pairs_parsers_keep_lines_and_page_names():
    from arcana.harvest.pairs import parse_alto, parse_djvu_xml
    alto = b"""<alto xmlns="http://www.loc.gov/standards/alto/ns-v3#"><Layout><Page><PrintSpace>
      <TextLine HPOS="10" VPOS="20" WIDTH="300" HEIGHT="30"><String CONTENT="Monas"/><String CONTENT="Hieroglyphica"/></TextLine>
      <TextLine HPOS="10" VPOS="60" WIDTH="200" HEIGHT="30"><String CONTENT=""/></TextLine>
    </PrintSpace></Page></Layout></alto>"""
    lines = parse_alto(alto)
    assert lines == [{"text": "Monas Hieroglyphica", "bbox": [10.0, 20.0, 310.0, 50.0]}]
    djvu = b"""<DjVuXML><BODY>
      <OBJECT><PARAM name="PAGE" value="book_0007.djvu"/><LINE>
        <WORD coords="5,40,25,10">Of</WORD><WORD coords="30,42,90,8">Magick</WORD></LINE></OBJECT>
    </BODY></DjVuXML>"""
    pages = parse_djvu_xml(djvu)
    assert pages["book_0007"] == [{"text": "Of Magick", "bbox": [5, 8, 90, 42]}]


def test_pair_sink_writes_triplet_and_catalog(tmp_path):
    from arcana.harvest.pairs import Pair, PairSink
    s = PairSink(tmp_path)
    p = Pair(pair_id="ws_x_0001", source="wikisource", image_bytes=b"not-an-image", image_ext="png",
             text="page text", granularity="page", text_kind="human_proofread", image_license="public_domain",
             image_license_basis="t", text_license="cc_by_sa", text_license_basis="t", image_url="u", page_url="u")
    s.save(p)
    assert s.exists("wikisource", "ws_x_0001")
    assert (tmp_path / "pairs" / "wikisource" / "ws_x_0001.png").exists()
    assert (tmp_path / "pairs_catalog.jsonl").read_text(encoding="utf-8").count("\n") == 1


def test_clean_ws_text_drops_parser_report():
    from arcana.harvest.pairs import clean_ws_text
    assert clean_ws_text("DAMON, WILLIAM\n\nW. B. S.\nNewPP limit report Parsed by mw-web") == "DAMON, WILLIAM\n\nW. B. S."


def test_htr_facets_and_era():
    from arcana.harvest.htr import _row_facets
    from arcana.harvest.pairs import era_of, WikisourcePairs
    assert _row_facets("catmus_medieval", {"century": 13, "language": "Latin"}) == (1250, "handwritten", "Latin")
    assert _row_facets("catmus_modern", {"not_before": 1600, "not_after": 1650, "writing_type": "printed",
                                         "language": "fra"}) == (1625, "print", "fra")
    assert [era_of(y) for y in (1250, 1625, 1889, None)] == ["medieval", "1500-1700", "later", "unknown"]
    assert WikisourcePairs.pair_id("https://de.wikisource.org/wiki/Seite:Faust_I_(Goethe)_1808.djvu/7") == \
        "wsde_Faust_I_Goethe_1808_djvu_0007"


def test_wikisource_year_parsing():
    from arcana.harvest.pairs import index_year, title_year
    assert title_year("https://upload.wikimedia.org/x/De_Occulta_Philosophia_Libri_III_1533.djvu/page5.jpg") == 1533
    assert index_year('<tr><th>Year</th><td><a href="/wiki/Category:1651">1651</a></td></tr>') == 1651
    assert index_year('<td id="ws-year">1904</td>') == 1904
