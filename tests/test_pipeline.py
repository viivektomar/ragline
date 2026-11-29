"""Run: .venv/bin/python -m tests.test_pipeline  (no Docling needed)"""
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pymupdf

import ingest
from ingest.parsing import assemble, pdf, profile, retry, sniff, text_checks
from core import config as C
from ingest.parsing.parsers import layout_parser


def test():
    tmp = Path(tempfile.mkdtemp())

    # sniff trusts bytes: a PDF named .txt is still a PDF
    fake = tmp / "lies.txt"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), "Big Heading", fontsize=24)
    for i in range(12):
        page.insert_text((72, 130 + i * 14), f"Body line {i} with ordinary text in it.", fontsize=11)
    doc.save(fake)
    assert sniff.sniff(fake) == "application/pdf"
    (tmp / "a.md").write_text("# Title\n\nhello")
    assert sniff.sniff(tmp / "a.md") == "text/markdown"

    # bad files are rejected up front with a message for the user, not a parser traceback
    def rejected(path):
        try:
            ingest.parse(path)
        except sniff.BadFile as e:
            return str(e)
    (tmp / "empty.pdf").write_bytes(b"")
    (tmp / "broken.pdf").write_bytes(b"%PDF-1.7\n garbage")
    (tmp / "broken.docx").write_bytes(b"PK\x03\x04 not really a zip")
    (tmp / "locked.docx").write_bytes(sniff.OLE + bytes(600))
    doc.save(tmp / "locked.pdf", encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="u", owner_pw="o")
    for name, msg in [("empty.pdf", "empty"), ("broken.pdf", "corrupted PDF"), ("broken.docx", "corrupted"),
                      ("locked.docx", "password-protected"), ("locked.pdf", "password-protected PDF")]:
        assert msg in (rejected(tmp / name) or ""), name
    doc.save(tmp / "owner_lock.pdf", encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", permissions=0)
    assert ingest.parse(tmp / "owner_lock.pdf").elements  # print/copy lock only: opens without a password

    # garbage + gate
    assert text_checks.garbage_ratio("normal text") == 0
    assert text_checks.garbage_ratio("��ab") == 0.5
    assert text_checks.undecodable("=<6>?J+B:F>*:</+>?7-<#0(1923# =<6>?J+-?7:,A+,5*/#0(1$23#")  # shifted chart font (TraceMonkey)
    assert not text_checks.undecodable("1 for (var i = 2; i < 100; ++i) { if (!primes[i]) continue", "code")
    assert not text_checks.undecodable("see http://image-net.org/challenges/LSVRC/2015/ and dk = dv = 64")
    assert text_checks.nonword_ratio("o r !4;-1i^4/ 4lA /t /'J-'VV ^4-t") > C.MAX_NONWORD  # bad OCR layer
    assert text_checks.nonword_ratio("C Y B E R T R U C K delivered 1,234 cars.") == 0  # letter-spaced caption is fine
    printer_codes = {"chars": 139, "garbage": 0, "nonword": 0.47}  # blank page with GPO codes: too short to judge
    assert not text_checks.is_junk(printer_codes) and text_checks.is_junk({**printer_codes, "chars": 580})
    scanned = {"chars": 0, "image_cov": 0.95}
    plain = {"chars": 900, "image_cov": 0, "garbage": 0, "nonword": 0.1, "invisible": 0, "vector_lines": 0, "two_col": False}
    assert profile.route({**plain, **scanned}) == "layout_ocr"
    assert profile.route(plain) == "pymupdf"
    assert profile.route({**plain, "image_cov": 1.0, "invisible": 1.0}) == "layout_ocr"  # scan with someone else's OCR layer
    assert profile.route({**plain, "two_col": True}) == "layout"
    assert profile.route({**plain, "vector_figs": 1}) == "layout"  # vector chart: PyMuPDF would drop the drawing
    assert pdf.gate([], scanned) == ["empty"]
    assert pdf.gate([], {"chars": 0, "image_cov": 0.0}) == []  # truly blank page passes

    # region gate signal: OCR'd handwriting is letters but not words (real OCR output from our corpus)
    assert text_checks.word_rate("Fair deig, bat high wme serongs in du traits") < C.MIN_WORD_RATE
    assert text_checks.word_rate("Jamaican Werewolf Coup Aborted in the capital") >= C.MIN_WORD_RATE
    assert text_checks.word_rate("IRS Spies On Own Workers who refuses lists") >= C.MIN_WORD_RATE  # inflections + names
    assert text_checks.word_rate("всю ночь пої anderole wise all der") < C.MIN_WORD_RATE  # OCR guessed Cyrillic on English ink

    # words go to the smallest region holding their centre; nothing outside a region is lost
    boxes = [(0, 0, 100, 100), (10, 10, 50, 50)]
    # DOCX headings styled by hand: short all-bold line = heading; a bold sentence isn't
    from ingest.parsing.parsers.docling_parser import _bold_heading
    bold = SimpleNamespace(formatting=SimpleNamespace(bold=True))
    assert _bold_heading(bold, "3. Annual leave") and not _bold_heading(bold, "Requests are confirmed by the manager.")
    assert not _bold_heading(SimpleNamespace(formatting=SimpleNamespace(bold=False)), "3. Annual leave")

    got, orphans = layout_parser.assign([(20, 20, 30, 30, "inner"), (60, 60, 70, 70, "outer"), (200, 200, 210, 210, "lost")], boxes)
    assert got == {1: [(20, 20, 30, 30, "inner")], 0: [(60, 60, 70, 70, "outer")]} and orphans == [(200, 200, 210, 210, "lost")]

    # running header on every page is dropped, body text that repeats mid-page is kept
    hdr = lambda n: {"type": "paragraph", "text": f"Annual Report 2023 | Page {n}", "bbox": (50, 20, 300, 35)}
    body = {"type": "paragraph", "text": "Same sentence", "bbox": (50, 400, 300, 420)}
    pages, rep = pdf.drop_repeating([(n, [hdr(n), body]) for n in range(1, 6)], {n: 800 for n in range(1, 6)})
    assert rep == ["annual report # | page #"] and all(raws == [body] for _, raws in pages)
    # mixed routes: layout pages tag their copies, plain pages don't; all copies count, so the 2 untagged go too
    tagged = lambda n: {**hdr(n), "meta": {"furniture": True}}
    pages, rep = pdf.drop_repeating([(n, [tagged(n) if n < 4 else hdr(n), body]) for n in range(1, 6)],
                                    {n: 800 for n in range(1, 6)})
    assert rep and all(raws == [body] for _, raws in pages)
    pages, _ = pdf.drop_repeating([(1, [tagged(1), body])], {1: 800})  # tagged, once: still furniture
    assert pages == [(1, [body])]

    # VLM upload: transparent PNG becomes white (not black) JPEG; existing JPEG is passed through untouched
    import io
    from PIL import Image
    from ingest.vlm import apply as vlm, gemini
    Image.new("RGBA", (40, 40), (0, 0, 0, 0)).save(tmp / "t.png")
    assert Image.open(io.BytesIO(gemini.to_vlm_jpeg(tmp / "t.png"))).getpixel((20, 20)) > (240, 240, 240)
    Image.new("RGB", (40, 40), "red").save(tmp / "r.jpg")
    assert gemini.to_vlm_jpeg(tmp / "r.jpg") == (tmp / "r.jpg").read_bytes()
    # empty figure placeholders stay out of markdown; a transcribed figure shows its content under the image
    from core.models import Element
    figs = [Element(id="a", element_type="figure", text="", meta={"page": 1}),
            Element(id="b", element_type="figure", text="", meta={"page": 1, "image_ref": "x.png"})]
    vlm.apply_figure(figs[1], "| a | b |\n|---|---|\n| 12 | 3.5 |")
    assert assemble.to_markdown(figs) == "<!-- page 1 -->\n\n![figure](x.png)\n\n| a | b |\n|---|---|\n| 12 | 3.5 |\n"
    assert vlm.length_check("a" * 100, "b" * 90) == "ok" and vlm.length_check("a" * 500, "b" * 90).startswith("length")

    # batching
    assert list(pdf.contiguous([1, 2, 3, 7, 8], size=2)) == [[1, 2], [3], [7, 8]]

    # retry: transient errors retried, then succeed
    calls = []
    retry.time.sleep = lambda s: None

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise TimeoutError
        return "ok"
    assert retry.with_retry(flaky) == "ok" and len(calls) == 3

    # end to end on the born-digital PDF: pymupdf route, heading detected, path carried
    d = ingest.parse(fake)
    assert d.metadata["pages"][0]["used"] == "pymupdf", d.metadata["pages"]
    assert d.elements[0].element_type == "heading" and d.elements[0].level == 1
    assert d.elements[1].heading_path == ["Big Heading"]
    assert d.markdown.startswith("<!-- page 1 -->\n\n# Big Heading")

    # profile must not glue lines together ("03" + "Financial" -> "03Financial" looked like junk)
    toc = pymupdf.open()
    pg = toc.new_page()
    for i, w in enumerate(["Highlights", "03", "Financial", "Summary", "04", "Operational"] * 8):
        pg.insert_text((72, 60 + i * 14), w)
    assert profile.profile(pg)["nonword"] == 0

    # a pie chart drawn with vector paths (no image) is found; a page frame alone is not a figure
    pie = pymupdf.open().new_page()
    pie.draw_rect(pie.rect + (36, 36, -36, -36))
    assert profile.profile(pie)["vector_figs"] == 0
    c, start = pymupdf.Point(250, 360), pymupdf.Point(350, 360)
    for a in (90, 120, 80, 70):
        start = pie.draw_sector(c, start, a, fill=(1, 0, 0))
    assert profile.profile(pie)["vector_figs"] == 1

    # markdown input keeps heading levels
    md = ingest.parse(tmp / "a.md")
    assert [e.element_type for e in md.elements] == ["heading", "paragraph"]

    # chunking: sections at headings, parents -> children, oversized elements split, metadata carried
    from ingest.chunk import chunk, ntok
    from core.models import BBox, Element, ParsedDocument

    def el(i, t, text, page, path=(), level=None):
        box = BBox(page_no=page, coordinates={"x0": 10 + i, "y0": 20, "x1": 100 + i, "y1": 50 + i})
        return Element(id=f"e{i}", element_type=t, text=text, level=level, heading_path=list(path), bbox=box,
                       meta={"page": page})

    table = "| name | qty |\n|---|---|\n" + "\n".join(f"| item number {i} with a long name | {i} |" for i in range(80))

    def mkdoc(intro):
        return ParsedDocument(doc_id="d" * 64, source="r.pdf", mime_type="application/pdf", title="Report",
                              metadata={"acl": ["hr"], "source_id": "dms/42"}, elements=[
            el(0, "title", "Report", 1, level=1),  # heading-only section: merges into the next one
            el(1, "heading", "1 Intro", 1, ["Report"], 2),
            el(2, "paragraph", intro, 1, ["Report", "1 Intro"]),
            el(3, "paragraph", "Second intro paragraph about other things. " * 8, 1, ["Report", "1 Intro"]),
            el(4, "heading", "2 Big", 2, ["Report"], 2),
            el(5, "paragraph", "lorem ipsum dolor sit amet. " * 150, 2, ["Report", "2 Big"]),
            el(6, "heading", "3 Table", 3, ["Report"], 2),
            el(7, "table", table, 3, ["Report", "3 Table"]),
            el(8, "heading", "4 End", 4, ["Report"], 2),  # small last section: merges into the previous one
            el(9, "paragraph", "bye", 4, ["Report", "4 End"]),
        ])

    intro = "The intro explains the goals of the report in plain words. " * 4
    chunks = chunk(mkdoc(intro), ingested_at="t")
    parents = {d.id: d for d in chunks if d.metadata["level"] == "parent"}
    kids = [d for d in chunks if d.metadata["level"] == "child"]
    assert [p.metadata["heading_path"] for p in parents.values()] == [["Report", "1 Intro"], ["Report", "2 Big"],
                                                                      ["Report", "4 End"]], parents
    assert parents["dddddddddddd-s0"].page_content.startswith("Report > 1 Intro\n\n# Report\n\n## 1 Intro")  # title merged in
    assert all(ntok(k.page_content) <= C.CHILD_TOKENS for k in kids)
    assert all(ntok(p.page_content) <= C.PARENT_TOKENS for p in parents.values())
    for k in kids:  # every child points at a real parent and only holds that parent's elements
        assert set(k.metadata["element_ids"]) <= set(parents[k.metadata["parent_id"]].metadata["element_ids"])
    strat = {k.metadata["chunk_strategy"] for k in kids}
    assert strat == {"structural", "recursive", "table_rows"}, strat
    rows = [k for k in kids if k.metadata["chunk_strategy"] == "table_rows"]
    assert len(rows) > 1 and all(k.page_content.startswith("Report > 3 Table\n\n| name | qty |\n|---|---|\n") for k in rows)
    k0 = kids[0].metadata
    assert k0["acl"] == ["hr"] and k0["source_id"] == "dms/42" and k0["doc_id"] == "d" * 64
    assert k0["page"] == k0["page_end"] == 1 and k0["bbox"][0]["page_no"] == 1 and k0["bbox"][0]["x0"] == 10
    assert k0["embed_text"].startswith("Report > 1 Intro\n\n") and k0["chunker_version"] == C.CHUNKER_VERSION
    last = list(parents.values())[-1].metadata  # 3 Table + 4 End merged: spans pages 3-4, one box per page
    assert (last["page"], last["page_end"]) == (3, 4) and [b["page_no"] for b in last["bbox"]] == [3, 4]
    assert [d.id for d in chunk(mkdoc(intro), ingested_at="t")] == [d.id for d in chunks]  # deterministic ids
    edited = chunk(mkdoc(intro.replace("goals", "aims")), ingested_at="t")
    old, new = ({d.metadata["content_hash"] for d in c if d.metadata["level"] == "child"} for c in (chunks, edited))
    assert len(old - new) == len(new - old) == 1  # one edited paragraph -> one child to re-embed

    # heading levels doc-wide: bookmarks win, else section numbers, else the parser's levels stay
    from ingest.parsing.assemble import relevel
    H = lambda t, lvl=3: {"type": "heading", "text": t, "level": lvl}
    pages = [(1, [{"type": "title", "text": "Paper", "level": 1}, H("Abstract"), H("1 Intro"), H("2 Method")]),
             (2, [H("2.1 Data"), H("A.2 Extra"), H("Appendix B. Tiers")])]
    assert relevel(pages, []) == "numbering"
    assert [r["level"] for _, rs in pages for r in rs] == [1, 2, 2, 2, 3, 3, 2]  # under the title, 2.1 under 2
    toc = [[1, "1 Intro", 1], [2, "2.1 Data", 2], [1, "2 Method", 2]]  # "2 Method" bookmarked on the wrong page
    assert relevel(pages, toc) == "toc"
    assert [r["level"] for _, rs in pages for r in rs][1:] == [2, 2, 4, 3, 4, 4]  # unmatched: top before the first bookmark, then below the deepest
    form = [(1, [H("Purpose of Form", 2), H("Line 1", 4)])]
    assert relevel(form, []) is None and form[0][1][1]["level"] == 4  # no bookmarks, not numbered: untouched

    # store: in-process Qdrant + temp SQLite, fake dense vectors (no model download); bm25 is the real local model
    import storage as store
    from storage import docstore, embed, vectorstore
    vectorstore.QDRANT_URL, docstore.PARENT_DB = ":memory:", tmp / "parents.db"
    calls = []

    def fake_dense(texts):
        calls.append(len(texts))
        vs = [[0.0] * C.EMBED_DIM for _ in texts]
        for v, t in zip(vs, texts):
            for w in t.lower().split():
                v[hash(w) % C.EMBED_DIM] += 1
        return vs
    embed.dense, embed.dense_query = fake_dense, lambda q: fake_dense([q])[0]
    count = lambda: (vectorstore.client().count(vectorstore.TARGET).count, docstore.count())
    store.index(chunks)
    assert calls == [len(kids)] and count() == (len(kids), len(parents))
    hits = store.search("name qty", ["hr"])
    assert hits[0].metadata["heading_path"] == ["Report", "4 End"] and "| name | qty |" in hits[0].page_content
    assert store.search("name qty", ["finance"]) == store.search("name qty", []) == []  # ACL: no shared group, nothing
    assert store.search("name qty", ["hr"], where={"source_id": "other"}) == []
    calls.clear()
    store.index(edited)  # same version id, one paragraph edited: one child embedded, the rest reuse their vectors
    assert calls == [1] and count() == (len(kids), len(parents))
    v2 = mkdoc(intro.replace("goals", "aims"))
    v2.doc_id = "e" * 64  # new file version: new chunk ids; old version's chunks are deleted after the new are in
    calls.clear()
    store.index(chunk(v2, ingested_at="t"))
    assert calls == [0] and count() == (len(kids), len(parents))  # same text -> every vector reused
    assert {r[0] for r in docstore.db().execute("SELECT doc_id FROM parents")} == {"e" * 64}

    # retriever graph: fake Gemini + fake reranker (word overlap), real Qdrant query on the doc indexed above
    from langchain_core.documents import Document
    from langchain_core.messages import AIMessage
    from rag import graph, prompts, rerank
    D = lambda cid, pid: Document(id=cid, page_content=cid, metadata={"parent_id": pid})
    assert [d.id for d in rerank.cap([D("a", "p"), D("b", "p"), D("c", "p"), D("d", "q")])] == ["a", "b", "d"]
    g = rerank.group({"q1": [(D("a", "p"), 0.9), (D("b", "p"), 0.5), (D("c", "r"), 0.1)], "q2": [(D("d", "p"), 0.6)]})
    assert set(g) == {"p"} and g["p"]["score"] == 0.9 and g["p"]["queries"] == {"q1", "q2"}  # r below RERANK_MIN
    hits = {"p": {"score": 0.9, "queries": {"q1"}}, "r": {"score": 0.8, "queries": {"q1"}},
            "s": {"score": 0.4, "queries": {"q2"}}}
    assert rerank.select(hits, ["q1", "q2"], 2) == ["p", "s"]  # q2's best parent beats r's higher score
    assert rerank.u_order([1, 2, 3, 4, 5], key=lambda x: -x) == [1, 3, 5, 4, 2] and rerank.u_order([], key=abs) == []

    embed.dense_queries = fake_dense
    rerank.score = lambda pairs: [0.9 if set(q.lower().split()) & set(t.lower().split()) else 0.0 for q, t in pairs]
    routes, llm_calls, searches = [], [], []

    class FakeLLM:
        def __init__(self, model):
            self.model = model

        def with_structured_output(self, schema):
            return SimpleNamespace(invoke=lambda msgs: (llm_calls.append(("route", msgs)), routes.pop(0))[1])

        reply = None  # set to force the answer text

        def invoke(self, msgs):
            llm_calls.append((self.model, msgs))
            if FakeLLM.reply:
                return AIMessage(FakeLLM.reply)
            return AIMessage("Qty is listed [1] [9]." if "<source" in msgs[0].content else "Hello!")
    graph.llm = FakeLLM
    real_hybrid = vectorstore.hybrid_children
    vectorstore.hybrid_children = lambda *a: searches.append(len(a[0])) or real_hybrid(*a)
    R = lambda **kw: prompts.Route(**{"route": "search", "complexity": "simple", "fallback_query": "", **kw})
    app = graph.build()
    ask = lambda msg, groups=("hr",), thread="t1": graph.turn(app, thread, msg, list(groups))

    routes.append(R(route="chitchat", standalone_query="hi"))
    assert ask("hi")["answer"] == "Hello!" and searches == []  # chit-chat never searches

    routes.append(R(standalone_query="name qty"))
    s = ask("what's the qty?")
    assert searches == [1] and 0 < len(s["docs"]) <= C.TOP_SIMPLE and len({d.id for d in s["docs"]}) == len(s["docs"])
    assert all("hr" in d.metadata["acl"] for d in s["docs"]) and "| name | qty |" in s["docs"][0].page_content
    assert s["answer"] == "Qty is listed [1] ." and [x["n"] for x in s["sources"]] == [1]  # [9] isn't a source: dropped
    assert llm_calls[-1][0] == C.ROUTER_MODEL and len(s["messages"]) == 4  # simple -> Flash-Lite; history kept

    searches.clear()
    routes.append(R(standalone_query="goals and qty", complexity="complex", sub_queries=["intro goals", "name qty"]))
    s = ask("goals and qty?", thread="t2")
    assert searches == [2] and llm_calls[-1][0] == C.ANSWER_MODEL  # both sub-queries in one Qdrant call
    assert {"eeeeeeeeeeee-s0", "eeeeeeeeeeee-s2"} <= {d.id for d in s["docs"]}  # each sub-query got its parent

    searches.clear()
    n = len(llm_calls)
    routes.append(R(standalone_query="zzz", fallback_query="yyy"))
    s = ask("zzz?", thread="t3")
    assert searches == [1, 1] and s["answer"] == graph.NOT_FOUND and len(llm_calls) == n + 1  # retry once, no answer LLM
    routes.append(R(standalone_query="name qty"))
    assert ask("qty?", groups=["finance"], thread="t4")["answer"] == graph.NOT_FOUND  # ACL: nothing readable

    routes.append(R(route="vague", standalone_query="the report", follow_up="Which part of the report?"))
    s = ask("tell me about it", thread="t5")
    assert s["answer"] == "Which part of the report?" and s["clarified"]
    routes.append(R(route="vague", standalone_query="name qty"))  # still vague after one follow-up: best guess
    s = ask("the numbers", thread="t5")
    assert s["docs"] and not s["clarified"] and prompts.CLARIFIED in llm_calls[-2][1][0].content

    graph.PARENT_MAX_TOKENS = 10  # every parent is "big": send matched children + neighbours instead
    routes.append(R(standalone_query="lorem ipsum"))
    s = ask("lorem?", thread="t6")
    big = [d for d in s["docs"] if d.id == "eeeeeeeeeeee-s1"][0]
    assert big.page_content != store.parents([big.id], ["hr"])[0].page_content and "lorem" in big.page_content
    graph.PARENT_MAX_TOKENS = C.PARENT_MAX_TOKENS
    vectorstore.hybrid_children = real_hybrid

    # filters: inside the search, on top of the ACL; a dict is a range
    assert all("table" in d.metadata["element_types"]
               for d in store.search_children(["name qty"], ["hr"], {"element_types": ["table"]})[0])
    assert store.search_children(["name qty"], ["hr"], {"page": {"gte": 5}}) == [[]]
    assert {d.metadata["page"] for d in store.search_children(["lorem"], ["hr"], {"page": {"gte": 2, "lte": 2}})[0]} == {2}

    # citations off: no [n] in the answer, no sources
    routes.append(R(standalone_query="name qty"))
    s = graph.turn(app, "t7", "qty?", ["hr"], citations=False)
    assert s["answer"] == "Qty is listed  .", s["answer"]
    assert s["sources"] == [] and prompts.NO_CITE in llm_calls[-1][1][0].content

    # the model declines: fixed refusal, no citation even if it wrote one
    FakeLLM.reply = graph.NOT_FOUND + " [1]"
    routes.append(R(standalone_query="name qty"))
    s = ask("qty?", thread="t8")
    assert s["answer"] == graph.NOT_FOUND and s["sources"] == []
    FakeLLM.reply = None

    # HTTP: /retrieve (no LLM) and /chat, through the same graph
    import api
    api.rag.cache_clear()
    http = __import__("fastapi.testclient", fromlist=["TestClient"]).TestClient(api.app)
    n = len(llm_calls)
    r = http.post("/retrieve", json={"query": "name qty", "groups": ["hr"], "k": 2})
    res = r.json()["results"]
    assert r.status_code == 200 and 0 < len(res) <= 2 and "| name | qty |" in res[0]["text"] and res[0]["score"] >= C.RERANK_MIN
    assert len(llm_calls) == n  # retrieval only
    r = http.post("/retrieve", json={"query": "name qty", "groups": ["hr"], "filters": {"source_id": ["other"]}})
    assert r.json()["results"] == []
    assert http.post("/retrieve", json={"query": "", "groups": ["hr"]}).status_code == 422
    routes.append(R(standalone_query="name qty"))
    r = http.post("/chat", json={"message": "qty?", "groups": ["hr"], "filters": {"element_types": ["table"]}}).json()
    assert r["route"] == "search" and r["thread_id"] and r["sources"][0]["n"] == 1 and r["sources"][0]["id"]
    routes.append(R(route="chitchat", standalone_query="thanks"))
    r2 = http.post("/chat", json={"message": "thanks", "groups": ["hr"], "thread_id": r["thread_id"]}).json()
    assert r2["thread_id"] == r["thread_id"] and r2["sources"] == []
    routes.append(R(standalone_query="name qty"))
    r = http.post("/chat", json={"message": "qty?", "groups": ["hr"], "citations": False}).json()
    assert "[" not in r["answer"] and r["sources"] == []
    store.delete("dms/42")
    assert count() == (0, 0)

    # API: upload -> parsed doc + files on disk; a "../" filename can't escape the output dir
    import os
    from fastapi.testclient import TestClient
    import api
    api.OUT = tmp / "api_out"
    client = TestClient(api.app)
    r = client.post("/parse", files={"file": ("../../evil.md", (tmp / "a.md").read_bytes())})
    assert r.status_code == 200 and r.json()["elements"][0]["element_type"] == "heading", r.text
    assert (api.OUT / "evil.md").exists() and r.json()["source"] == "evil.md"
    os.environ.pop("GEMINI_API_KEY", None)
    r = client.post("/parse", files={"file": ("a.md", b"# x")}, data={"acl": "hr, finance"})
    assert r.status_code == 200 and r.json()["metadata"]["vlm"].startswith("skipped")  # no key: parse still works
    import json
    line = json.loads((api.OUT / "a.chunks.jsonl").read_text().splitlines()[0])  # chunked even without the VLM
    assert line["metadata"]["acl"] == ["hr", "finance"] and line["metadata"]["source_id"] == "a.md"

    # ingest job: 202 + id, runs parse -> enrich -> index in the background (fake embedder, in-memory Qdrant from above)
    assert client.post("/ingest", files={"file": ("e.pdf", b"")}).status_code == 422  # rejected before queueing
    r = client.post("/ingest", files={"file": ("b.md", (tmp / "a.md").read_bytes())}, data={"acl": "hr", "source_id": "kb/b"})
    assert r.status_code == 202 and r.json()["status"] == "queued", r.text
    api.WORKER.submit(lambda: None).result()  # one worker: this returns after the job
    job = client.get(f"/ingest/{r.json()['id']}").json()
    assert job["status"] == "done" and set(job["seconds"]) == {"parse", "enrich", "index", "total"} and job["source_id"] == "kb/b" and job["children"] == job["embedded"] > 0, job
    assert store.search("goals", ["hr"]) and not store.search("goals", ["finance"])
    assert client.get("/ingest/nope").status_code == 404
    print("all checks passed")


if __name__ == "__main__":
    test()
