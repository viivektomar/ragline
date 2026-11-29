"""Write VLM answers back into the parsed document."""
from core.config import PROSE
from core.models import Element, ParsedDocument
from .gemini import MODEL


def length_check(new: str, old: str) -> str:
    """Cheap hallucination tripwire: a faithful transcription is roughly as long as the (bad) OCR of the same ink."""
    ratio = len(new) / max(1, len(old))
    return "ok" if 0.5 <= ratio <= 2.0 else f"length_mismatch({ratio:.1f}x)"


def apply_region(el: Element, text: str, finish=None):
    if not text:  # keep the OCR text rather than replace it with nothing
        el.meta.update(needs_vlm=False, vlm_check=f"no_text({finish})")
        return
    el.meta.update(ocr_text=el.text, needs_vlm=False, source="vlm", vlm_model=MODEL, vlm_check=length_check(text, el.text))
    el.text = text


def apply_figure(el: Element, text: str, finish=None):
    """Images inside text documents are read by the VLM only: its transcription goes into el.text,
    shown under the image in markdown. No answer -> nothing is written."""
    el.meta.update(vlm_model=MODEL, vlm_check="ok" if text else f"no_text({finish})")
    if text:
        el.meta["source"] = "vlm"
        el.text = text


def apply_page(doc: ParsedDocument, pno: int, text: str, finish=None):
    """Whole-page transcription replaces the page's OCR'd prose; tables and figures stay."""
    if not text:
        doc.metadata["pages"][pno - 1].update(needs_vlm=None, vlm_done=MODEL, vlm_check=f"no_text({finish})")
        return
    idx = [i for i, e in enumerate(doc.elements) if e.meta.get("page") == pno and e.element_type in PROSE]
    if not idx:
        return
    old = [doc.elements[i] for i in idx]
    ocr_text = " ".join(e.text for e in old)
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    new = [Element(id=f"{doc.doc_id[:12]}-p{pno}-v{k}", element_type="paragraph", text=b, heading_path=old[0].heading_path,
                   meta={"parser": "vlm", "page": pno, "source": "vlm", "vlm_model": MODEL}) for k, b in enumerate(blocks)]
    doc.elements[idx[0]:idx[0]] = new  # insert where the page's prose started...
    drop = {id(e) for e in old}
    doc.elements = [e for e in doc.elements if id(e) not in drop]  # ...then remove the OCR'd prose
    page = doc.metadata["pages"][pno - 1]
    page.update(needs_vlm=None, vlm_done=MODEL, vlm_check=length_check(text, ocr_text), ocr_text=ocr_text)
