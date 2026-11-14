"""Document ingestion: any file -> ParsedDocument (elements + markdown). See pipeline.py for the flow."""
from .document import parse
from .models import BBox, Element, ParsedDocument

__all__ = ["parse", "BBox", "Element", "ParsedDocument"]
