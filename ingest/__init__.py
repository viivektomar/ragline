"""Ingestion: any file -> ParsedDocument -> chunks. Stages, in order: parsing -> vlm -> chunk (then storage indexes them)."""
from .parsing import parse

__all__ = ["parse"]
