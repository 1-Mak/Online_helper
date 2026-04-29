"""File loader: txt, md, docx, pdf → plain text."""

from __future__ import annotations

from pathlib import Path

from cue.utils.logging import logger


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _load_docx(path: Path) -> str:
    from docx import Document
    doc = Document(str(path))
    return "\n".join(par.text for par in doc.paragraphs if par.text.strip())


def _load_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise RuntimeError(f"pypdf not installed — can't read {path.name}") from e
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


EXT_HANDLERS = {
    ".txt": _load_text,
    ".md": _load_text,
    ".docx": _load_docx,
    ".pdf": _load_pdf,
}

SUPPORTED_EXT = set(EXT_HANDLERS.keys())


def load_file(path: Path) -> str:
    handler = EXT_HANDLERS.get(path.suffix.lower())
    if handler is None:
        raise ValueError(f"Unsupported format: {path.suffix}")
    try:
        text = handler(path)
    except Exception as e:
        logger.exception("Failed to load {}: {}", path.name, e)
        raise
    return text


def approx_tokens(text: str) -> int:
    """Rough token estimate: 1 token ≈ 3 chars for Russian, 4 for English."""
    return len(text) // 3 if text else 0
