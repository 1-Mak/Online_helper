"""Suggestion widget — streams LLM tokens and renders structured output.

The system prompt forbids markdown, so the model outputs plain text with a
specific structure: opening sentence, blank line, "- " bullets, optional
"осторожно:" trap line. We parse and style it ourselves on each token.
"""

from __future__ import annotations

import html
import re

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QTextBrowser


_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def _inline(text: str) -> str:
    """HTML-escape + convert markdown **bold** into <b>.

    Model tends to emit `**слово**` for emphasis; without this the asterisks
    render literally. Escape first so user text can't inject tags, then run
    the substitution on the safe output.
    """
    return _BOLD_RE.sub(r"<b>\1</b>", html.escape(text))


# Palette (shared conceptually with the rest of the chrome)
_BG = "#17171c"
_TEXT = "#eef0f3"
_MUTED = "#9aa0a8"
_BULLET_MARK = "#7ab4ff"
_WARN_BG = "rgba(255, 184, 107, 0.10)"
_WARN_BORDER = "#ffb86b"


class SuggestionWidget(QTextBrowser):
    # Coalesce per-token renders: every append_token arms this timer, render
    # fires once per ~60ms. setHtml re-parses the full document on each call,
    # so batching 3-5 tokens into one render is ~5-10x cheaper at ~50 tok/s.
    _RENDER_INTERVAL_MS = 60

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setOpenExternalLinks(False)
        self._buffer: str = ""
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(self._RENDER_INTERVAL_MS)
        self._render_timer.timeout.connect(self._render)
        self.setStyleSheet(
            "QTextBrowser {"
            f"  background-color: {_BG};"
            f"  color: {_TEXT};"
            "  border: none;"
            "  padding: 14px 16px 16px 16px;"
            "  font-family: 'Segoe UI';"
            "  selection-background-color: #2a3a5a;"
            "}"
            "QScrollBar:vertical {"
            "  background: transparent; width: 8px; margin: 2px 0;"
            "}"
            "QScrollBar::handle:vertical {"
            "  background: #3a3a44; border-radius: 4px; min-height: 24px;"
            "}"
            "QScrollBar::handle:vertical:hover { background: #4a4a58; }"
            "QScrollBar::add-line, QScrollBar::sub-line { height: 0; }"
        )
        self._render()

    # ── public API used by MainWindow signals ─────────────────────
    def start_new(self) -> None:
        self._render_timer.stop()
        self._buffer = ""
        self._render()  # immediate — user sees clean slate

    def append_token(self, token: str) -> None:
        self._buffer += token
        # Don't render now; let the timer coalesce the next 60ms of tokens.
        # When the stream pauses for >60ms (or finishes), the timer fires.
        if not self._render_timer.isActive():
            self._render_timer.start()

    def clear_all(self) -> None:
        self._render_timer.stop()
        self._buffer = ""
        self._render()

    # ── rendering ─────────────────────────────────────────────────
    def _render(self) -> None:
        html_out = self._format(self._buffer)
        self.setHtml(html_out)
        sb = self.verticalScrollBar()
        sb.setValue(sb.maximum())

    @staticmethod
    def _format(text: str) -> str:
        if not text.strip():
            return (
                f"<div style='color:{_MUTED}; font-size:11pt; font-style:italic; "
                "margin-top:4px;'>"
                "ожидание подсказки…</div>"
            )

        # Split into paragraphs on blank lines. First non-empty para is the
        # opening (render big/bold). Subsequent paragraphs are body: lines
        # starting with "-" become bullets, lines with "осторожно" become
        # a warning. Everything else is normal text.
        paragraphs = [p.strip("\n") for p in text.split("\n\n")]
        paragraphs = [p for p in paragraphs if p.strip()]

        out: list[str] = []
        for i, para in enumerate(paragraphs):
            if i == 0:
                out.append(
                    "<div style='font-size:15pt; font-weight:700; "
                    "color:#ffffff; line-height:1.30; "
                    "margin: 0 0 12px 0; letter-spacing:0.2px;'>"
                    f"{_inline(para).replace(chr(10), '<br>')}"
                    "</div>"
                )
                continue

            lines = para.split("\n")
            rendered_lines: list[str] = []
            warn_lines: list[str] = []
            for raw in lines:
                line = raw.strip()
                if not line:
                    continue
                low = line.lower()
                if line.startswith("-") or line.startswith("•"):
                    body = _inline(line.lstrip("-• ").strip())
                    rendered_lines.append(
                        "<div style='font-size:11.5pt; color:#e4e6ea; "
                        "margin: 5px 0 5px 4px; line-height:1.45;'>"
                        f"<span style='color:{_BULLET_MARK}; "
                        "font-weight:700;'>▸</span>&nbsp;"
                        f"{body}</div>"
                    )
                elif low.startswith("осторожно") or low.startswith("warning"):
                    body = _inline(line)
                    warn_lines.append(body)
                else:
                    body = _inline(line)
                    rendered_lines.append(
                        "<div style='font-size:12pt; color:#dde0e5; "
                        "margin: 5px 0; line-height:1.48;'>"
                        f"{body}</div>"
                    )
            if warn_lines:
                # Render all warnings in the paragraph as one highlighted block.
                body = "<br>".join(warn_lines)
                rendered_lines.append(
                    "<div style='"
                    f"background:{_WARN_BG}; "
                    f"border-left: 3px solid {_WARN_BORDER}; "
                    "padding: 8px 12px; "
                    "margin: 10px 0 4px 0; "
                    f"color:{_WARN_BORDER}; "
                    "font-size:11pt; font-weight:600; "
                    "line-height:1.4;'>"
                    f"⚠ {body}</div>"
                )
            out.append("".join(rendered_lines))
        return "".join(out)
