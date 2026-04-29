"""Transcript widget — scrolling read-only log with color-coded speakers."""

from __future__ import annotations

from PySide6.QtGui import QTextCursor, QTextCharFormat, QColor, QFont
from PySide6.QtWidgets import QTextEdit


_BG = "#14141a"
_THEM = "#7ab4ff"   # examiner
_ME = "#a8d78f"     # Ivan
_PREFIX = "#5a5e68"


class TranscriptWidget(QTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.setFont(QFont("Segoe UI", 10))
        self.setStyleSheet(
            "QTextEdit {"
            f"  background-color: {_BG};"
            "  color: #b6bac2;"
            "  border: none;"
            "  padding: 8px 10px;"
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

    def append_message(self, speaker: str, text: str) -> None:
        prefix_fmt = QTextCharFormat()
        prefix_fmt.setForeground(QColor(_PREFIX))
        prefix_fmt.setFontWeight(QFont.Weight.DemiBold)

        body_fmt = QTextCharFormat()
        if speaker == "them":
            body_fmt.setForeground(QColor(_THEM))
            prefix = "  них  "
        else:
            body_fmt.setForeground(QColor(_ME))
            prefix = "  мои  "

        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if self.toPlainText() and not self.toPlainText().endswith("\n"):
            cursor.insertText("\n")
        cursor.insertText(prefix, prefix_fmt)
        cursor.insertText(" " + text, body_fmt)
        cursor.insertText("\n")

        sb = self.verticalScrollBar()
        sb.setValue(sb.maximum())

    def clear_all(self) -> None:
        self.clear()
