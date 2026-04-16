"""Suggestion widget — large font area that streams LLM tokens."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QTextCursor, QFont
from PySide6.QtWidgets import QTextEdit


class SuggestionWidget(QTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        font = QFont("Segoe UI", 12)
        self.setFont(font)
        self.setStyleSheet(
            "QTextEdit {"
            "  background-color: rgba(32, 32, 40, 235);"
            "  color: #f0f0f0;"
            "  border: none;"
            "  padding: 10px;"
            "}"
        )

    def start_new(self) -> None:
        """Clear and prepare for a fresh stream."""
        self.clear()

    def append_token(self, token: str) -> None:
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(token)
        sb = self.verticalScrollBar()
        sb.setValue(sb.maximum())

    def clear_all(self) -> None:
        self.clear()
