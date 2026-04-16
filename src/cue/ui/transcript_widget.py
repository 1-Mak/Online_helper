"""Transcript widget — scrolling read-only log with color-coded speakers."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QTextCursor, QTextCharFormat, QColor, QFont
from PySide6.QtWidgets import QTextEdit


class TranscriptWidget(QTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        font = QFont("Consolas", 9)
        self.setFont(font)
        self.setStyleSheet(
            "QTextEdit {"
            "  background-color: rgba(20, 20, 24, 220);"
            "  color: #cccccc;"
            "  border: none;"
            "  padding: 6px;"
            "}"
        )

    def append_message(self, speaker: str, text: str) -> None:
        fmt = QTextCharFormat()
        if speaker == "them":
            fmt.setForeground(QColor("#7ab4ff"))  # blue
            prefix = "них: "
        else:
            fmt.setForeground(QColor("#a8d78f"))  # green
            prefix = "мои: "

        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not self.toPlainText().endswith("\n") and self.toPlainText():
            cursor.insertText("\n")
        cursor.insertText(prefix + text, fmt)
        cursor.insertText("\n")

        # autoscroll
        sb = self.verticalScrollBar()
        sb.setValue(sb.maximum())

    def clear_all(self) -> None:
        self.clear()
