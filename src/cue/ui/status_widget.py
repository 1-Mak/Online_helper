"""Status bar — model, latency, session state."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QLabel


class StatusWidget(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFont(QFont("Consolas", 8))
        self.setStyleSheet(
            "QLabel {"
            "  background-color: rgba(12, 12, 16, 230);"
            "  color: #888888;"
            "  padding: 3px 8px;"
            "  border: none;"
            "}"
        )
        self._state = "idle"
        self._model = ""
        self._ttft = 0.0
        self._boost = False
        self._refresh()

    def set_state(self, state: str) -> None:
        self._state = state
        self._refresh()

    def set_model(self, model: str) -> None:
        self._model = model.replace("claude-", "").split("-2025")[0]
        self._refresh()

    def set_ttft(self, seconds: float) -> None:
        self._ttft = seconds
        self._refresh()

    def set_boost(self, boost: bool) -> None:
        self._boost = boost
        self._refresh()

    def _refresh(self) -> None:
        boost_mark = " [BOOST]" if self._boost else ""
        ttft = f"ttft {self._ttft:.2f}s" if self._ttft else "ttft -"
        self.setText(f"{self._state}  |  {self._model or '-'}  |  {ttft}{boost_mark}")
