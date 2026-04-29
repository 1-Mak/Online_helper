"""Status bar — model, latency, session state with colored state indicator."""

from __future__ import annotations

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QLabel


# state → (dot color, label color override or None for muted)
_STATE_COLORS: dict[str, str] = {
    "idle": "#6a6e78",
    "listening": "#6fcf7a",
    "paused": "#ffb86b",
    "loading stt": "#7ab4ff",
    "warming llm": "#7ab4ff",
    "thinking": "#ffd56b",
    "thinking (early)": "#ffd56b",
    "ready": "#6fcf7a",
    "superseded": "#6a6e78",
    "restart required": "#ffb86b",
    "error": "#ff7a7a",
}


def _color_for_state(state: str) -> str:
    if state in _STATE_COLORS:
        return _STATE_COLORS[state]
    # Handle prefixed states like "error: them capture" or "profile: 1c_exam".
    head = state.split(":", 1)[0].strip()
    if head in _STATE_COLORS:
        return _STATE_COLORS[head]
    return "#6a6e78"


class StatusWidget(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFont(QFont("Segoe UI", 9))
        self.setStyleSheet(
            "QLabel {"
            "  background-color: #14141a;"
            "  color: #b6bac2;"
            "  padding: 5px 12px;"
            "  border: none;"
            "  border-top: 1px solid #23232c;"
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
        dot_color = _color_for_state(self._state)
        # Unicode bullet acts as the state LED.
        dot = f"<span style='color:{dot_color}; font-size:14pt;'>●</span>"
        state_html = (
            f"<span style='color:#dde0e5; font-weight:600;'>{self._state}</span>"
        )
        sep = "<span style='color:#3a3a44;'> &nbsp;·&nbsp; </span>"
        model_html = (
            f"<span style='color:#9aa0a8;'>{self._model or '-'}</span>"
        )
        if self._ttft:
            ttft_html = f"<span style='color:#9aa0a8;'>ttft {self._ttft:.2f}s</span>"
        else:
            ttft_html = "<span style='color:#5a5e68;'>ttft -</span>"
        boost_html = ""
        if self._boost:
            boost_html = (
                sep
                + "<span style='color:#ffb86b; font-weight:700; "
                "letter-spacing:0.5px;'>BOOST</span>"
            )
        self.setText(
            f"{dot}&nbsp;&nbsp;{state_html}{sep}{model_html}{sep}{ttft_html}{boost_html}"
        )
