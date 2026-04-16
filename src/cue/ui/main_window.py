"""Main always-on-top window combining transcript, suggestion, and status."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QMainWindow, QVBoxLayout, QWidget, QSplitter

from cue.config import cfg
from cue.ui.transcript_widget import TranscriptWidget
from cue.ui.suggestion_widget import SuggestionWidget
from cue.ui.status_widget import StatusWidget


class MainWindow(QMainWindow):
    # Signals from background tasks (emitted from any thread via Qt.QueuedConnection)
    sig_transcript = Signal(str, str)      # speaker, text
    sig_suggestion_start = Signal()
    sig_suggestion_token = Signal(str)
    sig_suggestion_end = Signal(float)     # ttft seconds
    sig_status = Signal(str)               # state text
    sig_model = Signal(str)
    sig_boost = Signal(bool)

    # Signals emitted by UI (hotkeys) out to the backend
    sig_force_suggest = Signal()
    sig_toggle_boost = Signal()
    sig_clear_dialog = Signal()
    sig_toggle_session = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("cue")

        flags = Qt.WindowType.FramelessWindowHint
        if cfg.ui.always_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        self.setWindowFlags(flags)
        self.setWindowOpacity(cfg.ui.opacity)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)

        self.resize(420, 620)

        self.transcript = TranscriptWidget()
        self.suggestion = SuggestionWidget()
        self.status = StatusWidget()

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.transcript)
        splitter.addWidget(self.suggestion)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([220, 360])

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.status)
        self.setCentralWidget(container)

        # Wire internal signals
        self.sig_transcript.connect(self.transcript.append_message)
        self.sig_suggestion_start.connect(self.suggestion.start_new)
        self.sig_suggestion_token.connect(self.suggestion.append_token)
        self.sig_suggestion_end.connect(self.status.set_ttft)
        self.sig_status.connect(self.status.set_state)
        self.sig_model.connect(self.status.set_model)
        self.sig_boost.connect(self.status.set_boost)

        # Window drag support (frameless)
        self._drag_pos = None

        self.status.set_state("idle")
        self.status.set_model(cfg.llm.default_model)

    # ── window drag ────────────────────────────────────────────────
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event):
        self._drag_pos = None

    # ── hotkey targets (called from main thread via signals) ───────
    def toggle_visible(self) -> None:
        if self.isVisible():
            self.hide()
        else:
            self.show()
            self.raise_()

    def clear_all(self) -> None:
        self.transcript.clear_all()
        self.suggestion.clear_all()
