"""Main always-on-top window combining transcript, suggestion, and status."""

from __future__ import annotations

import sys

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from cue.config import cfg
from cue.ui.transcript_widget import TranscriptWidget
from cue.ui.suggestion_widget import SuggestionWidget
from cue.ui.status_widget import StatusWidget


# Win32 constants for WM_NCHITTEST-based resize on a frameless window
_WM_NCHITTEST = 0x0084
_HTCLIENT = 1
_HTLEFT, _HTRIGHT, _HTTOP = 10, 11, 12
_HTTOPLEFT, _HTTOPRIGHT = 13, 14
_HTBOTTOM, _HTBOTTOMLEFT, _HTBOTTOMRIGHT = 15, 16, 17

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _MSG(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("message", wintypes.UINT),
            ("wParam", wintypes.WPARAM),
            ("lParam", wintypes.LPARAM),
            ("time", wintypes.DWORD),
            ("pt_x", wintypes.LONG),
            ("pt_y", wintypes.LONG),
        ]

    # Windows 10 2004+: hides window from any screen-capture API
    # (Zoom/OBS/Teams/native capture) while still visible to the user.
    _WDA_EXCLUDEFROMCAPTURE = 0x11

    def _exclude_from_capture(hwnd: int) -> bool:
        return bool(
            ctypes.windll.user32.SetWindowDisplayAffinity(
                wintypes.HWND(hwnd), _WDA_EXCLUDEFROMCAPTURE
            )
        )


class MainWindow(QMainWindow):
    RESIZE_MARGIN = 6  # px border that triggers resize cursor on a frameless window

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
    sig_open_context = Signal(int)  # tab index: 0 notes, 1 files, 2 prompt
    sig_panic = Signal()             # hide + clear + pause in one shot
    sig_switch_profile = Signal(str)  # emitted when user picks a profile
    sig_open_devices = Signal()      # emitted when ⚙ Устройства clicked

    def __init__(self):
        super().__init__()
        # Bland title so it doesn't stand out in task manager / window lists.
        self.setWindowTitle("Notes")

        # Plain frameless Window (not Tool) so the OS gives us a taskbar
        # entry — otherwise "minimize to taskbar" has nowhere to go.
        flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window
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
        splitter.setHandleWidth(2)
        splitter.setStyleSheet(
            "QSplitter::handle { background-color: #23232c; }"
            "QSplitter::handle:hover { background-color: #3a3a48; }"
        )

        title_bar = self._build_title_bar()
        context_bar = self._build_context_bar()
        hint_bar = self._build_hint_bar()

        container = QWidget()
        container.setStyleSheet("background-color: #17171c;")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(title_bar)
        layout.addWidget(context_bar)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.status)
        layout.addWidget(hint_bar)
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

    # ── title bar (custom, since window is frameless) ──────────────
    def _build_title_bar(self) -> QWidget:
        bar = QWidget()
        bar.setFixedHeight(30)
        bar.setStyleSheet(
            "background-color: #0f0f14;"
            "border-bottom: 1px solid #23232c;"
        )
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(12, 0, 0, 0)
        layout.setSpacing(0)

        dot = QLabel("●")
        dot.setStyleSheet(
            "color:#7ab4ff; font-size:9pt; background:transparent;"
            "padding-right: 8px;"
        )
        layout.addWidget(dot)

        title = QLabel("Notes")
        title.setStyleSheet(
            "color:#b6bac2; font-family:'Segoe UI'; font-size:10pt;"
            "font-weight:600; letter-spacing:0.3px; background:transparent;"
        )
        layout.addWidget(title)
        layout.addStretch(1)

        base = (
            "QPushButton {"
            "  background: transparent;"
            "  color: #b6bac2;"
            "  border: none;"
            "  min-width: 42px; max-width: 42px;"
            "  min-height: 30px; max-height: 30px;"
            "  font-family: 'Segoe UI Symbol','Segoe UI';"
            "  font-size: 12px;"
            "}"
            "QPushButton:hover { background-color: #1e1e26; color:#ffffff; }"
            "QPushButton:pressed { background-color: #2a2a34; }"
        )
        close_css = (
            "QPushButton {"
            "  background: transparent; color:#b6bac2; border:none;"
            "  min-width: 42px; max-width: 42px;"
            "  min-height: 30px; max-height: 30px;"
            "  font-family: 'Segoe UI Symbol','Segoe UI'; font-size: 12px;"
            "}"
            "QPushButton:hover { background-color: #c42b1c; color:#ffffff; }"
            "QPushButton:pressed { background-color: #8b1f14; color:#ffffff; }"
        )

        self._btn_min = QPushButton("\u2013")  # –
        self._btn_max = QPushButton("\u25a1")  # ☐
        btn_close = QPushButton("\u2715")      # ✕

        for b, css in (
            (self._btn_min, base),
            (self._btn_max, base),
            (btn_close, close_css),
        ):
            b.setStyleSheet(css)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            layout.addWidget(b)

        self._btn_min.clicked.connect(self.showMinimized)
        self._btn_max.clicked.connect(self._toggle_maximized)
        btn_close.clicked.connect(self.close)
        return bar

    def _toggle_maximized(self) -> None:
        if self.isMaximized():
            self.showNormal()
            self._btn_max.setText("\u25a1")  # ☐
        else:
            self.showMaximized()
            self._btn_max.setText("\u2750")  # ❐ restore-looking

    # ── context bar ────────────────────────────────────────────────
    def _build_context_bar(self) -> QWidget:
        bar = QWidget()
        bar.setStyleSheet(
            "background-color: #14141a;"
            "border-bottom: 1px solid #23232c;"
        )
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(6)

        btn_style = (
            "QPushButton {"
            "  background-color: #1e1e26;"
            "  color: #c8cbd2;"
            "  border: 1px solid #2a2a34;"
            "  border-radius: 4px;"
            "  padding: 4px 10px;"
            "  font-family: 'Segoe UI';"
            "  font-size: 10pt;"
            "}"
            "QPushButton:hover {"
            "  background-color: #25252f;"
            "  color: #ffffff;"
            "  border-color: #3a3a48;"
            "}"
            "QPushButton:pressed { background-color: #2d2d38; }"
        )

        self._profile_combo = QComboBox()
        self._profile_combo.setStyleSheet(
            "QComboBox {"
            "  background-color: #1e1e26;"
            "  color: #e4e6ea;"
            "  border: 1px solid #3a3a48;"
            "  border-radius: 4px;"
            "  padding: 4px 10px;"
            "  font-family: 'Segoe UI';"
            "  font-size: 10pt;"
            "  font-weight: 600;"
            "  min-width: 120px;"
            "}"
            "QComboBox:hover { border-color: #4a4a60; }"
            "QComboBox::drop-down {"
            "  border: none; width: 20px;"
            "  subcontrol-origin: padding; subcontrol-position: right center;"
            "}"
            "QComboBox::down-arrow {"
            "  width: 0; height: 0;"
            "  border-left: 4px solid transparent;"
            "  border-right: 4px solid transparent;"
            "  border-top: 5px solid #7ab4ff;"
            "  margin-right: 6px;"
            "}"
            "QComboBox QAbstractItemView {"
            "  background-color: #1c1c22;"
            "  color: #e4e6ea;"
            "  border: 1px solid #2a2a34;"
            "  selection-background-color: #2a3a5a;"
            "  outline: 0;"
            "  padding: 2px;"
            "}"
        )
        self._profile_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self._profile_combo.currentTextChanged.connect(self._on_profile_changed)
        layout.addWidget(self._profile_combo)

        # Thin vertical separator
        sep = QLabel()
        sep.setFixedWidth(1)
        sep.setStyleSheet("background-color: #2a2a34; margin: 4px 2px;")
        layout.addWidget(sep)

        labels = [("Заметки", 0), ("Файлы", 1), ("Промпт", 2)]
        for label, idx in labels:
            btn = QPushButton(label)
            btn.setStyleSheet(btn_style)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, i=idx: self.sig_open_context.emit(i))
            layout.addWidget(btn)
        layout.addStretch(1)

        devices_btn = QPushButton("⚙ Устройства")
        devices_btn.setStyleSheet(btn_style)
        devices_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        devices_btn.clicked.connect(self.sig_open_devices.emit)
        layout.addWidget(devices_btn)

        self._toggle_transcript_btn = QPushButton("Скрыть реплики")
        self._toggle_transcript_btn.setStyleSheet(btn_style)
        self._toggle_transcript_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._toggle_transcript_btn.clicked.connect(self._on_toggle_transcript)
        layout.addWidget(self._toggle_transcript_btn)
        return bar

    def set_profiles(self, profiles: list[str], current: str) -> None:
        """Populate the profile dropdown without emitting a spurious switch."""
        self._profile_combo.blockSignals(True)
        self._profile_combo.clear()
        self._profile_combo.addItems(profiles)
        if current in profiles:
            self._profile_combo.setCurrentText(current)
        self._profile_combo.blockSignals(False)

    def _on_profile_changed(self, name: str) -> None:
        if name:
            self.sig_switch_profile.emit(name)

    def _on_toggle_transcript(self) -> None:
        visible = not self.transcript.isVisible()
        self.transcript.setVisible(visible)
        self._toggle_transcript_btn.setText(
            "Скрыть реплики" if visible else "Показать реплики"
        )

    # ── hotkey hint bar ────────────────────────────────────────────
    def _build_hint_bar(self) -> QWidget:
        bar = QWidget()
        bar.setStyleSheet(
            "background-color: #0f0f14;"
            "border-top: 1px solid #23232c;"
        )
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(10, 5, 10, 5)
        layout.setSpacing(10)
        layout.addStretch(1)

        pill_css = (
            "QLabel {"
            "  background-color: #1e1e26;"
            "  color: #9aa0a8;"
            "  border: 1px solid #2a2a34;"
            "  border-radius: 3px;"
            "  padding: 1px 6px;"
            "  font-family: 'Consolas','Segoe UI';"
            "  font-size: 8pt;"
            "  font-weight: 600;"
            "}"
        )
        caption_css = (
            "QLabel {"
            "  color: #6a6e78;"
            "  font-family: 'Segoe UI';"
            "  font-size: 9pt;"
            "  background: transparent;"
            "}"
        )
        for key, text in (("F6", "подсказка"), ("F7", "скрыть"), ("F8", "паника")):
            pill = QLabel(key)
            pill.setStyleSheet(pill_css)
            pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
            caption = QLabel(text)
            caption.setStyleSheet(caption_css)
            layout.addWidget(pill)
            layout.addWidget(caption)
            layout.addSpacing(6)
        layout.addStretch(1)
        return bar

    # ── screen-capture exclusion (Windows) ─────────────────────────
    def showEvent(self, event):
        super().showEvent(event)
        if sys.platform == "win32":
            try:
                _exclude_from_capture(int(self.winId()))
            except Exception:
                pass  # older Windows: falls back to just being on-top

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

    # ── native edge-resize (Windows) ───────────────────────────────
    def nativeEvent(self, eventType, message):
        if sys.platform == "win32" and eventType == b"windows_generic_MSG":
            msg = _MSG.from_address(int(message))
            if msg.message == _WM_NCHITTEST:
                sx = ctypes.c_short(msg.lParam & 0xFFFF).value
                sy = ctypes.c_short((msg.lParam >> 16) & 0xFFFF).value
                pt = self.mapFromGlobal(QPoint(sx, sy))
                x, y = pt.x(), pt.y()
                w, h = self.width(), self.height()
                m = self.RESIZE_MARGIN
                on_left, on_right = x < m, x > w - m
                on_top, on_bottom = y < m, y > h - m

                if on_top and on_left:
                    return True, _HTTOPLEFT
                if on_top and on_right:
                    return True, _HTTOPRIGHT
                if on_bottom and on_left:
                    return True, _HTBOTTOMLEFT
                if on_bottom and on_right:
                    return True, _HTBOTTOMRIGHT
                if on_left:
                    return True, _HTLEFT
                if on_right:
                    return True, _HTRIGHT
                if on_top:
                    return True, _HTTOP
                if on_bottom:
                    return True, _HTBOTTOM
                # inside → let Qt/child widgets handle it normally
        return super().nativeEvent(eventType, message)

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
