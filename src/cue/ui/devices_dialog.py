"""Device-picker dialog: choose mic + system-sound (loopback) endpoints.

Once Ivan picks a device here, it is pinned by NAME — the capture code
refuses to silently reroute to a default if that device later disappears.
This is deliberate: a webcam that hot-plugs a second mic mid-exam must not
hijack the stream.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from cue.audio.devices import list_loopback_devices, list_mic_devices


class DevicesDialog(QDialog):
    sig_applied = Signal(str, str)  # (mic_name, loopback_name)

    def __init__(self, mic_name: str, loopback_name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Cue — устройства")
        self.setModal(True)
        self.resize(420, 200)
        self.setStyleSheet(
            "QDialog { background-color: #17171c; }"
            "QLabel { color: #dde0e5; font-family: 'Segoe UI'; font-size: 10pt; }"
            "QComboBox {"
            "  background-color: #1e1e26; color: #e4e6ea;"
            "  border: 1px solid #3a3a48; border-radius: 4px;"
            "  padding: 5px 10px; font-family: 'Segoe UI'; font-size: 10pt;"
            "  min-width: 250px;"
            "}"
            "QComboBox:hover { border-color: #4a4a60; }"
            "QComboBox::drop-down { border: none; width: 20px; }"
            "QComboBox::down-arrow {"
            "  width: 0; height: 0;"
            "  border-left: 4px solid transparent;"
            "  border-right: 4px solid transparent;"
            "  border-top: 5px solid #7ab4ff;"
            "  margin-right: 6px;"
            "}"
            "QComboBox QAbstractItemView {"
            "  background-color: #1c1c22; color: #e4e6ea;"
            "  border: 1px solid #2a2a34;"
            "  selection-background-color: #2a3a5a;"
            "  outline: 0; padding: 2px;"
            "}"
            "QPushButton {"
            "  background-color: #1e1e26; color: #c8cbd2;"
            "  border: 1px solid #2a2a34; border-radius: 4px;"
            "  padding: 6px 16px; font-family: 'Segoe UI'; font-size: 10pt;"
            "  min-width: 80px;"
            "}"
            "QPushButton:hover { background-color: #25252f; color: #ffffff; }"
            "QPushButton:default { border-color: #7ab4ff; color: #ffffff; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        note = QLabel(
            "Выбранные устройства зафиксированы по имени. Если устройство "
            "временно отключится, cue не переключится на дефолт — выбери "
            "другое или подключи обратно."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #9aa0a8; font-size: 9pt;")
        root.addWidget(note)

        self._mic_combo = self._build_row(
            root, "Микрофон (мои)", list_mic_devices(), mic_name,
        )
        self._lb_combo = self._build_row(
            root, "Звук системы (них)", list_loopback_devices(), loopback_name,
        )

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel_btn = QPushButton("Отмена")
        cancel_btn.clicked.connect(self.reject)
        apply_btn = QPushButton("Применить")
        apply_btn.setDefault(True)
        apply_btn.clicked.connect(self._on_apply)
        buttons.addWidget(cancel_btn)
        buttons.addWidget(apply_btn)
        root.addLayout(buttons)

    def _build_row(
        self, parent_layout, label_text, devices, current_name,
    ) -> QComboBox:
        row = QHBoxLayout()
        row.setSpacing(10)
        label = QLabel(label_text)
        label.setFixedWidth(140)
        row.addWidget(label)

        combo = QComboBox()
        combo.setCursor(Qt.CursorShape.PointingHandCursor)
        combo.addItem("(по умолчанию)", "")
        for dev in devices:
            combo.addItem(dev.name, dev.name)
        # Preselect current; if stored device is missing, append a ghost
        # entry so the user sees what was set without us silently wiping it.
        if current_name:
            if current_name not in [d.name for d in devices]:
                combo.addItem(f"{current_name}  (не найдено)", current_name)
            idx = combo.findData(current_name)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        row.addWidget(combo, 1)
        parent_layout.addLayout(row)
        return combo

    def _on_apply(self) -> None:
        mic = self._mic_combo.currentData() or ""
        lb = self._lb_combo.currentData() or ""
        self.sig_applied.emit(mic, lb)
        self.accept()
