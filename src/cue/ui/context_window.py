"""Context window: load files, edit user notes, override system prompt."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from cue.context.state import ContextState, LoadedFile
from cue.context.loader import SUPPORTED_EXT
from cue.llm.prompts.system_main import SYSTEM_PROMPT


class ContextWindow(QDialog):
    sig_applied = Signal()  # emitted after user clicks Apply

    def __init__(self, state: ContextState, parent=None, initial_tab: int = 0):
        super().__init__(parent)
        self.state = state
        self.setWindowTitle("Cue — контекст")
        self.resize(600, 700)

        tabs = QTabWidget()
        tabs.addTab(self._build_notes_tab(), "Заметки")
        tabs.addTab(self._build_files_tab(), "Файлы")
        tabs.addTab(self._build_prompt_tab(), "Системный промпт")
        tabs.setCurrentIndex(max(0, min(initial_tab, 2)))

        apply_btn = QPushButton("Применить")
        apply_btn.clicked.connect(self._on_apply)

        cancel_btn = QPushButton("Отмена")
        cancel_btn.clicked.connect(self.reject)

        self.token_label = QLabel("")
        self._refresh_token_label()

        btn_row = QHBoxLayout()
        btn_row.addWidget(self.token_label)
        btn_row.addStretch(1)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(apply_btn)

        layout = QVBoxLayout(self)
        layout.addWidget(tabs, 1)
        layout.addLayout(btn_row)

    # ── notes tab ──────────────────────────────────────────────────
    def _build_notes_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        hint = QLabel(
            "Напиши ситуацию: роль, интервьюер, уровень, фокус. "
            "Этот текст всегда подставляется в промпт."
        )
        hint.setWordWrap(True)
        self.notes_edit = QTextEdit()
        self.notes_edit.setPlainText(self.state.user_notes)
        self.notes_edit.setFont(QFont("Segoe UI", 10))
        self.notes_edit.textChanged.connect(self._refresh_token_label)
        layout.addWidget(hint)
        layout.addWidget(self.notes_edit, 1)
        return w

    # ── files tab ──────────────────────────────────────────────────
    def _build_files_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        hint = QLabel(
            f"Поддерживаются: {', '.join(sorted(SUPPORTED_EXT))}. "
            "Чекбокс включает/выключает файл."
        )
        hint.setWordWrap(True)

        self.file_list = QListWidget()
        self._refresh_file_list()

        btn_row = QHBoxLayout()
        add_btn = QPushButton("Добавить файлы...")
        add_btn.clicked.connect(self._on_add_files)
        remove_btn = QPushButton("Удалить выбранный")
        remove_btn.clicked.connect(self._on_remove_selected)
        clear_btn = QPushButton("Очистить все")
        clear_btn.clicked.connect(self._on_clear_files)
        btn_row.addWidget(add_btn)
        btn_row.addWidget(remove_btn)
        btn_row.addWidget(clear_btn)
        btn_row.addStretch(1)

        layout.addWidget(hint)
        layout.addWidget(self.file_list, 1)
        layout.addLayout(btn_row)
        return w

    def _refresh_file_list(self) -> None:
        self.file_list.clear()
        for lf in self.state.files:
            item = QListWidgetItem()
            widget = _FileRow(lf, on_toggle=self._refresh_token_label)
            item.setSizeHint(widget.sizeHint())
            item.setData(Qt.ItemDataRole.UserRole, str(lf.path))
            self.file_list.addItem(item)
            self.file_list.setItemWidget(item, widget)

    def _on_add_files(self) -> None:
        filter_str = "Документы (" + " ".join(f"*{e}" for e in SUPPORTED_EXT) + ")"
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Выбрать файлы", "", filter_str
        )
        for p in paths:
            try:
                self.state.add_file(Path(p))
            except Exception as e:
                print(f"Failed to load {p}: {e}")
        self._refresh_file_list()
        self._refresh_token_label()

    def _on_remove_selected(self) -> None:
        item = self.file_list.currentItem()
        if item is None:
            return
        path = Path(item.data(Qt.ItemDataRole.UserRole))
        self.state.remove_file(path)
        self._refresh_file_list()
        self._refresh_token_label()

    def _on_clear_files(self) -> None:
        self.state.clear_files()
        self._refresh_file_list()
        self._refresh_token_label()

    # ── prompt tab ─────────────────────────────────────────────────
    def _build_prompt_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        hint = QLabel(
            "Здесь можно полностью заменить системный промпт суфлёра. "
            "Оставь пусто — будет использоваться дефолтный. "
            "Кнопка ниже вставляет дефолтный в редактор для правки."
        )
        hint.setWordWrap(True)

        self.prompt_edit = QTextEdit()
        self.prompt_edit.setPlainText(self.state.custom_system_prompt)
        self.prompt_edit.setFont(QFont("Consolas", 9))

        load_default_btn = QPushButton("Вставить дефолтный промпт")
        load_default_btn.clicked.connect(
            lambda: self.prompt_edit.setPlainText(SYSTEM_PROMPT)
        )

        clear_btn = QPushButton("Очистить (использовать дефолтный)")
        clear_btn.clicked.connect(lambda: self.prompt_edit.clear())

        btn_row = QHBoxLayout()
        btn_row.addWidget(load_default_btn)
        btn_row.addWidget(clear_btn)
        btn_row.addStretch(1)

        layout.addWidget(hint)
        layout.addWidget(self.prompt_edit, 1)
        layout.addLayout(btn_row)
        return w

    # ── apply ──────────────────────────────────────────────────────
    def _refresh_token_label(self) -> None:
        # Update from current notes_edit (not yet committed to state)
        notes = self.notes_edit.toPlainText() if hasattr(self, "notes_edit") else self.state.user_notes
        approx = len(notes) // 3
        for f in self.state.files:
            approx += f.tokens
        self.token_label.setText(f"~{approx} токенов")

    def _on_apply(self) -> None:
        self.state.user_notes = self.notes_edit.toPlainText()
        self.state.custom_system_prompt = self.prompt_edit.toPlainText()
        self.sig_applied.emit()
        self.accept()


class _FileRow(QWidget):
    def __init__(self, loaded_file: LoadedFile, on_toggle):
        super().__init__()
        self.lf = loaded_file
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        self.check = QCheckBox()
        self.check.setChecked(loaded_file.enabled)
        self.check.toggled.connect(self._on_toggle)
        self._on_toggle_callback = on_toggle
        self.name_label = QLabel(loaded_file.name)
        self.size_label = QLabel(f"~{loaded_file.tokens} tok")
        self.size_label.setStyleSheet("color: #888;")
        layout.addWidget(self.check)
        layout.addWidget(self.name_label, 1)
        layout.addWidget(self.size_label)

    def _on_toggle(self, checked: bool) -> None:
        self.lf.enabled = checked
        self.size_label.setText(f"~{self.lf.tokens} tok")
        self._on_toggle_callback()
