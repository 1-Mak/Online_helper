"""Global hotkeys via pynput. Runs in background thread, emits Qt signals."""

from __future__ import annotations

from collections.abc import Callable

from pynput import keyboard

from cue.utils.logging import logger


class HotkeyManager:
    """Registers global hotkeys and maps them to callbacks.

    Callbacks run in pynput's listener thread. Dispatch to Qt main thread
    via Signal.emit() (Qt handles the cross-thread marshalling).
    """

    def __init__(self):
        self._listener: keyboard.GlobalHotKeys | None = None

    def start(self, bindings: dict[str, Callable[[], None]]) -> None:
        """bindings: {'<ctrl>+<shift>+a': callback, ...}"""
        def _wrap(cb):
            def _inner():
                try:
                    cb()
                except Exception as e:
                    logger.exception("Hotkey handler failed: {}", e)
            return _inner

        wrapped = {k: _wrap(v) for k, v in bindings.items()}
        self._listener = keyboard.GlobalHotKeys(wrapped)
        self._listener.start()
        logger.info("Global hotkeys registered: {}", list(bindings.keys()))

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
