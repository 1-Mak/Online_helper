"""Application entrypoint: UI + audio/STT/LLM pipeline via qasync."""

from __future__ import annotations

import asyncio
import sys
import time

import numpy as np
import qasync
from dotenv import load_dotenv
from PySide6.QtWidgets import QApplication

from cue.audio.capture import loopback_stream, mic_stream
from cue.audio.utterance import utterance_stream, Utterance
from cue.stt.whisper_stt import WhisperSTT
from cue.dialog.buffer import DialogBuffer
from cue.dialog.transcript import Message
from cue.llm.anthropic_llm import suggest
from cue.config import cfg
from cue.ui.main_window import MainWindow
from cue.ui.hotkeys import HotkeyManager
from cue.utils.logging import logger


class CueApp:
    def __init__(self, window: MainWindow):
        self.window = window
        self.stt = WhisperSTT()
        self.buf = DialogBuffer()
        self.utt_queue: asyncio.Queue[Utterance] = asyncio.Queue()
        self._boost_next = False
        self._session_active = True
        self._llm_task: asyncio.Task | None = None

        # Hotkey-driven signals from window
        window.sig_force_suggest.connect(self._on_force_suggest)
        window.sig_toggle_boost.connect(self._on_toggle_boost)
        window.sig_clear_dialog.connect(self._on_clear)
        window.sig_toggle_session.connect(self._on_toggle_session)

    # ── hotkey handlers (run in Qt main thread) ────────────────────
    def _on_force_suggest(self):
        if self._llm_task is None or self._llm_task.done():
            self._llm_task = asyncio.ensure_future(self._run_suggestion())

    def _on_toggle_boost(self):
        self._boost_next = not self._boost_next
        self.window.sig_boost.emit(self._boost_next)

    def _on_clear(self):
        self.buf.clear()
        self.window.clear_all()
        self.window.sig_status.emit("idle")

    def _on_toggle_session(self):
        self._session_active = not self._session_active
        self.window.sig_status.emit("listening" if self._session_active else "paused")

    # ── pipeline tasks ─────────────────────────────────────────────
    async def _capture_channel(self, source, speaker: str):
        async for utt in utterance_stream(source(), speaker):
            if self._session_active:
                await self.utt_queue.put(utt)

    async def _process(self):
        while True:
            utt = await self.utt_queue.get()
            result = await self.stt.transcribe(utt.audio)
            text = result.text.strip()
            if not text:
                continue

            self.window.sig_transcript.emit(utt.speaker, text)
            self.buf.add(Message(speaker=utt.speaker, text=text, ts=utt.start_ts))

            should_trigger = (
                utt.speaker == "them"
                and cfg.llm.auto_trigger
                and utt.duration_s >= cfg.llm.auto_trigger_min_duration_s
            )
            if should_trigger and (self._llm_task is None or self._llm_task.done()):
                self._llm_task = asyncio.ensure_future(self._run_suggestion())

    async def _run_suggestion(self):
        boost = self._boost_next
        self._boost_next = False
        self.window.sig_boost.emit(False)

        model = cfg.llm.boost_model if boost else cfg.llm.default_model
        self.window.sig_model.emit(model)
        self.window.sig_status.emit("thinking")
        self.window.sig_suggestion_start.emit()

        dialog_text = self.buf.format_for_llm()
        t0 = time.perf_counter()
        first_token = True

        try:
            async for token in suggest(dialog_text, boost=boost):
                if first_token:
                    ttft = time.perf_counter() - t0
                    self.window.sig_suggestion_end.emit(ttft)
                    first_token = False
                self.window.sig_suggestion_token.emit(token)
            self.window.sig_status.emit("ready")
        except Exception as e:
            logger.exception("LLM error: {}", e)
            self.window.sig_suggestion_token.emit(f"\n\n[error: {e}]")
            self.window.sig_status.emit("error")

    async def warmup(self):
        self.window.sig_status.emit("loading stt")
        dummy = np.zeros(16000, dtype=np.int16).tobytes()
        await self.stt.transcribe(dummy)
        self.window.sig_status.emit("listening")

    async def run(self):
        await self.warmup()
        await asyncio.gather(
            self._capture_channel(loopback_stream, "them"),
            self._capture_channel(mic_stream, "me"),
            self._process(),
        )


def main():
    load_dotenv()

    app = QApplication(sys.argv)
    loop = qasync.QEventLoop(app)
    asyncio.set_event_loop(loop)

    window = MainWindow()
    window.show()

    cue_app = CueApp(window)

    hotkeys = HotkeyManager()
    hotkeys.start({
        "<ctrl>+<shift>+a": lambda: window.sig_toggle_session.emit(),
        "<ctrl>+<shift>+s": lambda: window.sig_force_suggest.emit(),
        "<ctrl>+<shift>+b": lambda: window.sig_toggle_boost.emit(),
        "<ctrl>+<shift>+c": lambda: window.sig_clear_dialog.emit(),
        "<ctrl>+<shift>+h": lambda: window.toggle_visible(),
    })

    pipeline_task = asyncio.ensure_future(cue_app.run())

    with loop:
        loop.run_forever()

    hotkeys.stop()
    if not pipeline_task.done():
        pipeline_task.cancel()


if __name__ == "__main__":
    main()
