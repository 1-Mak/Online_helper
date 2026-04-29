"""Application entrypoint: UI + audio/STT/LLM pipeline via qasync."""

from __future__ import annotations

import asyncio
import re
import sys
import time
from pathlib import Path

import numpy as np
import qasync
from dotenv import load_dotenv
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from cue.audio.capture import loopback_stream, mic_stream
from cue.audio.utterance import utterance_stream, Utterance
from cue.stt.whisper_stt import WhisperSTT
from cue.dialog.buffer import DialogBuffer
from cue.dialog.transcript import Message
from cue.llm.deepseek_llm import prewarm, suggest
from cue.llm.prompts.system_main import SYSTEM_PROMPT
from cue.context.state import ContextState, LoadedFile, list_profiles
from cue.ui.context_window import ContextWindow
from cue.ui.devices_dialog import DevicesDialog
from cue.config import cfg
from cue.ui.main_window import MainWindow
from cue.ui.hotkeys import HotkeyManager
from cue.utils.logging import logger
from cue.utils.prefs import UserPrefs, load_prefs, save_prefs


_BACKCHANNEL = {
    "да", "нет", "угу", "ага", "ок", "окей", "хорошо", "понятно",
    "мм", "ммм", "хм", "хмм", "эм", "эээ", "ну", "так", "понял",
    "поняла", "ясно", "ладно", "спасибо", "yes", "no", "ok", "okay",
}

# Whisper hallucinates these on silence/noise (trained on YouTube subs).
_WHISPER_ARTIFACT_SUBSTRINGS = (
    "субтитр",
    "продолжение следует",
    "спасибо за просмотр",
    "dimatorzok",
    "редактор субтитров",
    "корректор субтитров",
    "подписывайтесь",
    "ставьте лайк",
    "музыка играет",
)


def _is_whisper_artifact(text: str) -> bool:
    t = text.lower()
    return any(s in t for s in _WHISPER_ARTIFACT_SUBSTRINGS)

_INTERROGATIVES = {
    "что", "как", "почему", "зачем", "какой", "какая", "какие", "какое",
    "кто", "где", "когда", "чем", "чему", "кого", "кому", "чего",
    "сколько", "откуда", "куда", "почем",
}

_IMPERATIVES = {
    "расскажи", "расскажите", "объясни", "объясните", "поясни", "поясните",
    "опиши", "опишите", "приведи", "приведите", "назови", "назовите",
    "дай", "дайте", "перечисли", "перечислите", "сравни", "сравните",
    "уточни", "уточните",
}

# Short clarification prompts that are real questions even as 1 word.
_CLARIFICATIONS = {
    "подробнее", "поподробнее", "подробней", "детальнее",
    "конкретнее", "поточнее", "точнее",
    "детали", "пример", "примеры", "например",
    "расшифруй", "расшифровка",
    "продолжи", "продолжай", "дальше",
    "еще", "ещё",
}


def _is_meaningful_trigger(text: str) -> bool:
    """True if text looks like a real question/statement worth answering.

    Filters grunts and short acknowledgements so a brief "ага" doesn't
    cancel the in-flight suggestion for the previous real question.
    Questions (by "?" or interrogative/imperative starter) always pass,
    even if short — follow-ups like "а подробнее?" matter.
    """
    t = text.strip().lower()
    if not t:
        return False
    stripped = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)
    words = [w for w in stripped.split() if w]
    if not words:
        return False
    if all(w in _BACKCHANNEL for w in words):
        return False
    if "?" in text:
        return True
    if words[0] in _INTERROGATIVES or words[0] in _IMPERATIVES:
        return True
    # Short clarification ("подробнее", "пример", "еще") → trigger.
    if any(w in _CLARIFICATIONS for w in words):
        return True
    if len(words) < 3 and len(t) < 15:
        return False
    return True


class CueApp:
    def __init__(self, window: MainWindow):
        self.window = window
        self.stt = WhisperSTT()
        self.buf = DialogBuffer()
        self.context = ContextState()
        self._context_root = Path(__file__).resolve().parents[3] / "context"
        self._profile = cfg.context.active_profile
        self._load_profile(self._profile)
        window.set_profiles(list_profiles(self._context_root), self._profile)
        self.utt_queue: asyncio.Queue[Utterance] = asyncio.Queue()
        self._boost_next = False
        self._session_active = True
        self._llm_task: asyncio.Task | None = None
        self._llm_utt_start_ts: float = 0.0  # start_ts of utterance driving current suggestion
        self._context_dialog: ContextWindow | None = None
        self._active_refs: list[LoadedFile] = []  # question files currently in full context
        self._prefs: UserPrefs = load_prefs()
        self._devices_dialog: DevicesDialog | None = None
        self._loopback_task: asyncio.Task | None = None
        self._mic_task: asyncio.Task | None = None

        # Hotkey-driven signals from window
        window.sig_force_suggest.connect(self._on_force_suggest)
        window.sig_toggle_boost.connect(self._on_toggle_boost)
        window.sig_clear_dialog.connect(self._on_clear)
        window.sig_toggle_session.connect(self._on_toggle_session)
        window.sig_open_context.connect(self._on_open_context)
        window.sig_panic.connect(self._on_panic)
        window.sig_switch_profile.connect(self._on_switch_profile)
        window.sig_open_devices.connect(self._on_open_devices)

    def _load_profile(self, name: str) -> None:
        folder = self._context_root / name
        self.context.load_folder(folder)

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

    def _on_panic(self):
        # Instant stealth: hide window, clear everything, pause session.
        if self._llm_task and not self._llm_task.done():
            self._llm_task.cancel()
        self.buf.clear()
        self.window.clear_all()
        self._session_active = False
        self.window.sig_status.emit("paused")
        self.window.hide()

    def _on_switch_profile(self, name: str) -> None:
        if name == self._profile or not name:
            return
        if self._llm_task and not self._llm_task.done():
            self._llm_task.cancel()
        self.buf.clear()
        self._active_refs = []
        self._llm_utt_start_ts = 0.0
        self.window.clear_all()
        # Close open context editor — it points at stale ContextState
        if self._context_dialog is not None:
            self._context_dialog.close()
            self._context_dialog = None
        self.context = ContextState()
        self._profile = name
        self._load_profile(name)
        self.window.sig_status.emit(f"profile: {name}")
        # New profile → different system prompt + context → re-prime cache
        asyncio.ensure_future(self._prewarm_current())

    async def _prewarm_current(self) -> None:
        context_block = self.context.build_context_block()
        system_prompt = self.context.effective_system_prompt(SYSTEM_PROMPT)
        await prewarm(context_block=context_block, system_prompt=system_prompt)

    def _on_open_devices(self) -> None:
        if self._devices_dialog is not None and self._devices_dialog.isVisible():
            self._devices_dialog.raise_()
            self._devices_dialog.activateWindow()
            return
        self._devices_dialog = DevicesDialog(
            mic_name=self._prefs.mic_device,
            loopback_name=self._prefs.loopback_device,
            parent=self.window,
        )
        self._devices_dialog.sig_applied.connect(self._on_devices_applied)
        self._devices_dialog.show()

    def _on_devices_applied(self, mic_name: str, loopback_name: str) -> None:
        changed = (
            mic_name != self._prefs.mic_device
            or loopback_name != self._prefs.loopback_device
        )
        self._prefs.mic_device = mic_name
        self._prefs.loopback_device = loopback_name
        save_prefs(self._prefs)
        if changed:
            self.window.sig_status.emit("restart required")
            logger.info(
                "Devices changed — mic={!r} loopback={!r} — restart to apply",
                mic_name or "(default)", loopback_name or "(default)",
            )

    def _on_open_context(self, tab: int = 0):
        if self._context_dialog is not None and self._context_dialog.isVisible():
            self._context_dialog.raise_()
            self._context_dialog.activateWindow()
            return
        self._context_dialog = ContextWindow(
            self.context, parent=self.window, initial_tab=tab
        )
        self._context_dialog.show()

    # ── pipeline tasks ─────────────────────────────────────────────
    async def _capture_channel(self, source, speaker: str):
        try:
            async for utt in utterance_stream(source(), speaker):
                # Skip partials from Ivan: each one runs STT, which under load
                # causes visible hitches in the LLM token stream on the UI.
                # His final utterances still reach the dialog buffer.
                if utt.partial and speaker == "me":
                    continue
                if self._session_active:
                    await self.utt_queue.put(utt)
        except Exception as e:
            # Don't let one broken capture (missing device, etc.) kill the
            # whole pipeline — the other channel should keep working.
            logger.exception("[{}] capture failed: {}", speaker, e)
            self.window.sig_status.emit(f"error: {speaker} capture")

    async def _process(self):
        while True:
            utt = await self.utt_queue.get()
            result = await self.stt.transcribe(utt.audio)
            text = result.text.strip()
            if not text:
                continue
            if _is_whisper_artifact(text):
                logger.info("Whisper artifact filtered: {!r}", text)
                continue

            if utt.partial:
                if (
                    utt.speaker == "them"
                    and cfg.llm.auto_trigger
                    and _is_meaningful_trigger(text)
                ):
                    self._maybe_trigger(utt, partial_text=text)
                continue

            self.window.sig_transcript.emit(utt.speaker, text)
            self.buf.add(Message(speaker=utt.speaker, text=text, ts=utt.start_ts))
            self.buf.maybe_trim()  # prevent unbounded growth over long sessions

            # Duration gate dropped: short clarifications ("подробнее?")
            # last <0.8s but must still trigger. Text filter now gates noise.
            should_trigger = (
                utt.speaker == "them"
                and cfg.llm.auto_trigger
                and _is_meaningful_trigger(text)
            )
            if should_trigger:
                self._maybe_trigger(utt, partial_text=None)

    def _maybe_trigger(self, utt: Utterance, partial_text: str | None) -> None:
        """Decide whether to (re)start the LLM suggestion for this utterance.

        - New utterance (different start_ts) → cancel in-flight, start fresh.
        - Same utterance, final → cancel in-flight, re-fire with full text.
        - Same utterance, partial while already streaming → skip.
        """
        running = self._llm_task is not None and not self._llm_task.done()
        same_utt = running and utt.start_ts == self._llm_utt_start_ts

        if running and same_utt and partial_text is not None:
            return  # already streaming for this utterance, don't flicker
        if running:
            self._llm_task.cancel()

        self._llm_utt_start_ts = utt.start_ts
        self._llm_task = asyncio.ensure_future(
            self._run_suggestion(partial_them_text=partial_text or "")
        )

    def _refresh_active_refs(self, partial_them_text: str) -> None:
        """Select knowledge-base files relevant to the latest 'them' query.

        If no file scores >0, we keep the previously-active refs so that
        follow-up questions about the same topic still see the full text.
        """
        query_parts: list[str] = []
        if partial_them_text:
            query_parts.append(partial_them_text)
        for msg in reversed(self.buf.messages):
            if msg.speaker == "them":
                query_parts.append(msg.text)
                break
        query = " ".join(query_parts)
        matches = self.context.match_files(query, top_k=2)
        if matches:
            self._active_refs = matches

    async def _run_suggestion(self, partial_them_text: str = ""):
        boost = self._boost_next
        self._boost_next = False
        self.window.sig_boost.emit(False)

        model = cfg.llm.boost_model if boost else cfg.llm.default_model
        self.window.sig_model.emit(model)
        self.window.sig_status.emit("thinking (early)" if partial_them_text else "thinking")
        self.window.sig_suggestion_start.emit()

        self._refresh_active_refs(partial_them_text)

        dialog_text = self.buf.format_for_llm()
        if partial_them_text:
            provisional = f"[них, говорит сейчас] {partial_them_text}"
            dialog_text = f"{dialog_text}\n{provisional}" if dialog_text else provisional
        context_block = self.context.build_context_block(active_refs=self._active_refs)
        system_prompt = self.context.effective_system_prompt(SYSTEM_PROMPT)
        t0 = time.perf_counter()
        first_token = True

        try:
            async for token in suggest(
                dialog_text,
                context_block=context_block,
                boost=boost,
                system_prompt=system_prompt,
            ):
                if first_token:
                    ttft = time.perf_counter() - t0
                    self.window.sig_suggestion_end.emit(ttft)
                    first_token = False
                self.window.sig_suggestion_token.emit(token)
            # Stream finished cleanly → mark everything that was answered so
            # the next [них] starts a fresh question instead of being lumped
            # with the prior burst.
            self.buf.mark_answered()
            self.window.sig_status.emit("ready")
        except asyncio.CancelledError:
            # A newer "them" utterance superseded this suggestion — don't
            # mark, since the answer was incomplete.
            self.window.sig_status.emit("superseded")
            raise
        except Exception as e:
            logger.exception("LLM error: {}", e)
            self.window.sig_suggestion_token.emit(f"\n\n[error: {e}]")
            self.window.sig_status.emit("error")

    async def warmup(self):
        self.window.sig_status.emit("loading stt")
        dummy = np.zeros(16000, dtype=np.int16).tobytes()
        await self.stt.transcribe(dummy)

        # Prime DeepSeek's prompt cache so the first real question doesn't
        # eat the full cache-miss TTFT.
        self.window.sig_status.emit("warming llm")
        context_block = self.context.build_context_block()
        system_prompt = self.context.effective_system_prompt(SYSTEM_PROMPT)
        await prewarm(context_block=context_block, system_prompt=system_prompt)

        self.window.sig_status.emit("listening")

    async def run(self):
        await self.warmup()
        # Pin captures to the user's chosen devices (empty string = use the
        # system default for that role).
        lb_name = self._prefs.loopback_device
        mic_name = self._prefs.mic_device
        logger.info(
            "Starting capture: mic={!r} loopback={!r}",
            mic_name or "(default)", lb_name or "(default)",
        )
        await asyncio.gather(
            self._capture_channel(lambda: loopback_stream(lb_name), "them"),
            self._capture_channel(lambda: mic_stream(mic_name), "me"),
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

    def _on_qt(fn):
        # pynput callbacks run in a background thread. Marshal to the Qt
        # main thread so slots that touch widgets don't crash or no-op.
        return lambda: QTimer.singleShot(0, fn)

    hotkeys = HotkeyManager()
    hotkeys.start({
        "<f6>": _on_qt(lambda: window.sig_force_suggest.emit()),
        "<f7>": _on_qt(lambda: window.toggle_visible()),
        "<f8>": _on_qt(lambda: window.sig_panic.emit()),
    })

    pipeline_task = asyncio.ensure_future(cue_app.run())

    with loop:
        loop.run_forever()

    hotkeys.stop()
    if not pipeline_task.done():
        pipeline_task.cancel()


if __name__ == "__main__":
    main()
