"""STT provider using faster-whisper (local GPU inference)."""

from __future__ import annotations

import asyncio
import time

import numpy as np
from faster_whisper import WhisperModel

from cue.config import cfg
from cue.utils.logging import logger
from cue.stt.base import STTProvider, TranscriptResult


class WhisperSTT(STTProvider):
    def __init__(self):
        self._model: WhisperModel | None = None

    def _ensure_model(self) -> WhisperModel:
        if self._model is None:
            logger.info(
                "Loading faster-whisper model={} device={} compute={}",
                cfg.stt.model_size, cfg.stt.device, cfg.stt.compute_type,
            )
            t0 = time.perf_counter()
            self._model = WhisperModel(
                cfg.stt.model_size,
                device=cfg.stt.device,
                compute_type=cfg.stt.compute_type,
            )
            logger.info("Model loaded in {:.1f}s", time.perf_counter() - t0)
        return self._model

    async def transcribe(self, pcm_audio: bytes, sample_rate: int = 16000) -> TranscriptResult:
        """Transcribe PCM 16-bit mono audio."""
        audio = np.frombuffer(pcm_audio, dtype=np.int16).astype(np.float32) / 32768.0
        duration_s = len(audio) / sample_rate

        loop = asyncio.get_event_loop()
        t0 = time.perf_counter()
        segments, info = await loop.run_in_executor(
            None,
            lambda: self._ensure_model().transcribe(
                audio,
                language=cfg.stt.language,
                beam_size=5,
                vad_filter=False,  # we already did VAD
            ),
        )
        text = " ".join(seg.text.strip() for seg in segments)
        inference_s = time.perf_counter() - t0

        logger.debug(
            "STT: {:.1f}s audio -> {:.2f}s inference -> '{}'",
            duration_s, inference_s, text[:80],
        )
        return TranscriptResult(
            text=text,
            language=info.language,
            duration_s=duration_s,
            inference_s=inference_s,
        )


# ── Isolated entrypoint ─────────────────────────────────────────────

async def _demo():
    """Run capture -> VAD -> STT pipeline, print transcripts."""
    from cue.audio.capture import loopback_stream, mic_stream
    from cue.audio.utterance import utterance_stream

    stt = WhisperSTT()
    # warm up the model
    print("Loading STT model (first run downloads ~3 GB)...", flush=True)
    dummy = np.zeros(16000, dtype=np.int16).tobytes()  # 1 sec silence
    await stt.transcribe(dummy)
    print("Model ready.\n", flush=True)

    async def _run(source, speaker):
        async for utt in utterance_stream(source(), speaker):
            result = await stt.transcribe(utt.audio)
            if result.text.strip():
                print(
                    f"  [{speaker} {utt.duration_s:.1f}s] "
                    f"(stt {result.inference_s:.2f}s) {result.text}",
                    flush=True,
                )

    print("STT demo - speak or play audio. Ctrl+C to stop.\n", flush=True)
    await asyncio.gather(
        _run(loopback_stream, "them"),
        _run(mic_stream, "me"),
    )


if __name__ == "__main__":
    asyncio.run(_demo())
