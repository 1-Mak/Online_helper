"""Voice Activity Detection via Silero-VAD."""

from __future__ import annotations

import torch
from silero_vad import load_silero_vad, VADIterator

from cue.config import cfg
from cue.utils.logging import logger

_SAMPLE_RATE = cfg.audio.sample_rate


class VadProcessor:
    """Wraps Silero-VAD, processes PCM chunks, emits speech start/end events."""

    def __init__(
        self,
        threshold: float = cfg.audio.vad_threshold,
        min_silence_ms: int = cfg.audio.min_silence_ms,
    ):
        self.model = load_silero_vad()
        self.iterator = VADIterator(
            self.model,
            threshold=threshold,
            sampling_rate=_SAMPLE_RATE,
            min_silence_duration_ms=min_silence_ms,
        )
        self._speaking = False

    def process(self, pcm_chunk: bytes) -> dict | None:
        """Feed a PCM 16-bit mono chunk. Return dict with 'start' or 'end' key, or None."""
        audio = torch.frombuffer(bytearray(pcm_chunk), dtype=torch.int16).float() / 32768.0
        result = self.iterator(audio, return_seconds=True)
        if result is None:
            return None
        if "start" in result:
            self._speaking = True
            return {"start": result["start"]}
        if "end" in result:
            self._speaking = False
            return {"end": result["end"]}
        return None

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def reset(self):
        self.iterator.reset_states()
        self._speaking = False
