"""Abstract STT provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class TranscriptResult:
    text: str
    language: str
    duration_s: float
    inference_s: float  # time spent in STT model


class STTProvider(ABC):
    @abstractmethod
    async def transcribe(self, pcm_audio: bytes, sample_rate: int = 16000) -> TranscriptResult:
        """Transcribe a complete utterance (PCM 16-bit mono)."""
        ...
