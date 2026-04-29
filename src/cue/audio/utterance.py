"""Utterance assembler — collects PCM chunks between VAD start/end into complete utterances."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from collections.abc import AsyncIterator

from cue.config import cfg
from cue.utils.logging import logger
from cue.audio.vad import VadProcessor


@dataclass
class Utterance:
    speaker: str                  # "them" or "me"
    audio: bytes                  # complete PCM 16-bit mono 16 kHz
    start_ts: float               # perf_counter at speech start
    end_ts: float                 # perf_counter at speech end
    duration_s: float = 0.0
    partial: bool = False         # True for mid-utterance snapshots

    def __post_init__(self):
        self.duration_s = self.end_ts - self.start_ts


async def utterance_stream(
    pcm_source: AsyncIterator[tuple[bytes, float]],
    speaker: str,
) -> AsyncIterator[Utterance]:
    """Consume PCM chunks from a capture source, yield complete Utterances.

    While a speaker keeps talking past ``early_first_s``, emit partial
    snapshots every ``early_interval_s`` so the pipeline can start an LLM
    suggestion before the utterance actually ends.
    """
    vad = VadProcessor()
    chunks: list[bytes] = []
    speech_start_ts: float = 0.0
    next_partial_at: float = 0.0
    early_first_s: float = cfg.llm.early_suggest_first_s
    early_interval_s: float = cfg.llm.early_suggest_interval_s
    # Emit partials for both speakers so "me" mid-utterance text is available
    # to the LLM whenever "them" interrupts.
    early_enabled: bool = early_first_s > 0

    async for pcm, capture_ts in pcm_source:
        event = vad.process(pcm)

        if event and "start" in event:
            chunks.clear()
            speech_start_ts = capture_ts
            next_partial_at = capture_ts + early_first_s
            chunks.append(pcm)
        elif vad.is_speaking:
            chunks.append(pcm)
            if early_enabled and capture_ts >= next_partial_at:
                audio = b"".join(chunks)
                utt = Utterance(
                    speaker=speaker,
                    audio=audio,
                    start_ts=speech_start_ts,
                    end_ts=capture_ts,
                    partial=True,
                )
                logger.info(
                    "[{}] partial {:.1f}s",
                    speaker, utt.duration_s,
                )
                next_partial_at = capture_ts + early_interval_s
                yield utt
        elif event and "end" in event:
            chunks.append(pcm)
            audio = b"".join(chunks)
            utt = Utterance(
                speaker=speaker,
                audio=audio,
                start_ts=speech_start_ts,
                end_ts=capture_ts,
            )
            logger.info(
                "[{}] utterance {:.1f}s  capture_ts={:.3f}  vad_end_ts={:.3f}",
                speaker, utt.duration_s, speech_start_ts, capture_ts,
            )
            chunks.clear()
            yield utt


# ── Isolated entrypoint ─────────────────────────────────────────────

async def _demo():
    """Run VAD on both loopback and mic, print detected utterances."""
    from cue.audio.capture import loopback_stream, mic_stream

    async def _run(source, speaker):
        async for utt in utterance_stream(source(), speaker):
            print(
                f"  [{utt.speaker}] utterance {utt.duration_s:.1f}s",
                flush=True,
            )

    print("Utterance demo - speak or play audio. Ctrl+C to stop.\n", flush=True)
    await asyncio.gather(
        _run(loopback_stream, "them"),
        _run(mic_stream, "me"),
    )


if __name__ == "__main__":
    asyncio.run(_demo())
