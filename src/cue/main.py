"""Main entrypoint: capture -> VAD -> STT -> LLM pipeline in console."""

from __future__ import annotations

import asyncio
import time

from dotenv import load_dotenv

from cue.audio.capture import loopback_stream, mic_stream
from cue.audio.utterance import utterance_stream, Utterance
from cue.stt.whisper_stt import WhisperSTT
from cue.dialog.buffer import DialogBuffer
from cue.dialog.transcript import Message
from cue.llm.anthropic_llm import suggest
from cue.config import cfg
from cue.utils.logging import logger


async def run():
    load_dotenv()

    stt = WhisperSTT()
    buf = DialogBuffer()

    # Queue for utterances from both channels -> single consumer
    utt_queue: asyncio.Queue[Utterance] = asyncio.Queue()

    async def _capture_channel(source, speaker: str):
        """Capture -> VAD -> utterance -> enqueue."""
        async for utt in utterance_stream(source(), speaker):
            await utt_queue.put(utt)

    async def _process():
        """Dequeue utterances -> STT -> dialog buffer -> LLM trigger."""
        while True:
            utt = await utt_queue.get()
            t_stt_start = time.perf_counter()

            result = await stt.transcribe(utt.audio)
            t_stt_done = time.perf_counter()

            text = result.text.strip()
            if not text:
                continue

            # Print transcript
            print(
                f"\n[{utt.speaker}] {text}"
                f"  (audio {utt.duration_s:.1f}s, stt {result.inference_s:.2f}s)",
                flush=True,
            )

            buf.add(Message(speaker=utt.speaker, text=text, ts=utt.start_ts))

            # Trigger suggestion when "them" finishes speaking
            should_trigger = (
                utt.speaker == "them"
                and cfg.llm.auto_trigger
                and utt.duration_s >= cfg.llm.auto_trigger_min_duration_s
            )
            if should_trigger:
                dialog_text = buf.format_for_llm()
                t_llm_start = time.perf_counter()

                print("\n--- suggestion ---", flush=True)
                first_token = True
                async for token in suggest(dialog_text):
                    if first_token:
                        t_llm_first = time.perf_counter()
                        e2e = t_llm_first - utt.end_ts
                        logger.info(
                            "Timings: capture->stt_done={:.2f}s  stt_done->llm_first={:.2f}s  e2e={:.2f}s",
                            t_stt_done - utt.end_ts,
                            t_llm_first - t_stt_done,
                            e2e,
                        )
                        first_token = False
                    print(token, end="", flush=True)
                print("\n--- end ---\n", flush=True)

    # Warm up STT model
    import numpy as np
    print("Loading STT model...", flush=True)
    dummy = np.zeros(16000, dtype=np.int16).tobytes()
    await stt.transcribe(dummy)
    print("Ready. Listening...\n", flush=True)

    await asyncio.gather(
        _capture_channel(loopback_stream, "them"),
        _capture_channel(mic_stream, "me"),
        _process(),
    )


if __name__ == "__main__":
    asyncio.run(run())
