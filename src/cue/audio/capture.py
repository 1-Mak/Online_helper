"""Audio capture: WASAPI loopback (system sound) and microphone."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

import numpy as np
import pyaudiowpatch as pyaudio
import sounddevice as sd

from cue.audio.devices import (
    find_loopback_index_by_name, find_mic_index_by_name,
)
from cue.config import cfg
from cue.utils.logging import logger

SAMPLE_RATE = cfg.audio.sample_rate
BLOCK_SIZE = cfg.audio.block_size


def _resample(data: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Naive linear resample — good enough for speech at these rates."""
    if orig_sr == target_sr:
        return data
    n_out = int(len(data) * target_sr / orig_sr)
    indices = np.linspace(0, len(data) - 1, n_out)
    return np.interp(indices, np.arange(len(data)), data).astype(data.dtype)


# ── Loopback via PyAudioWPatch ──────────────────────────────────────

def _find_loopback_device(p: pyaudio.PyAudio) -> dict:
    """Find the WASAPI loopback device matching the default output."""
    wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    default_out = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
    target_name = default_out["name"]
    for i in range(p.get_device_count()):
        dev = p.get_device_info_by_index(i)
        if dev.get("isLoopbackDevice") and target_name in dev["name"]:
            return dev
    raise RuntimeError(f"Loopback device not found for '{target_name}'")


async def loopback_stream(
    device_name: str = "",
) -> AsyncIterator[tuple[bytes, float]]:
    """Yield (pcm_16bit_mono_bytes, capture_timestamp) from system audio.

    If ``device_name`` is non-empty, the named WASAPI loopback device is
    used — no fallback. This is deliberate: once the user picks 'Sony
    headphones', a disappearing Sony must NOT silently reroute through the
    built-in speaker's loopback. Callers that want default behaviour pass
    an empty string.
    """
    p = pyaudio.PyAudio()
    if device_name:
        idx = find_loopback_index_by_name(device_name)
        if idx is None:
            p.terminate()
            raise RuntimeError(
                f"Loopback device {device_name!r} not found — pick another "
                "in ⚙ Устройства or plug the chosen one back in."
            )
        dev = p.get_device_info_by_index(idx)
    else:
        dev = _find_loopback_device(p)
    native_sr = int(dev["defaultSampleRate"])
    channels = dev["maxInputChannels"]
    block = int(BLOCK_SIZE * native_sr / SAMPLE_RATE)

    logger.info(
        "Loopback: device={} sr={} ch={} block={}",
        dev["name"].strip(), native_sr, channels, block,
    )

    queue: asyncio.Queue[tuple[bytes, float]] = asyncio.Queue(maxsize=200)
    loop = asyncio.get_event_loop()

    def callback(in_data, frame_count, time_info, status):
        ts = time.perf_counter()
        arr = np.frombuffer(in_data, dtype=np.float32).reshape(-1, channels)
        mono = arr.mean(axis=1) if channels > 1 else arr[:, 0]
        mono = _resample(mono, native_sr, SAMPLE_RATE)
        pcm = (mono * 32767).astype(np.int16).tobytes()
        try:
            loop.call_soon_threadsafe(queue.put_nowait, (pcm, ts))
        except asyncio.QueueFull:
            pass
        return (None, pyaudio.paContinue)

    stream = p.open(
        format=pyaudio.paFloat32,
        channels=channels,
        rate=native_sr,
        input=True,
        input_device_index=dev["index"],
        frames_per_buffer=block,
        stream_callback=callback,
    )

    try:
        stream.start_stream()
        logger.info("Loopback stream started")
        while stream.is_active():
            yield await queue.get()
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()


# ── Microphone via sounddevice ──────────────────────────────────────

def _find_wasapi_input() -> int:
    """Return default WASAPI input device index."""
    for i, h in enumerate(sd.query_hostapis()):
        if "WASAPI" in h["name"]:
            return h["default_input_device"]
    raise RuntimeError("WASAPI host API not found")


async def mic_stream(
    device_name: str = "",
) -> AsyncIterator[tuple[bytes, float]]:
    """Yield (pcm_16bit_mono_bytes, capture_timestamp) from microphone.

    Strict when ``device_name`` is set — missing device raises instead of
    falling back to default (so a webcam-mic that auto-connects mid-exam
    can't hijack the stream).
    """
    if device_name:
        idx = find_mic_index_by_name(device_name)
        if idx is None:
            raise RuntimeError(
                f"Mic device {device_name!r} not found — pick another in "
                "⚙ Устройства or plug the chosen one back in."
            )
        dev_idx = idx
    else:
        dev_idx = _find_wasapi_input()
    dev_info = sd.query_devices(dev_idx)
    native_sr = int(dev_info["default_samplerate"])
    channels = min(dev_info["max_input_channels"], 1)
    block = int(BLOCK_SIZE * native_sr / SAMPLE_RATE)

    logger.info(
        "Mic: device={} ({}) sr={} ch={} block={}",
        dev_idx, dev_info["name"].strip(), native_sr, channels, block,
    )

    queue: asyncio.Queue[tuple[bytes, float]] = asyncio.Queue(maxsize=200)
    loop = asyncio.get_event_loop()

    def callback(indata: np.ndarray, frames: int, time_info, status):
        if status:
            logger.warning("Mic status: {}", status)
        ts = time.perf_counter()
        mono = indata[:, 0]
        mono = _resample(mono, native_sr, SAMPLE_RATE)
        pcm = (mono * 32767).astype(np.int16).tobytes()
        try:
            loop.call_soon_threadsafe(queue.put_nowait, (pcm, ts))
        except asyncio.QueueFull:
            pass

    stream = sd.InputStream(
        device=dev_idx,
        channels=channels,
        samplerate=native_sr,
        blocksize=block,
        dtype="float32",
        callback=callback,
    )

    with stream:
        logger.info("Mic stream started")
        while True:
            yield await queue.get()


# ── Isolated entrypoint ─────────────────────────────────────────────

async def _demo():
    """Print RMS levels from both sources every 500 ms."""
    import math

    lb_rms_acc: list[float] = []
    mic_rms_acc: list[float] = []

    async def _read_loopback():
        async for pcm, _ts in loopback_stream():
            arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
            lb_rms_acc.append(float(np.sqrt(np.mean(arr ** 2))))

    async def _read_mic():
        async for pcm, _ts in mic_stream():
            arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
            mic_rms_acc.append(float(np.sqrt(np.mean(arr ** 2))))

    async def _printer():
        while True:
            await asyncio.sleep(0.5)
            lb_val = sum(lb_rms_acc) / len(lb_rms_acc) if lb_rms_acc else 0
            mic_val = sum(mic_rms_acc) / len(mic_rms_acc) if mic_rms_acc else 0
            lb_db = 20 * math.log10(lb_val + 1e-10) - 20 * math.log10(32767)
            mic_db = 20 * math.log10(mic_val + 1e-10) - 20 * math.log10(32767)
            bar_lb = "#" * max(0, int((lb_db + 60) / 2))
            bar_mic = "#" * max(0, int((mic_db + 60) / 2))
            print(
                f"  loopback {lb_db:+6.1f} dB |{bar_lb:<30}|"
                f"  mic {mic_db:+6.1f} dB |{bar_mic:<30}|",
                flush=True,
            )
            lb_rms_acc.clear()
            mic_rms_acc.clear()

    print("Capture demo - play audio and speak into mic. Ctrl+C to stop.\n", flush=True)
    await asyncio.gather(_read_loopback(), _read_mic(), _printer())


if __name__ == "__main__":
    asyncio.run(_demo())
