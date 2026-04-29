"""Enumerate available mic and WASAPI-loopback devices.

Used by the device-picker dialog and the capture streams. Kept decoupled
from capture.py so the UI can enumerate without importing the streaming
machinery.
"""

from __future__ import annotations

from dataclasses import dataclass

import pyaudiowpatch as pyaudio
import sounddevice as sd


@dataclass(frozen=True)
class AudioDevice:
    name: str    # stripped, user-facing label
    index: int   # backend-specific device index


def list_mic_devices() -> list[AudioDevice]:
    """All WASAPI input devices (physical mics, virtual cables, etc.)."""
    hostapis = sd.query_hostapis()
    wasapi_idx = next(
        (i for i, h in enumerate(hostapis) if "WASAPI" in h["name"]), None
    )
    if wasapi_idx is None:
        return []
    result: list[AudioDevice] = []
    for i, dev in enumerate(sd.query_devices()):
        if dev["hostapi"] == wasapi_idx and dev["max_input_channels"] > 0:
            result.append(AudioDevice(name=dev["name"].strip(), index=i))
    # De-dup by name, keep first occurrence
    seen: set[str] = set()
    unique: list[AudioDevice] = []
    for d in result:
        if d.name not in seen:
            seen.add(d.name)
            unique.append(d)
    return unique


def list_loopback_devices() -> list[AudioDevice]:
    """All WASAPI loopback endpoints — one per output device (speaker/
    headphones). Capturing loopback is how we hear what the examiner says
    through the user's headphones."""
    p = pyaudio.PyAudio()
    result: list[AudioDevice] = []
    try:
        for i in range(p.get_device_count()):
            dev = p.get_device_info_by_index(i)
            if dev.get("isLoopbackDevice"):
                # PyAudioWPatch names end with " [Loopback]" — trim for display
                name = dev["name"].strip()
                if name.endswith("[Loopback]"):
                    name = name[:-len("[Loopback]")].strip()
                result.append(AudioDevice(name=name, index=i))
    finally:
        p.terminate()
    seen: set[str] = set()
    unique: list[AudioDevice] = []
    for d in result:
        if d.name not in seen:
            seen.add(d.name)
            unique.append(d)
    return unique


def find_mic_index_by_name(name: str) -> int | None:
    """Exact (case-insensitive) match of stored name to current index.

    Intentionally strict: no prefix / fuzzy fallback. If the chosen device
    is temporarily missing (camera-with-mic unplugged, headphones not
    paired yet), we'd rather fail the stream with a clear log than
    silently hijack the exam through a default device.
    """
    if not name:
        return None
    target = name.strip().lower()
    for d in list_mic_devices():
        if d.name.lower() == target:
            return d.index
    return None


def find_loopback_index_by_name(name: str) -> int | None:
    if not name:
        return None
    target = name.strip().lower()
    for d in list_loopback_devices():
        if d.name.lower() == target:
            return d.index
    return None
