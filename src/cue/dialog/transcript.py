"""Dialog message model."""

from __future__ import annotations

from dataclasses import dataclass, field
import time


@dataclass
class Message:
    speaker: str   # "them" or "me"
    text: str
    ts: float = field(default_factory=time.perf_counter)
