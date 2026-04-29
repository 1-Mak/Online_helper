"""User preferences persisted across sessions (device choice, etc.).

Kept separate from config.toml so we don't have to round-trip through a
TOML writer — this is user state, not project config. Stored as JSON in
``~/.cue/prefs.json``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from cue.utils.logging import logger


PREFS_PATH = Path.home() / ".cue" / "prefs.json"


@dataclass
class UserPrefs:
    mic_device: str = ""
    loopback_device: str = ""


def load_prefs() -> UserPrefs:
    try:
        data = json.loads(PREFS_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return UserPrefs()
    except Exception as e:
        logger.warning("Failed to read prefs {}: {}", PREFS_PATH, e)
        return UserPrefs()
    fields = set(UserPrefs.__dataclass_fields__)
    return UserPrefs(**{k: v for k, v in data.items() if k in fields})


def save_prefs(prefs: UserPrefs) -> None:
    PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREFS_PATH.write_text(
        json.dumps(asdict(prefs), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Saved prefs to {}", PREFS_PATH)
