"""Rolling dialog buffer with message history."""

from __future__ import annotations

from cue.config import cfg
from cue.dialog.transcript import Message


class DialogBuffer:
    """Keeps a rolling window of dialog messages."""

    def __init__(self, max_messages: int = cfg.dialog.max_utterances):
        self._messages: list[Message] = []
        self._max = max_messages
        self._summary: str = ""

    def add(self, message: Message) -> None:
        self._messages.append(message)

    @property
    def messages(self) -> list[Message]:
        return list(self._messages)

    @property
    def summary(self) -> str:
        return self._summary

    @summary.setter
    def summary(self, value: str) -> None:
        self._summary = value

    def needs_summarization(self) -> bool:
        return len(self._messages) > self._max

    def trim(self, keep_last: int = 10) -> list[Message]:
        """Remove oldest messages, return them for summarization."""
        if len(self._messages) <= keep_last:
            return []
        to_summarize = self._messages[:-keep_last]
        self._messages = self._messages[-keep_last:]
        return to_summarize

    def format_for_llm(self) -> str:
        """Format dialog history as text for LLM prompt."""
        parts = []
        if self._summary:
            parts.append(f"[Краткое содержание предыдущего разговора]\n{self._summary}\n")
        for msg in self._messages:
            label = "них" if msg.speaker == "them" else "мои"
            parts.append(f"[{label}] {msg.text}")
        return "\n".join(parts)

    def clear(self) -> None:
        self._messages.clear()
        self._summary = ""

    def last_speaker(self) -> str | None:
        return self._messages[-1].speaker if self._messages else None
