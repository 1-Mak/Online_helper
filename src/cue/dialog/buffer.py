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
        # Flat list of archived them-texts (filled by maybe_trim over time);
        # rendered into _summary as ONE line, not one line per trim call.
        self._archived_them: list[str] = []

    def add(self, message: Message) -> None:
        self._messages.append(message)

    def mark_answered(self) -> None:
        """Drop a boundary after a completed suggestion stream.

        Without this, a series of [них] utterances that Ivan never replied
        to out loud (he just read the previous answer off the screen) all
        get collapsed into one compound question on the next turn. The
        boundary signals: "everything above was already answered, the next
        [них] starts a fresh question".
        """
        if not self._messages:
            return
        if self._messages[-1].speaker == "sys":
            return  # don't stack consecutive markers
        self._messages.append(Message(speaker="sys", text=""))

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

    def maybe_trim(self, keep_last: int = 10) -> None:
        """Trim old messages and fold them into the running summary.

        Runs a cheap text-only summary (no LLM) — lists the them-questions
        that were dropped so the model still knows what topics were covered.
        Accumulates archived them-texts into a single flat summary line so
        repeated trims don't produce duplicate "Ранее..." prefixes.
        """
        if not self.needs_summarization():
            return
        trimmed = self.trim(keep_last=keep_last)
        them_texts = [
            m.text.strip() for m in trimmed
            if m.speaker == "them" and m.text.strip()
        ]
        if not them_texts:
            return
        self._archived_them.extend(t[:120] for t in them_texts)
        # Cap archive so it doesn't unbounded-grow either.
        if len(self._archived_them) > 40:
            self._archived_them = self._archived_them[-40:]
        self._summary = (
            "Ранее в разговоре экзаменатор задавал: "
            + " | ".join(self._archived_them)
        )

    def clear(self) -> None:
        self._messages.clear()
        self._summary = ""
        self._archived_them.clear()

    def format_for_llm(self) -> str:
        """Format dialog history as text for LLM prompt."""
        parts = []
        if self._summary:
            parts.append(f"[Краткое содержание предыдущего разговора]\n{self._summary}\n")
        for msg in self._messages:
            if msg.speaker == "sys":
                parts.append("[---]")  # boundary: earlier [них] already answered
                continue
            label = "них" if msg.speaker == "them" else "мои"
            parts.append(f"[{label}] {msg.text}")
        return "\n".join(parts)

    def last_speaker(self) -> str | None:
        return self._messages[-1].speaker if self._messages else None
