"""Anthropic LLM client with prompt caching for the prompter."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator

from anthropic import AsyncAnthropic

from cue.config import cfg
from cue.llm.prompts.system_main import SYSTEM_PROMPT
from cue.utils.logging import logger


_client: AsyncAnthropic | None = None


def _get_client() -> AsyncAnthropic:
    global _client
    if _client is None:
        _client = AsyncAnthropic(api_key=cfg.llm.anthropic_api_key or None)
    return _client


async def suggest(
    dialog_text: str,
    context_block: str = "",
    boost: bool = False,
) -> AsyncIterator[str]:
    """Stream suggestion tokens for the current dialog state.

    Yields text chunks as they arrive from the API.
    """
    client = _get_client()
    model = cfg.llm.boost_model if boost else cfg.llm.default_model

    system = [
        {
            "type": "text",
            "text": SYSTEM_PROMPT,
            "cache_control": {"type": "ephemeral"},
        },
    ]
    if context_block:
        system.append({
            "type": "text",
            "text": f"<user_context_and_docs>\n{context_block}\n</user_context_and_docs>",
            "cache_control": {"type": "ephemeral"},
        })

    user_content = f"<dialog>\n{dialog_text}\n</dialog>"
    if boost:
        user_content = "[BOOST]\n" + user_content
    user_content += "\n\nПодскажи Ивану что ответить на последнюю реплику них."

    messages = [{"role": "user", "content": user_content}]

    t0 = time.perf_counter()
    first_token = True

    async with client.messages.stream(
        model=model,
        system=system,
        messages=messages,
        max_tokens=cfg.llm.max_tokens,
    ) as stream:
        async for text in stream.text_stream:
            if first_token:
                ttft = time.perf_counter() - t0
                logger.info("LLM TTFT: {:.2f}s  model={}", ttft, model)
                first_token = False
            yield text


# ── Isolated entrypoint ─────────────────────────────────────────────

async def _demo():
    """Interactive console: type interviewer lines, get suggestions."""
    from cue.dialog.buffer import DialogBuffer
    from cue.dialog.transcript import Message

    buf = DialogBuffer()

    print("LLM demo - type interviewer questions, get suggestions.", flush=True)
    print("Type 'q' to quit, 'me:text' for your own lines.\n", flush=True)

    import sys

    while True:
        try:
            line = await asyncio.get_event_loop().run_in_executor(
                None, lambda: input("them> ")
            )
        except (EOFError, KeyboardInterrupt):
            break

        if line.strip().lower() == "q":
            break

        if line.startswith("me:"):
            buf.add(Message(speaker="me", text=line[3:].strip()))
            continue

        buf.add(Message(speaker="them", text=line.strip()))
        dialog_text = buf.format_for_llm()

        print("\n--- suggestion ---", flush=True)
        async for token in suggest(dialog_text):
            print(token, end="", flush=True)
        print("\n--- end ---\n", flush=True)


if __name__ == "__main__":
    import asyncio
    from dotenv import load_dotenv
    load_dotenv()
    asyncio.run(_demo())
