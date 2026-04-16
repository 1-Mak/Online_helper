"""DeepSeek LLM client — uses OpenAI SDK with DeepSeek base_url.

DeepSeek API is OpenAI-compatible. Prompt caching is automatic.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from cue.config import cfg
from cue.llm.prompts.system_main import SYSTEM_PROMPT
from cue.utils.logging import logger


DEEPSEEK_BASE_URL = "https://api.deepseek.com"

_client: AsyncOpenAI | None = None


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            api_key=cfg.llm.deepseek_api_key or None,
            base_url=DEEPSEEK_BASE_URL,
        )
    return _client


async def suggest(
    dialog_text: str,
    context_block: str = "",
    boost: bool = False,
) -> AsyncIterator[str]:
    """Stream suggestion tokens for the current dialog state."""
    client = _get_client()
    model = cfg.llm.boost_model if boost else cfg.llm.default_model

    system_content = SYSTEM_PROMPT
    if context_block:
        system_content += (
            f"\n\n<user_context_and_docs>\n{context_block}\n</user_context_and_docs>"
        )

    user_content = f"<dialog>\n{dialog_text}\n</dialog>"
    if boost:
        user_content = "[BOOST]\n" + user_content
    user_content += "\n\nПодскажи Ивану что ответить на последнюю реплику них."

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]

    t0 = time.perf_counter()
    first_token = True

    stream = await client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=cfg.llm.max_tokens,
        stream=True,
    )

    async for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta is None or delta.content is None:
            continue
        if first_token:
            ttft = time.perf_counter() - t0
            logger.info("LLM TTFT: {:.2f}s  model={}", ttft, model)
            first_token = False
        yield delta.content


# ── Isolated entrypoint ─────────────────────────────────────────────

async def _demo():
    from cue.dialog.buffer import DialogBuffer
    from cue.dialog.transcript import Message

    buf = DialogBuffer()

    print("DeepSeek demo - type interviewer questions, get suggestions.", flush=True)
    print("Type 'q' to quit, 'me:text' for your own lines.\n", flush=True)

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
