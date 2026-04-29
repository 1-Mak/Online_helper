"""DeepSeek LLM client — uses OpenAI SDK with DeepSeek base_url.

DeepSeek API is OpenAI-compatible. Prompt caching is automatic.
"""

from __future__ import annotations

import re
import time
from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from cue.config import cfg
from cue.llm.prompts.system_main import SYSTEM_PROMPT
from cue.utils.logging import logger


DEEPSEEK_BASE_URL = "https://api.deepseek.com"

_MULTIPART_TOKEN_CAP = 6500  # absolute ceiling for multi-part answers

_client: AsyncOpenAI | None = None


def _extract_current_question(dialog_text: str) -> tuple[str, int]:
    """Collect all consecutive trailing '[них]' lines into one block.

    Walks bottom-up and stops at ANY non-empty line that isn't '[них]':
    - '[мои]' — Ivan replied, prior them-burst is answered
    - '[---]' — synthetic boundary dropped after a completed suggestion
      stream, marks earlier them-utterances as already answered even when
      Ivan never spoke out loud
    - anything else (summary header, etc.) — treat as a hard stop

    Returns (joined text, number of [них] lines collected).
    """
    if not dialog_text:
        return "", 0
    parts: list[str] = []
    for line in reversed(dialog_text.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("[них"):
            closing = stripped.find("]")
            if closing != -1:
                body = stripped[closing + 1:].strip()
                if body:
                    parts.append(body)
            continue
        break
    parts.reverse()
    return "\n".join(parts), len(parts)


def _extract_prior_context(dialog_text: str, max_lines: int = 4) -> str:
    """Grab the last answered them-burst (across a boundary) as background.

    Used when the current question is a follow-up / clarification / correction
    that loses meaning without the previous topic. Walks back past the first
    [---] or [мои] separator and collects the PRIOR them-block — up to
    ``max_lines`` lines — then stops.
    """
    if not dialog_text:
        return ""
    lines = dialog_text.splitlines()
    # Find where the current burst starts (walk back until boundary)
    cursor = len(lines) - 1
    while cursor >= 0:
        s = lines[cursor].strip()
        if s and not s.startswith("[них"):
            break
        cursor -= 1
    # Now `cursor` points at the boundary line (or before beginning).
    # Walk back over the boundary itself.
    if cursor >= 0 and lines[cursor].strip().startswith(("[---]", "[мои")):
        cursor -= 1
    # Collect up to max_lines of trailing [них] from this prior region.
    collected: list[str] = []
    while cursor >= 0 and len(collected) < max_lines:
        s = lines[cursor].strip()
        if not s:
            cursor -= 1
            continue
        if s.startswith("[них"):
            closing = s.find("]")
            if closing != -1:
                body = s[closing + 1:].strip()
                if body:
                    collected.append(body)
            cursor -= 1
            continue
        break
    collected.reverse()
    return "\n".join(collected)


_CLARIFICATION_STARTERS = (
    # bare continuation words (short follow-ups without naming a new subject)
    "подробнее", "поподробнее", "подробней", "детальнее", "поточнее",
    "точнее", "конкретнее",
    "уточни", "уточните",
    "пример", "примеры", "например",
    "продолжи", "продолжай", "дальше",
    "повтори", "повторите",
    "еще", "ещё",
    # two-word "а X" combos — "а что", "а как" are follow-ups, while
    # "а теперь про X" / "а расскажи про Y" are topic-switches and must
    # NOT match. Only include combos that don't carry a new noun.
    "а подробнее", "а поподробнее", "а еще", "а ещё",
    "а почему", "а зачем", "а как именно",
)

_CORRECTION_STARTERS = (
    "нет", "не так", "неверно", "неправильно", "не правильно",
    "вы путаете", "ты путаешь", "это не", "это неверно",
    "ошибка", "вы ошиблись", "перепутал",
)


def _classify_question(text: str) -> str:
    """Return 'clarification', 'correction' or 'normal'.

    Short queries that start with a continuation word ("а", "подробнее",
    "еще") lose their topic when the prior turn is cut by a boundary — we
    need to pull that prior turn back in as background.
    """
    t = text.strip().lower()
    if not t:
        return "normal"
    for starter in _CORRECTION_STARTERS:
        if t.startswith(starter):
            return "correction"
    # Clarification: short AND starts with continuation word
    if len(t) < 60:
        for starter in _CLARIFICATION_STARTERS:
            if t.startswith(starter):
                return "clarification"
    return "normal"


def _is_multipart(question_text: str, n_parts: int) -> bool:
    """Heuristic: is this a compound question with ≥2 sub-questions?

    Triggers if any hold:
    - examiner fired ≥2 separate '[них]' utterances since the last '[мои]'
    - current block contains ≥2 '?' marks
    - current block splits into ≥2 sentences by '.?!'
    """
    if n_parts >= 2:
        return True
    if question_text.count("?") >= 2:
        return True
    sentences = [s for s in re.split(r"[.!?]+\s*", question_text) if s.strip()]
    return len(sentences) >= 2


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            api_key=cfg.llm.deepseek_api_key or None,
            base_url=DEEPSEEK_BASE_URL,
        )
    return _client


async def prewarm(
    context_block: str = "",
    system_prompt: str | None = None,
) -> None:
    """Send a tiny request so DeepSeek caches the system prompt prefix.

    DeepSeek automatically caches repeated prefixes across calls, but the
    first request in a session always misses. Running this at startup front-
    loads that miss (~1-2s) into warmup, so Ivan's first real question hits
    a warm cache and starts streaming ~5-10x faster.
    """
    client = _get_client()
    system_content = system_prompt or SYSTEM_PROMPT
    if context_block:
        system_content += (
            f"\n\n<user_context_and_docs>\n{context_block}\n</user_context_and_docs>"
        )
    try:
        t0 = time.perf_counter()
        resp = await client.chat.completions.create(
            model=cfg.llm.default_model,
            messages=[
                {"role": "system", "content": system_content},
                {"role": "user", "content": "ping"},
            ],
            max_tokens=1,
            # Match the real-call config so cache prefix is identical.
            extra_body={"thinking": {"type": "disabled"}},
        )
        usage = getattr(resp, "usage", None)
        logger.info(
            "LLM prewarm: {:.2f}s usage={}",
            time.perf_counter() - t0,
            getattr(usage, "model_dump", lambda: usage)() if usage else None,
        )
    except Exception as e:
        logger.warning("LLM prewarm failed (non-fatal): {}", e)


async def suggest(
    dialog_text: str,
    context_block: str = "",
    boost: bool = False,
    system_prompt: str | None = None,
) -> AsyncIterator[str]:
    """Stream suggestion tokens for the current dialog state."""
    client = _get_client()
    model = cfg.llm.boost_model if boost else cfg.llm.default_model

    system_content = system_prompt or SYSTEM_PROMPT
    if context_block:
        system_content += (
            f"\n\n<user_context_and_docs>\n{context_block}\n</user_context_and_docs>"
        )

    current_q, n_parts = _extract_current_question(dialog_text)
    multipart = _is_multipart(current_q, n_parts)
    qtype = _classify_question(current_q) if current_q else "normal"
    prior_context = (
        _extract_prior_context(dialog_text) if qtype != "normal" else ""
    )

    user_content = f"<dialog>\n{dialog_text}\n</dialog>"
    if boost:
        user_content = "[BOOST]\n" + user_content
    if current_q:
        if prior_context:
            kind_label = (
                "КОРРЕКТИРОВКА" if qtype == "correction" else "УТОЧНЕНИЕ"
            )
            user_content += (
                "\n\n=== ПРЕДЫДУЩИЙ КОНТЕКСТ (уже отвечено, нужен для смысла) ===\n"
                f"{prior_context}\n"
                "=== КОНЕЦ КОНТЕКСТА ===\n\n"
                f"=== ТЕКУЩАЯ РЕПЛИКА — {kind_label} ===\n"
                f"{current_q}\n"
                "=== КОНЕЦ ===\n\n"
            )
            if qtype == "correction":
                user_content += (
                    "Экзаменатор корректирует предыдущий ответ. Не повторяй "
                    "весь ответ заново. Признай ошибку кратко (1 строка), "
                    "затем 3-5 строк с правильной деталью и причиной, почему "
                    "путаница возникла. Ссылайся на предыдущий контекст."
                )
            else:
                user_content += (
                    "Экзаменатор просит углубить или продолжить предыдущую "
                    "тему. Предыдущий контекст показывает, о чём шла речь. "
                    "Отвечай именно на уточнение (не пересказывай основу "
                    "целиком), ориентируясь на тот же файл базы знаний."
                )
        elif multipart:
            user_content += (
                "\n\n=== СОСТАВНОЙ ВОПРОС (несколько частей, ответь на КАЖДУЮ) ===\n"
                f"{current_q}\n"
                "=== КОНЕЦ ===\n\n"
                "Это один составной вопрос из нескольких подвопросов. "
                "Ответь на КАЖДЫЙ подвопрос по правилам раздела "
                '"МНОГОЧАСТНЫЕ ВОПРОСЫ" из системного промпта: общая шапка '
                "+ пронумерованные мини-разделы. Не отвечай только на "
                "последний, не пропускай ни одного."
            )
        else:
            user_content += (
                "\n\n=== ТЕКУЩИЙ ВОПРОС, на который надо ответить СЕЙЧАС ===\n"
                f"{current_q}\n"
                "=== КОНЕЦ ТЕКУЩЕГО ВОПРОСА ===\n\n"
                "Отвечай ИСКЛЮЧИТЕЛЬНО на текущий вопрос выше. "
                "Остальные реплики в <dialog> — только фон, они уже отвечены. "
                "Не пересказывай старые ответы, не склеивай вопросы."
            )
    else:
        user_content += "\n\nПодскажи Ивану что ответить на последнюю реплику них."

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]

    # Multi-part answers need more room: each sub-answer eats ~400-500 tokens,
    # four of them blow past the single-question budget.
    max_tokens = cfg.llm.max_tokens
    if multipart:
        max_tokens = min(cfg.llm.max_tokens * 2, _MULTIPART_TOKEN_CAP)
    # V4 enables "thinking" by default which adds reasoning steps before the
    # first token — fine for boost (Ivan opted in for harder questions) but
    # kills TTFT on the regular path. Disable for non-boost calls.
    extra_body: dict = {} if boost else {"thinking": {"type": "disabled"}}

    logger.info(
        "LLM call: model={} multipart={} n_parts={} max_tokens={} thinking={}",
        model, multipart, n_parts, max_tokens,
        "on" if boost else "off",
    )

    t0 = time.perf_counter()
    first_token = True

    stream = await client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        stream=True,
        extra_body=extra_body,
    )

    finish_reason: str | None = None
    async for chunk in stream:
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.finish_reason:
            finish_reason = choice.finish_reason
        delta = choice.delta
        if delta is None or delta.content is None:
            continue
        if first_token:
            ttft = time.perf_counter() - t0
            logger.info("LLM TTFT: {:.2f}s  model={}", ttft, model)
            first_token = False
        yield delta.content
    if finish_reason == "length":
        logger.warning("LLM output truncated at max_tokens={}", max_tokens)
        yield (
            "\n\nосторожно: ответ обрезан по лимиту, скажи \"продолжи\" "
            "или \"подробнее\" чтобы получить остаток."
        )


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
