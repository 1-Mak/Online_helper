"""Context state: user notes, loaded files, custom system prompt override."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from cue.context.loader import SUPPORTED_EXT, load_file, approx_tokens
from cue.utils.logging import logger


_QUESTION_RE = re.compile(r"^\s*вопрос\s*(\d+)\s*[-–—]\s*(.+?)\s*$", re.IGNORECASE)

_WORD_RE = re.compile(r"[а-яa-z]{4,}")

# Common filler that shouldn't decide which file gets attached.
_STOPWORDS = frozenset({
    "что", "как", "это", "для", "или", "когда", "если", "какой",
    "какая", "какие", "какое", "чтобы", "тогда", "такое", "такая",
    "такие", "также", "также", "чем", "где", "кто", "кого", "кому",
    "можно", "нужно", "надо", "сколько", "почему", "зачем",
    "расскажи", "расскажите", "опиши", "опишите", "объясни",
    "объясните", "поясни", "поясните", "скажи", "скажите", "дай",
    "дайте", "назови", "назовите", "приведи", "приведите",
    "про", "еще", "ещё", "говорит", "сейчас", "будет", "может",
    "мне", "ему", "нам", "них", "мои", "твой", "моя", "наш",
    "ваш", "свой", "этот", "этой", "этом", "этих", "этими",
    "вопрос", "номер",
    "with", "this", "that", "from", "what", "when", "where",
})


def _stem(word: str) -> str:
    """Trim last two chars on long words to merge Russian inflections
    (охлаждение / охлаждения / охлаждением → "охлажден")."""
    return word[:-2] if len(word) >= 6 else word


# Ordinal-word stems → question number. Stems chosen to cover all case
# endings: "первого / первому / первом / первой / первую" → "перв".
# "Вопрос двадцатый" or "по восьмому вопросу" should all resolve.
_ORDINAL_STEMS: dict[str, int] = {
    "перв": 1, "втор": 2, "трет": 3, "четверт": 4, "пят": 5,
    "шест": 6, "седьм": 7, "восьм": 8, "девят": 9, "десят": 10,
    "одиннадцат": 11, "двенадцат": 12, "тринадцат": 13,
    "четырнадцат": 14, "пятнадцат": 15, "шестнадцат": 16,
    "семнадцат": 17, "восемнадцат": 18, "девятнадцат": 19,
    "двадцат": 20,
}

_QUESTION_KEYWORD_RE = re.compile(r"вопрос|номер")


def _word_numbers_in_query(q_lower: str) -> set[int]:
    """Extract question numbers mentioned via ordinal words.

    Fires only when the query also contains 'вопрос' / 'номер' nearby — so
    'пятый' alone in random text isn't treated as Q5, but 'пятый вопрос' or
    'по восьмому вопросу' is.
    """
    if not _QUESTION_KEYWORD_RE.search(q_lower):
        return set()
    found: set[int] = set()
    for stem, num in _ORDINAL_STEMS.items():
        # Match the stem on a word boundary; inflection suffix follows.
        if re.search(rf"\b{stem}\w*", q_lower):
            found.add(num)
    return found


def list_profiles(context_root: Path) -> list[str]:
    """Each subfolder under ``context_root`` is a profile (its name is the id).

    Returns sorted names of all readable subdirectories; empty list if the
    root itself is missing.
    """
    if not context_root.exists() or not context_root.is_dir():
        return []
    return sorted(p.name for p in context_root.iterdir() if p.is_dir())


def _parse_question(stem: str) -> tuple[int | None, str]:
    m = _QUESTION_RE.match(stem)
    if not m:
        return None, stem.strip()
    return int(m.group(1)), m.group(2).strip()


@dataclass
class LoadedFile:
    path: Path
    text: str
    enabled: bool = True
    q_num: int | None = None
    q_topic: str = ""
    _norm_cache: str = field(default="", init=False, repr=False, compare=False)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def tokens(self) -> int:
        return approx_tokens(self.text) if self.enabled else 0

    @property
    def norm_text(self) -> str:
        """Lowercased, ё→е body text. Cached for cheap repeated scans."""
        if not self._norm_cache:
            self._norm_cache = self.text.lower().replace("ё", "е")
        return self._norm_cache


class ContextState:
    """Holds everything user has loaded: notes, files, custom system prompt."""

    def __init__(self):
        self.user_notes: str = ""
        self.custom_system_prompt: str = ""  # if non-empty, replaces default
        self.files: list[LoadedFile] = []

    def add_file(self, path: Path) -> LoadedFile:
        # skip duplicates
        for f in self.files:
            if f.path == path:
                return f
        text = load_file(path)
        q_num, q_topic = _parse_question(path.stem)
        lf = LoadedFile(path=path, text=text, q_num=q_num, q_topic=q_topic)
        self.files.append(lf)
        logger.info("Loaded {} ({} tokens)", path.name, lf.tokens)
        return lf

    def match_files(self, query: str, top_k: int = 2) -> list[LoadedFile]:
        """Score enabled files against a query; return best matches or [].

        Scoring (additive per file):
        - +100 if the query explicitly cites ``вопрос N`` / ``№N`` matching
          ``f.q_num`` — avoids "5 стадий охлаждения" yanking Q5 on a numeral.
        - +10 per word-stem in the filename's topic that appears in the query.
          Keeps high-precision hits when the query names the topic directly.
        - +3 per occurrence of a query word-stem inside the file BODY, capped
          at 30 per stem so one buzzword can't drown the rest. Catches things
          like "шпик" that live deep inside a file whose title is different
          (e.g. "формовка").
        """
        if not query:
            return []
        q_lower = query.lower().replace("ё", "е")
        nums_in_query = {
            int(n) for n in re.findall(r"(?:вопрос|номер|№)\s*(\d+)", q_lower)
        }
        nums_in_query |= _word_numbers_in_query(q_lower)

        # Query stems that we'll search the body for. Stopwords stripped to
        # stop common filler from scoring every file equally.
        query_stems = {
            _stem(w) for w in _WORD_RE.findall(q_lower) if w not in _STOPWORDS
        }

        scored: list[tuple[int, LoadedFile]] = []
        for f in self.files:
            if not f.enabled:
                continue
            score = 0
            if f.q_num is not None and f.q_num in nums_in_query:
                score += 100
            topic_src = (f.q_topic or f.path.stem).lower().replace("ё", "е")
            for word in _WORD_RE.findall(topic_src):
                if _stem(word) in q_lower:
                    score += 10
            if query_stems:
                body = f.norm_text
                for stem in query_stems:
                    hits = body.count(stem)
                    if hits:
                        score += min(hits, 10) * 3
            if score > 0:
                scored.append((score, f))

        scored.sort(key=lambda x: -x[0])
        top = [f for _, f in scored[:top_k]]
        if top:
            logger.info(
                "match_files: {} → {}",
                query[:60].replace("\n", " "),
                [(f.path.name, s) for s, f in scored[:top_k]],
            )
        return top

    def remove_file(self, path: Path) -> None:
        self.files = [f for f in self.files if f.path != path]

    def clear_files(self) -> None:
        self.files.clear()

    def total_tokens(self) -> int:
        t = approx_tokens(self.user_notes)
        for f in self.files:
            t += f.tokens
        return t

    def build_context_block(self, active_refs: list[LoadedFile] | None = None) -> str:
        """Assemble the context text that goes into LLM system prompt.

        - Notes always included.
        - Question files (``Вопрос N - тема``) included as a TOC only; their
          full text is attached only when they are in ``active_refs``.
        - Non-question files included in full (they're presumably small/general).
        """
        parts = []
        if self.user_notes.strip():
            parts.append("=== Заметки пользователя ===\n" + self.user_notes.strip())

        active_paths = {f.path for f in (active_refs or [])}

        question_files = sorted(
            (f for f in self.files if f.enabled and f.q_num is not None),
            key=lambda x: x.q_num or 0,
        )
        if question_files:
            toc = "\n".join(f"Вопрос {f.q_num}: {f.q_topic}" for f in question_files)
            parts.append(
                "=== Оглавление базы знаний (подробный текст — только для активных) ===\n"
                + toc
            )

        for f in self.files:
            if not f.enabled or not f.text.strip():
                continue
            if f.q_num is not None:
                if f.path not in active_paths:
                    continue
                header = f"=== Полный ответ: Вопрос {f.q_num} — {f.q_topic} ==="
            else:
                header = f"=== {f.name} ==="
            parts.append(f"{header}\n{f.text.strip()}")

        return "\n\n".join(parts)

    def effective_system_prompt(self, default: str) -> str:
        return self.custom_system_prompt.strip() or default

    def load_folder(self, folder: Path) -> None:
        """Auto-load system_prompt, notes and all supported knowledge files
        from a project folder so they don't need to be re-added via UI on
        every launch.

        Conventions (at any depth inside ``folder``):
        - ``system_prompt.md`` / ``.txt`` → overrides default system prompt
        - ``notes.md`` / ``.txt``         → populates user_notes
        - every other supported file      → loaded as a knowledge reference
        """
        if not folder.exists() or not folder.is_dir():
            logger.info("Context folder {} not found, skipping auto-load", folder)
            return

        for p in sorted(folder.rglob("*")):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext not in SUPPORTED_EXT:
                continue

            stem = p.stem.lower()
            if stem == "system_prompt" and ext in (".md", ".txt"):
                try:
                    text = p.read_text(encoding="utf-8", errors="ignore").strip()
                    if text:
                        self.custom_system_prompt = text
                        logger.info("Loaded custom system prompt from {}", p.name)
                except Exception as e:
                    logger.exception("Failed to read {}: {}", p, e)
                continue

            if stem == "notes" and ext in (".md", ".txt"):
                try:
                    text = p.read_text(encoding="utf-8", errors="ignore").strip()
                    if text:
                        self.user_notes = text
                        logger.info("Loaded user notes from {}", p.name)
                except Exception as e:
                    logger.exception("Failed to read {}: {}", p, e)
                continue

            try:
                self.add_file(p)
            except Exception as e:
                logger.exception("Failed to load {}: {}", p.name, e)
