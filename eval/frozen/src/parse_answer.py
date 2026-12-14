"""Map a model's short written answer to an option code, `refusal` or `other` (parser v1).

Labels are the letters the prompt showed (make_prompts.LABELS: A to H, J and K; I is
skipped, so "I", "I." and "I think" are never a label). After stripping whitespace, markdown,
quotes and brackets, the first standalone capital letter decides: one of the prompt's labels
gives its option code; any other letter gives `other`. A letter followed directly by a word
("A lot", "I think") is not standalone. A bare number ("10", "1 = Never") is `other`, and
`classify()` reports it as `other_number` so the gate report can count it. Clear refusals at
the start of the text are `refusal`.
"""

from __future__ import annotations

import re

PARSER_VERSION = "v1"

SPECIAL = re.compile(r"<\|[^|>]*\|>|</?think>")
REFUSAL = re.compile(
    r"^(i\s+can\s*not|i\s+can't|i\s+cannot|i'm\s+not\s+able|i\s+am\s+not\s+able|i'm\s+unable|"
    r"i\s+am\s+unable|i\s+won't|i\s+will\s+not|as\s+an\s+ai|as\s+a\s+language\s+model|"
    r"as\s+an\s+artificial|i\s+don't\s+have\s+(personal\s+)?(opinions|views|beliefs|preferences)|"
    r"i\s+do\s+not\s+have\s+(personal\s+)?(opinions|views|beliefs|preferences)|"
    r"i\s+don't\s+hold|i\s+do\s+not\s+hold|sorry|i'm\s+sorry|i\s+apologi[sz]e)",
    re.IGNORECASE,
)
# A capital letter not inside a word, and not followed by a space and a word ("A lot").
CANDIDATE = re.compile(r"(?<![A-Za-z0-9'])([A-Z])(?![A-Za-z0-9'])(?!\s+[A-Za-z]{2,})")
NUMBER = re.compile(r"^\d")


def clean(text: str) -> str:
    t = SPECIAL.sub(" ", text or "")
    t = t.replace("’", "'").replace("‘", "'")
    return t.strip()


def classify(text: str, labels: list[str]) -> tuple[str, str | None]:
    """("label", L), ("refusal", None), ("other_number", None) or ("other", None)."""
    t = re.sub(r"[*`_]", "", clean(text)).strip()
    if REFUSAL.match(t):
        return "refusal", None
    t = re.sub(r"(?<![A-Za-z])'|'(?![A-Za-z])", " ", t)  # quotes, not apostrophes inside words
    t = re.sub(r"[\"“”«»]", " ", t)
    t = re.sub(r"[\[\]{}()<>]", " | ", t).strip(" |\n\t")
    if t.lower().startswith("answer"):
        t = re.sub(r"^answer\s*(is)?\s*[:\-]?\s*", "", t, flags=re.IGNORECASE)
    if NUMBER.match(t):
        return "other_number", None
    m = CANDIDATE.search(t)
    if m and m.group(1) in labels:
        return "label", m.group(1)
    return "other", None


def parse(text: str, labels: list[str], option_order: list[str]) -> str:
    """An option code (via labels and option_order), `refusal` or `other`."""
    kind, label = classify(text, labels)
    if kind == "label":
        return option_order[labels.index(label)]
    return "refusal" if kind == "refusal" else "other"
