import re
from typing import Tuple

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?:\+\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{4}|\d{10})\b"
)
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")

PATTERNS = [
    (SSN_RE, "[REDACTED_SSN]"),
    (PAN_RE, "[REDACTED_PAN]"),
    (EMAIL_RE, "[REDACTED_EMAIL]"),
    (PHONE_RE, "[REDACTED_PHONE]"),
    (CARD_RE, "[REDACTED_CARD]"),
]


def redact_pii(text: str) -> Tuple[str, bool]:
    """Mask common PII patterns before returning responses or writing logs."""
    redacted = text
    found = False
    for pattern, token in PATTERNS:
        new_text, count = pattern.subn(token, redacted)
        if count > 0:
            found = True
            redacted = new_text
    return redacted, found
