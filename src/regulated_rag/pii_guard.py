"""Regex-based PII redaction guard.

Masks structured identifiers (SSN, PAN, email, phone, credit card numbers)
before any answer or audit log leaves the system boundary. This is a
deterministic, zero-latency first line of defence; pair with an NER model
(e.g. Microsoft Presidio) in production for unstructured PII like names.

The order of PATTERNS matters: SSN and PAN are matched before EMAIL/PHONE
to avoid partial overlaps from less specific patterns consuming digits.
"""

import re
from typing import List, Tuple

# --- Compiled patterns (order matters — most specific first) ---
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
AADHAAR_RE = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?:\+\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{4}|\d{10})\b"
)
CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")

PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (SSN_RE, "[REDACTED_SSN]"),
    (PAN_RE, "[REDACTED_PAN]"),
    (AADHAAR_RE, "[REDACTED_AADHAAR]"),
    (EMAIL_RE, "[REDACTED_EMAIL]"),
    (PHONE_RE, "[REDACTED_PHONE]"),
    (CARD_RE, "[REDACTED_CARD]"),
]


def redact_pii(text: str) -> Tuple[str, bool]:
    """Mask common PII patterns before returning responses or writing logs.

    Returns:
        A (cleaned_text, was_anything_redacted) tuple.
    """
    redacted = text
    found = False
    for pattern, token in PATTERNS:
        new_text, count = pattern.subn(token, redacted)
        if count > 0:
            found = True
            redacted = new_text
    return redacted, found
