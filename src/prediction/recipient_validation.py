"""Input validation for manual advisory recipients (email and SMS).

Email addresses are validated using standard-library checks (with control-character
and whitespace guards), and SMS phone numbers must use documented international
E.164 format (+<country code><subscriber number>, 7-15 digits after '+').

Validation errors describe what is wrong without echoing raw recipient
addresses, phone numbers, or environment credentials so sensitive details are
kept out of logs and user-facing diagnostics.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Tuple

MAX_EMAIL_LENGTH = 254
MAX_LOCAL_PART_LENGTH = 64
MAX_DOMAIN_LENGTH = 253
MAX_DOMAIN_LABEL_LENGTH = 63

_EMAIL_LOCAL_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+$")
_DOMAIN_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?$")
_E164_PHONE_RE = re.compile(r"^\+[1-9][0-9]{6,14}$")

E164_EXAMPLE = "+14155552671"
EMAIL_EXAMPLE = "name@example.com"


def validate_email(value: object) -> str:
    """Validate and trim a single email address without rewriting it.

    Raises ValueError with an actionable message (containing no raw PII) when
    the value is empty, whitespace-only, contains control characters, or fails
    address syntax checks.
    """
    if not isinstance(value, str):
        raise ValueError("Email recipient must be text.")

    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Email recipient cannot be empty or whitespace-only.")

    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError(
            f"Invalid email address; remove internal spaces or control characters (e.g., {EMAIL_EXAMPLE})."
        )

    if len(cleaned) > MAX_EMAIL_LENGTH or cleaned.count("@") != 1:
        raise ValueError(
            f"Invalid email address format; expected an address like {EMAIL_EXAMPLE}."
        )

    local, domain = cleaned.split("@")
    if (
        not local
        or len(local) > MAX_LOCAL_PART_LENGTH
        or local.startswith(".")
        or local.endswith(".")
        or ".." in local
        or not _EMAIL_LOCAL_RE.fullmatch(local)
    ):
        raise ValueError(
            f"Invalid email local part; expected an address like {EMAIL_EXAMPLE}."
        )

    if (
        not domain
        or len(domain) > MAX_DOMAIN_LENGTH
        or "." not in domain
    ):
        raise ValueError(
            f"Invalid email domain; include a full domain like {EMAIL_EXAMPLE}."
        )

    labels = domain.split(".")
    for label in labels:
        if (
            not label
            or len(label) > MAX_DOMAIN_LABEL_LENGTH
            or not _DOMAIN_LABEL_RE.fullmatch(label)
        ):
            raise ValueError(
                f"Invalid email domain; expected an address like {EMAIL_EXAMPLE}."
            )

    tld = labels[-1]
    is_alpha_tld = len(tld) >= 2 and tld.isalpha()
    is_punycode_tld = tld.lower().startswith("xn--") and len(tld) > 4
    if not (is_alpha_tld or is_punycode_tld):
        raise ValueError(
            f"Invalid email domain ending; expected an address like {EMAIL_EXAMPLE}."
        )

    return cleaned


def validate_email_recipients(recipients: Optional[Iterable[object]]) -> Tuple[str, ...]:
    """Validate a sequence of email recipient strings, trimming each entry.

    Raises ValueError if the list is empty, contains blank/whitespace-only
    entries, or contains any malformed address. Duplicate normalized entries are
    removed while preserving order.
    """
    if recipients is None:
        raise ValueError("Add at least one email recipient before sending an advisory.")
    if isinstance(recipients, (str, bytes)):
        raise ValueError("Email recipients must be provided as a list of addresses.")

    items = list(recipients)
    if not items:
        raise ValueError("Add at least one email recipient before sending an advisory.")

    normalized: List[str] = []
    seen = set()
    for index, raw in enumerate(items, start=1):
        try:
            email = validate_email(raw)
        except ValueError as exc:
            raise ValueError(f"Email recipient #{index}: {exc}") from None
        key = email.casefold()
        if key not in seen:
            seen.add(key)
            normalized.append(email)

    return tuple(normalized)


def parse_email_lines(raw_text: Optional[str]) -> Tuple[List[str], List[str]]:
    """Parse optional multi-line email input for the UI.

    Blank lines are ignored so an empty optional field produces no errors;
    non-empty invalid lines return line-numbered error messages without echoing
    raw addresses.
    """
    if not raw_text:
        return [], []

    valid: List[str] = []
    errors: List[str] = []
    seen = set()
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            email = validate_email(raw_line)
        except ValueError as exc:
            errors.append(f"Line {line_no}: {exc}")
        else:
            key = email.casefold()
            if key not in seen:
                seen.add(key)
                valid.append(email)

    return valid, errors


def validate_phone_number(value: object) -> str:
    """Validate and trim an international SMS destination in E.164 format.

    Documented format: '+' followed by country code (first digit 1-9) and
    subscriber digits, 7-15 digits total after '+' (e.g., +14155552671).
    Leading/trailing whitespace is trimmed; invalid numbers are never
    silently rewritten into another destination.
    """
    if not isinstance(value, str):
        raise ValueError(
            f"SMS recipient must use international E.164 format with country code (e.g., {E164_EXAMPLE})."
        )

    cleaned = value.strip()
    if not cleaned:
        raise ValueError("SMS recipient phone number cannot be empty or whitespace-only.")

    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError(
            f"Invalid phone number format. Use international E.164 format with country code and no spaces or dashes (e.g., {E164_EXAMPLE})."
        )

    if not _E164_PHONE_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid phone number format. Use international E.164 format with country code and 7-15 digits after '+' (e.g., {E164_EXAMPLE})."
        )

    return cleaned


def parse_optional_phone(raw_text: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Validate optional SMS text input for the UI.

    Empty or whitespace-only input returns (None, None). Non-empty input
    returns (normalized_e164, None) or (None, actionable_error).
    """
    if raw_text is None or not raw_text.strip():
        return None, None
    try:
        return validate_phone_number(raw_text), None
    except ValueError as exc:
        return None, str(exc)
