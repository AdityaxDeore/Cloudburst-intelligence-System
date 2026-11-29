"""Cooldown for manually sent advisories (email / SMS).

Advisories are only ever sent after an explicit user action in the UI. This
module stops the *same* advisory from being sent again shortly afterwards,
for example when a user clicks both the Dashboard and the Agent 5 send
buttons, or retries right after a successful send.

Rules, applied separately for each (normalized location, channel) pair:

* The first successful send is always allowed.
* During the cooldown, the same severity and any lower severity are
  suppressed.
* A strictly higher severity (LOW < MODERATE < HIGH < SEVERE) may be sent
  immediately; it starts a new cooldown at that severity.
* Once the cooldown has fully elapsed, any severity may be sent again.
* State is only updated after that channel reports a successful send, so a
  failed delivery never blocks a later attempt.
* A suppressed send can only go out with an explicit ``override=True``,
  which the UI only passes after the user deliberately confirms it.

The store and the clock are injectable so the logic can be tested without
Streamlit, SMTP or Twilio.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Tuple

SEVERITY_ORDER: Tuple[str, ...] = ("LOW", "MODERATE", "HIGH", "SEVERE")
CHANNELS: Tuple[str, ...] = ("email", "sms")
DEFAULT_COOLDOWN_MINUTES = 30.0
COOLDOWN_MINUTES_ENV = "ADVISORY_COOLDOWN_MINUTES"

Clock = Callable[[], datetime]
SendFn = Callable[[], Tuple[bool, str]]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def normalize_location(location: str) -> str:
    """Builds the key used to share cooldown state for one location.

    Case and surrounding/repeated whitespace are ignored, and spaces around
    commas are removed, so "Dehradun,  India" and "dehradun, india" (or
    "30.31, 78.03" and "30.31,78.03") share one cooldown.
    """
    if not isinstance(location, str) or not location.strip():
        raise ValueError("Location must be a non-empty string.")
    collapsed = " ".join(location.split())
    return re.sub(r"\s*,\s*", ",", collapsed).casefold()


def severity_rank(severity: str) -> int:
    try:
        return SEVERITY_ORDER.index(severity)
    except ValueError:
        raise ValueError(
            f"Unknown severity {severity!r}; expected one of {', '.join(SEVERITY_ORDER)}."
        ) from None


def _check_channel(channel: str) -> None:
    if channel not in CHANNELS:
        raise ValueError(f"Unknown channel {channel!r}; expected one of {', '.join(CHANNELS)}.")


def load_cooldown_minutes(environ: Mapping[str, str]) -> float:
    """Reads the cooldown length from the environment (default 30 minutes).

    Raises ValueError for a value that is not a finite, positive number so a
    misconfiguration is reported rather than silently disabling the cooldown.
    """
    raw = environ.get(COOLDOWN_MINUTES_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_COOLDOWN_MINUTES
    try:
        minutes = float(raw)
    except ValueError:
        raise ValueError(f"{COOLDOWN_MINUTES_ENV} must be a number of minutes, got {raw!r}.") from None
    if not minutes > 0 or minutes == float("inf"):
        raise ValueError(f"{COOLDOWN_MINUTES_ENV} must be a positive number of minutes, got {raw!r}.")
    return minutes


# ─────────────────────────────────────────────────────────────────────────────
# Stores
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CooldownRecord:
    """The last successful send for one location and channel."""

    sent_at: datetime
    severity: str


class InMemoryCooldownStore:
    """Dictionary-backed store, used in tests."""

    def __init__(self) -> None:
        self._records: Dict[Tuple[str, str], CooldownRecord] = {}

    def get(self, location_key: str, channel: str) -> Optional[CooldownRecord]:
        return self._records.get((location_key, channel))

    def set(self, location_key: str, channel: str, record: CooldownRecord) -> None:
        self._records[(location_key, channel)] = record


class SQLiteCooldownStore:
    """File-backed store so cooldowns survive Streamlit reruns, page refreshes
    and app restarts.

    Only the normalized location, channel, timestamp and severity are stored,
    never recipients or message contents. A new connection is opened per call
    because Streamlit runs each session on its own thread.
    """

    def __init__(self, path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS advisory_cooldown (
                    location_key TEXT NOT NULL,
                    channel      TEXT NOT NULL,
                    sent_at      TEXT NOT NULL,
                    severity     TEXT NOT NULL,
                    PRIMARY KEY (location_key, channel)
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5)

    def get(self, location_key: str, channel: str) -> Optional[CooldownRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT sent_at, severity FROM advisory_cooldown WHERE location_key = ? AND channel = ?",
                (location_key, channel),
            ).fetchone()
        if row is None:
            return None
        return CooldownRecord(sent_at=datetime.fromisoformat(row[0]), severity=row[1])

    def set(self, location_key: str, channel: str, record: CooldownRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO advisory_cooldown (location_key, channel, sent_at, severity)
                VALUES (?, ?, ?, ?)
                ON CONFLICT (location_key, channel)
                DO UPDATE SET sent_at = excluded.sent_at, severity = excluded.severity
                """,
                (location_key, channel, record.sent_at.isoformat(), record.severity),
            )


# ─────────────────────────────────────────────────────────────────────────────
# Service
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CooldownDecision:
    allowed: bool
    # "first_send" | "expired" | "escalation" | "cooldown_active"
    reason: str
    remaining: timedelta = timedelta(0)
    last: Optional[CooldownRecord] = None


@dataclass(frozen=True)
class SendOutcome:
    channel: str
    decision: CooldownDecision
    sent: bool
    suppressed: bool
    overridden: bool
    message: str


class AdvisoryCooldownService:
    """The single entry point both UI send actions use."""

    def __init__(self, store, cooldown: timedelta, clock: Clock = utc_now) -> None:
        if cooldown <= timedelta(0):
            raise ValueError("Cooldown must be a positive duration.")
        self.store = store
        self.cooldown = cooldown
        self.clock = clock

    def check(self, location: str, channel: str, severity: str) -> CooldownDecision:
        _check_channel(channel)
        rank = severity_rank(severity)
        last = self.store.get(normalize_location(location), channel)
        if last is None:
            return CooldownDecision(allowed=True, reason="first_send")

        elapsed = self.clock() - last.sent_at
        if elapsed >= self.cooldown:
            return CooldownDecision(allowed=True, reason="expired", last=last)
        if rank > severity_rank(last.severity):
            return CooldownDecision(allowed=True, reason="escalation", last=last)
        return CooldownDecision(
            allowed=False,
            reason="cooldown_active",
            remaining=self.cooldown - elapsed,
            last=last,
        )

    def send(
        self,
        location: str,
        channel: str,
        severity: str,
        send_fn: SendFn,
        override: bool = False,
    ) -> SendOutcome:
        """Sends through ``send_fn`` unless the cooldown suppresses it.

        ``send_fn`` performs the actual delivery and returns ``(ok, message)``.
        It is not called at all when the send is suppressed. ``override`` must
        only be True after an explicit user confirmation.
        """
        decision = self.check(location, channel, severity)
        if not decision.allowed and not override:
            return SendOutcome(
                channel=channel,
                decision=decision,
                sent=False,
                suppressed=True,
                overridden=False,
                message=cooldown_message(channel, decision),
            )

        try:
            ok, message = send_fn()
        except Exception as exc:  # a delivery error must not crash the UI
            ok, message = False, str(exc)

        if ok:
            self.store.set(
                normalize_location(location),
                channel,
                CooldownRecord(sent_at=self.clock(), severity=severity),
            )
        return SendOutcome(
            channel=channel,
            decision=decision,
            sent=bool(ok),
            suppressed=False,
            overridden=override and not decision.allowed,
            message=message,
        )


def _format_duration(delta: timedelta) -> str:
    minutes = max(1, int(-(-delta.total_seconds() // 60)))  # round up
    return f"{minutes} min"


def cooldown_message(channel: str, decision: CooldownDecision) -> str:
    """User-facing text explaining why a send was suppressed."""
    label = "Email" if channel == "email" else "SMS"
    sent = f"a {decision.last.severity} advisory" if decision.last else "an advisory"
    return (
        f"{label} cooldown active ({_format_duration(decision.remaining)} left): "
        f"{sent} was already sent for this location. Only a higher severity "
        f"can be sent before then."
    )
