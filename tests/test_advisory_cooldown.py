"""Tests for the manual advisory cooldown (issue #16).

All tests use a fake clock, an injectable store and mocked senders; no real
SMTP or Twilio calls are made.
"""

from datetime import datetime, timedelta, timezone

import pytest

from src.prediction.advisory_cooldown import (
    DEFAULT_COOLDOWN_MINUTES,
    AdvisoryCooldownService,
    CooldownRecord,
    InMemoryCooldownStore,
    SQLiteCooldownStore,
    cooldown_message,
    load_cooldown_minutes,
    normalize_location,
)

COOLDOWN = timedelta(minutes=30)
START = datetime(2026, 11, 29, 6, 0, tzinfo=timezone.utc)


class FakeClock:
    def __init__(self, now=START):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, **kwargs):
        self.now += timedelta(**kwargs)


class FakeSender:
    """Records every delivery attempt and returns a scripted result."""

    def __init__(self, ok=True, message="sent", error=None):
        self.ok = ok
        self.message = message
        self.error = error
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.ok, self.message


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def store():
    return InMemoryCooldownStore()


@pytest.fixture
def service(store, clock):
    return AdvisoryCooldownService(store, COOLDOWN, clock=clock)


# ─────────────────────────────────────────────────────────────────────────────
# First send, duplicates and expiry
# ─────────────────────────────────────────────────────────────────────────────

def test_first_send_is_allowed_and_recorded(service, store, clock):
    sender = FakeSender()
    outcome = service.send("Dehradun, IN", "email", "HIGH", sender)

    assert outcome.sent and not outcome.suppressed
    assert outcome.decision.reason == "first_send"
    assert sender.calls == 1
    assert store.get("dehradun,in", "email") == CooldownRecord(sent_at=START, severity="HIGH")


def test_duplicate_within_cooldown_is_suppressed_without_calling_sender(service, clock):
    service.send("Dehradun, IN", "email", "HIGH", FakeSender())
    clock.advance(minutes=10)

    sender = FakeSender()
    outcome = service.send("Dehradun, IN", "email", "HIGH", sender)

    assert outcome.suppressed and not outcome.sent
    assert outcome.decision.reason == "cooldown_active"
    assert outcome.decision.remaining == timedelta(minutes=20)
    assert sender.calls == 0
    assert "Email cooldown active" in outcome.message
    assert "20 min" in outcome.message


def test_downgrade_within_cooldown_is_suppressed(service, clock):
    service.send("Dehradun, IN", "email", "SEVERE", FakeSender())
    clock.advance(minutes=5)

    for lower in ("HIGH", "MODERATE", "LOW"):
        sender = FakeSender()
        assert service.send("Dehradun, IN", "email", lower, sender).suppressed
        assert sender.calls == 0


def test_same_severity_allowed_once_cooldown_expires(service, store, clock):
    service.send("Dehradun, IN", "email", "HIGH", FakeSender())

    clock.advance(minutes=29, seconds=59)
    assert service.send("Dehradun, IN", "email", "HIGH", FakeSender()).suppressed

    clock.advance(seconds=1)  # exactly 30 minutes after the first send
    sender = FakeSender()
    outcome = service.send("Dehradun, IN", "email", "HIGH", sender)
    assert outcome.sent and outcome.decision.reason == "expired"
    assert sender.calls == 1
    assert store.get("dehradun,in", "email").sent_at == START + COOLDOWN


def test_downgrade_allowed_after_expiry_and_recorded(service, store, clock):
    service.send("Dehradun, IN", "email", "SEVERE", FakeSender())
    clock.advance(minutes=31)

    assert service.send("Dehradun, IN", "email", "LOW", FakeSender()).sent
    assert store.get("dehradun,in", "email").severity == "LOW"


# ─────────────────────────────────────────────────────────────────────────────
# Escalation
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "first, higher",
    [("LOW", "MODERATE"), ("MODERATE", "HIGH"), ("HIGH", "SEVERE"), ("LOW", "SEVERE")],
)
def test_strictly_higher_severity_bypasses_cooldown(service, clock, first, higher):
    service.send("Dehradun, IN", "email", first, FakeSender())
    clock.advance(minutes=1)

    sender = FakeSender()
    outcome = service.send("Dehradun, IN", "email", higher, sender)
    assert outcome.sent and outcome.decision.reason == "escalation"
    assert sender.calls == 1


def test_escalation_starts_a_new_cooldown_at_the_higher_severity(service, store, clock):
    service.send("Dehradun, IN", "email", "MODERATE", FakeSender())
    clock.advance(minutes=20)
    service.send("Dehradun, IN", "email", "HIGH", FakeSender())
    assert store.get("dehradun,in", "email") == CooldownRecord(
        sent_at=START + timedelta(minutes=20), severity="HIGH"
    )

    # 15 minutes after the escalation: the first cooldown would have expired,
    # but the new one (from the HIGH send) is still active.
    clock.advance(minutes=15)
    assert service.send("Dehradun, IN", "email", "HIGH", FakeSender()).suppressed
    assert service.send("Dehradun, IN", "email", "MODERATE", FakeSender()).suppressed


# ─────────────────────────────────────────────────────────────────────────────
# Location and channel isolation
# ─────────────────────────────────────────────────────────────────────────────

def test_locations_do_not_share_cooldown(service, clock):
    service.send("Dehradun, IN", "email", "HIGH", FakeSender())
    clock.advance(minutes=1)

    sender = FakeSender()
    outcome = service.send("Kedarnath, Uttarakhand", "email", "HIGH", sender)
    assert outcome.sent and outcome.decision.reason == "first_send"
    assert sender.calls == 1


def test_equivalent_location_spellings_share_cooldown(service, clock):
    service.send("Dehradun, IN", "email", "HIGH", FakeSender())
    clock.advance(minutes=1)

    assert service.send("  dehradun ,IN ", "email", "HIGH", FakeSender()).suppressed
    assert service.send("DEHRADUN,   in", "email", "HIGH", FakeSender()).suppressed


def test_email_success_does_not_suppress_sms(service, clock):
    service.send("Dehradun, IN", "email", "HIGH", FakeSender())
    clock.advance(minutes=1)

    sms = FakeSender()
    outcome = service.send("Dehradun, IN", "sms", "HIGH", sms)
    assert outcome.sent and outcome.decision.reason == "first_send"
    assert sms.calls == 1


def test_sms_success_does_not_suppress_email(service, clock):
    service.send("Dehradun, IN", "sms", "HIGH", FakeSender())
    clock.advance(minutes=1)

    assert service.send("Dehradun, IN", "email", "HIGH", FakeSender()).sent


# ─────────────────────────────────────────────────────────────────────────────
# Failed delivery
# ─────────────────────────────────────────────────────────────────────────────

def test_failed_email_does_not_start_a_cooldown(service, store, clock):
    failed = service.send("Dehradun, IN", "email", "HIGH", FakeSender(ok=False, message="SMTP auth failed"))
    assert not failed.sent and not failed.suppressed
    assert failed.message == "SMTP auth failed"
    assert store.get("dehradun,in", "email") is None

    clock.advance(minutes=1)
    retry = FakeSender()
    assert service.send("Dehradun, IN", "email", "HIGH", retry).sent
    assert retry.calls == 1


def test_failed_send_keeps_previous_cooldown_state(service, store, clock):
    service.send("Dehradun, IN", "email", "MODERATE", FakeSender())
    before = store.get("dehradun,in", "email")
    clock.advance(minutes=5)

    # Escalation is allowed, but delivery fails: state must not change.
    outcome = service.send("Dehradun, IN", "email", "SEVERE", FakeSender(ok=False))
    assert not outcome.sent
    assert store.get("dehradun,in", "email") == before


def test_sender_exception_is_reported_as_failure(service, store):
    outcome = service.send("Dehradun, IN", "sms", "HIGH", FakeSender(error=RuntimeError("Twilio down")))
    assert not outcome.sent
    assert outcome.message == "Twilio down"
    assert store.get("dehradun,in", "sms") is None


def test_failed_email_does_not_affect_sms(service, clock):
    service.send("Dehradun, IN", "email", "HIGH", FakeSender(ok=False))
    sms = FakeSender()
    assert service.send("Dehradun, IN", "sms", "HIGH", sms).sent
    assert sms.calls == 1


# ─────────────────────────────────────────────────────────────────────────────
# Explicit override
# ─────────────────────────────────────────────────────────────────────────────

def test_override_sends_during_cooldown_only_when_explicit(service, store, clock):
    service.send("Dehradun, IN", "email", "HIGH", FakeSender())
    clock.advance(minutes=5)

    assert service.send("Dehradun, IN", "email", "HIGH", FakeSender()).suppressed

    sender = FakeSender()
    outcome = service.send("Dehradun, IN", "email", "HIGH", sender, override=True)
    assert outcome.sent and outcome.overridden
    assert sender.calls == 1
    assert store.get("dehradun,in", "email").sent_at == START + timedelta(minutes=5)


def test_override_is_not_reported_when_send_was_allowed_anyway(service):
    outcome = service.send("Dehradun, IN", "email", "HIGH", FakeSender(), override=True)
    assert outcome.sent and not outcome.overridden


# ─────────────────────────────────────────────────────────────────────────────
# Shared service across entry points and persistence
# ─────────────────────────────────────────────────────────────────────────────

def test_two_entry_points_sharing_a_store_cannot_bypass_each_other(tmp_path, clock):
    """Dashboard and Agent 5 each build their send through the same store."""
    db = tmp_path / "cooldown.sqlite3"
    dashboard = AdvisoryCooldownService(SQLiteCooldownStore(db), COOLDOWN, clock=clock)
    agent5 = AdvisoryCooldownService(SQLiteCooldownStore(db), COOLDOWN, clock=clock)

    assert dashboard.send("Dehradun, IN", "email", "HIGH", FakeSender()).sent
    clock.advance(minutes=2)
    sender = FakeSender()
    assert agent5.send("Dehradun, IN", "email", "HIGH", sender).suppressed
    assert sender.calls == 0


def test_sqlite_store_survives_a_new_store_instance(tmp_path, clock):
    """A rerun, page refresh or app restart creates a new store on the same file."""
    db = tmp_path / "nested" / "cooldown.sqlite3"
    AdvisoryCooldownService(SQLiteCooldownStore(db), COOLDOWN, clock=clock).send(
        "Dehradun, IN", "sms", "SEVERE", FakeSender()
    )

    reopened = SQLiteCooldownStore(db)
    assert reopened.get("dehradun,in", "sms") == CooldownRecord(sent_at=START, severity="SEVERE")
    clock.advance(minutes=10)
    service = AdvisoryCooldownService(reopened, COOLDOWN, clock=clock)
    assert service.send("Dehradun, IN", "sms", "SEVERE", FakeSender()).suppressed


def test_sqlite_store_updates_existing_row(tmp_path):
    store = SQLiteCooldownStore(tmp_path / "cooldown.sqlite3")
    store.set("dehradun,in", "email", CooldownRecord(START, "LOW"))
    store.set("dehradun,in", "email", CooldownRecord(START + COOLDOWN, "HIGH"))
    assert store.get("dehradun,in", "email") == CooldownRecord(START + COOLDOWN, "HIGH")
    assert store.get("dehradun,in", "sms") is None


# ─────────────────────────────────────────────────────────────────────────────
# Validation and configuration
# ─────────────────────────────────────────────────────────────────────────────

def test_normalize_location():
    assert normalize_location("  Dehradun ,  IN ") == "dehradun,in"
    assert normalize_location("30.31, 78.03") == normalize_location("30.31,78.03")
    with pytest.raises(ValueError):
        normalize_location("   ")


@pytest.mark.parametrize("channel, severity", [("fax", "HIGH"), ("email", "EXTREME"), ("email", "high")])
def test_invalid_channel_or_severity_is_rejected(service, channel, severity):
    sender = FakeSender()
    with pytest.raises(ValueError):
        service.send("Dehradun, IN", channel, severity, sender)
    assert sender.calls == 0


def test_cooldown_must_be_positive(store):
    with pytest.raises(ValueError):
        AdvisoryCooldownService(store, timedelta(0))


@pytest.mark.parametrize(
    "environ, expected",
    [({}, DEFAULT_COOLDOWN_MINUTES), ({"ADVISORY_COOLDOWN_MINUTES": ""}, DEFAULT_COOLDOWN_MINUTES),
     ({"ADVISORY_COOLDOWN_MINUTES": "45"}, 45.0), ({"ADVISORY_COOLDOWN_MINUTES": "0.5"}, 0.5)],
)
def test_load_cooldown_minutes(environ, expected):
    assert load_cooldown_minutes(environ) == expected


@pytest.mark.parametrize("value", ["abc", "0", "-5", "nan", "inf"])
def test_load_cooldown_minutes_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        load_cooldown_minutes({"ADVISORY_COOLDOWN_MINUTES": value})


def test_cooldown_message_names_channel_severity_and_time(service, clock):
    service.send("Dehradun, IN", "sms", "SEVERE", FakeSender())
    clock.advance(minutes=12, seconds=30)
    decision = service.check("Dehradun, IN", "sms", "SEVERE")
    message = cooldown_message("sms", decision)
    assert message.startswith("SMS cooldown active")
    assert "SEVERE" in message
    assert "18 min" in message  # 17.5 minutes remaining, rounded up
