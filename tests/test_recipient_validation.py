"""Unit tests for alert recipient validation (issue #17)."""

import pytest

from src.prediction.recipient_validation import (
    parse_email_lines,
    parse_optional_phone,
    validate_email,
    validate_email_recipients,
    validate_phone_number,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("user@example.com", "user@example.com"),
        ("  alerts+dehradun@weather.org  ", "alerts+dehradun@weather.org"),
        ("first.last@sub.domain.co.in", "first.last@sub.domain.co.in"),
        ("ops@example.xn--p1ai", "ops@example.xn--p1ai"),
    ],
)
def test_validate_email_accepts_valid_addresses_and_trims_whitespace(raw, expected):
    assert validate_email(raw) == expected


@pytest.mark.parametrize(
    "bad_email",
    [
        "",
        "   ",
        "\t\n",
        None,
        123,
        "plainaddress",
        "@example.com",
        "user@",
        "user@localhost",
        "user@.example.com",
        "user@example.com.",
        "user@example..com",
        ".user@example.com",
        "user.@example.com",
        "us..er@example.com",
        "user name@example.com",
        "user@exa mple.com",
        "a@b@example.com",
        "user@example.123",
        "user@-example.com",
        "user@example-.com",
        "user@example.com\r\nBcc:other@example.com",
    ],
)
def test_validate_email_rejects_empty_whitespace_and_malformed_addresses(bad_email):
    with pytest.raises(ValueError):
        validate_email(bad_email)


def test_validate_email_recipients_deduplicates_and_preserves_order():
    result = validate_email_recipients(
        ["  first@example.com ", "second@example.com", "First@example.com"]
    )
    assert result == ("first@example.com", "second@example.com")


def test_validate_email_recipients_rejects_empty_and_mixed_batches():
    with pytest.raises(ValueError, match="Add at least one email recipient"):
        validate_email_recipients([])

    with pytest.raises(ValueError, match="Email recipient #2"):
        validate_email_recipients(["valid@example.com", "not-an-email"])


def test_validate_email_error_does_not_leak_raw_recipient():
    secret_like = "private.recipient+secret@invalid-domain"
    with pytest.raises(ValueError) as exc_info:
        validate_email_recipients([secret_like])
    assert secret_like not in str(exc_info.value)


def test_parse_email_lines_handles_optional_blank_lines_and_reports_line_numbers():
    valid, errors = parse_email_lines("\n   \n")
    assert valid == []
    assert errors == []

    valid, errors = parse_email_lines("  one@example.com \n\nbad-address\n two@example.org ")
    assert valid == ["one@example.com", "two@example.org"]
    assert len(errors) == 1
    assert errors[0].startswith("Line 3:")
    assert "bad-address" not in errors[0]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("+14155552671", "+14155552671"),
        ("  +919876543210  ", "+919876543210"),
        ("+442079460958", "+442079460958"),
        ("+8801000000000", "+8801000000000"),
        ("+61412345678", "+61412345678"),
        ("+1234567", "+1234567"),
        ("+123456789012345", "+123456789012345"),
    ],
)
def test_validate_phone_number_accepts_international_e164_numbers(raw, expected):
    assert validate_phone_number(raw) == expected


@pytest.mark.parametrize(
    "bad_phone",
    [
        "",
        "   ",
        None,
        9876543210,
        "9876543210",
        "00919876543210",
        "+0123456789",
        "+123456",
        "+1234567890123456",
        "+1 415 555 2671",
        "+91-9876543210",
        "+1415abc2671",
        "+",
        "+1415\r\n5552671",
        "+९१९८७६५४३२१०",
        "+٩١٩٨٧٦५٤٣٢١٠",
        "+9198765४३२१०",
        "+1415٥٥٥2671",
    ],
)
def test_validate_phone_number_rejects_invalid_and_never_rewrites(bad_phone):
    with pytest.raises(ValueError):
        validate_phone_number(bad_phone)


@pytest.mark.parametrize(
    "unicode_phone",
    [
        "+९१९८७६५४३२१०",
        "+٩١٩٨٧٦५٤٣٢١٠",
        "+9198765४३२१०",
        "+1415٥٥٥2671",
    ],
)
def test_validate_phone_number_rejects_non_ascii_and_mixed_numerals(unicode_phone):
    with pytest.raises(ValueError, match="international E.164"):
        validate_phone_number(unicode_phone)
    number, err = parse_optional_phone(unicode_phone)
    assert number is None
    assert err is not None


def test_validate_phone_error_does_not_leak_raw_number():
    raw_phone = "9876543210-secret"
    with pytest.raises(ValueError) as exc_info:
        validate_phone_number(raw_phone)
    assert raw_phone not in str(exc_info.value)


def test_parse_optional_phone_treats_blank_as_unset_and_validates_non_empty():
    assert parse_optional_phone("") == (None, None)
    assert parse_optional_phone("   ") == (None, None)
    assert parse_optional_phone(None) == (None, None)

    assert parse_optional_phone("  +919876543210 ") == ("+919876543210", None)

    number, err = parse_optional_phone("9876543210")
    assert number is None
    assert err is not None and "E.164" in err
