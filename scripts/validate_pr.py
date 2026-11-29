"""Validate pull-request metadata used by the repository contribution workflow."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ISSUE_CLOSING_PATTERN = re.compile(
    r"\b(?:close[sd]?|fix(?:es|ed)?|resolve[sd]?)\s+"
    r"(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#\d+\b",
    re.IGNORECASE,
)

REQUIRED_SECTIONS = ("summary", "testing")


def validate_pull_request(payload: dict[str, Any]) -> list[str]:
    """Return policy violations for a GitHub pull_request event payload."""
    pull_request = payload.get("pull_request")
    if not isinstance(pull_request, dict):
        return ["Event payload does not contain a pull_request object."]

    body = pull_request.get("body") or ""
    if not isinstance(body, str):
        body = ""

    errors: list[str] = []
    if not ISSUE_CLOSING_PATTERN.search(body):
        errors.append(
            "Add an issue-closing reference, for example Closes #123, "
            "Fixes #123, or Resolves #123."
        )

    headings = {
        match.group(1).strip().lower()
        for match in re.finditer(r"(?m)^#{1,6}\s+(.+?)\s*#*\s*$", body)
    }
    for section in REQUIRED_SECTIONS:
        if section not in headings:
            errors.append(f"Add a {section.title()} section to the PR description.")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--event",
        default="",
        help="Path to the GitHub Actions event JSON (defaults to GITHUB_EVENT_PATH).",
    )
    args = parser.parse_args()

    event_path = args.event or os.environ.get("GITHUB_EVENT_PATH", "")
    if not event_path:
        print("ERROR: provide --event or set GITHUB_EVENT_PATH.", file=sys.stderr)
        return 2

    try:
        payload = json.loads(Path(event_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: could not read GitHub event payload: {exc}", file=sys.stderr)
        return 2

    errors = validate_pull_request(payload)
    if errors:
        print("Pull request policy validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1

    print("Pull request policy validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
