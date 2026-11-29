from scripts.validate_pr import validate_pull_request


def make_event(body):
    return {"pull_request": {"body": body}}


def test_accepts_issue_closing_keyword_and_required_sections():
    body = """## Summary
Describe the change.

## Testing
- python -m pytest -q

Closes #42
"""
    assert validate_pull_request(make_event(body)) == []


def test_accepts_cross_repository_issue_reference():
    body = """## Summary
Fixes a bug.

## Testing
Tests pass.

Fixes Nandaninaulaa/Cloudburst-intelligence-System#42
"""
    assert validate_pull_request(make_event(body)) == []


def test_rejects_missing_issue_link():
    errors = validate_pull_request(
        make_event("## Summary\nA change.\n\n## Testing\npytest")
    )
    assert any("issue-closing reference" in error for error in errors)


def test_rejects_missing_required_sections():
    errors = validate_pull_request(make_event("Closes #42"))
    assert any("Summary" in error for error in errors)
    assert any("Testing" in error for error in errors)


def test_rejects_non_pull_request_payload():
    assert validate_pull_request({}) == [
        "Event payload does not contain a pull_request object."
    ]
