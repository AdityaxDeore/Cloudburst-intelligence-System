# Contributing to CloudBurst Intelligence System 🌩️

Thank you for your interest in contributing to CloudBurst!

We welcome developers, students, researchers, and open-source
enthusiasts to help improve our AI-powered cloudburst detection
and early warning system.

## 1. Getting Started

Before contributing:

- Read the project README.
- Explore the existing project structure.
- Check the open GitHub issues labelled `wocs`.
- Read the issue description and acceptance criteria before claiming it.

## 2. Development Setup

### Prerequisites

- Python 3.10 or a compatible project-supported version
- Git
- GitHub account

### Fork and Clone

Fork this repository on GitHub, then run:

```bash
git clone https://github.com/Nandaninaulaa/Cloudburst-intelligence-System.git
cd Cloudburst-intelligence-System
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Copy `.env.example` to `.env` and configure the required
API credentials.

Never commit your `.env` file or expose API keys.

### Run the Application

```bash
streamlit run src/prediction/app.py
```

## 3. Claiming a WOCS Issue

The WOCS Issue Assignment Bot manages issue claims.

### Before requesting an assignment

1. Star the [CloudBurst Intelligence System repository](https://github.com/Nandaninaulaa/Cloudburst-intelligence-System).
2. Make sure your star is publicly visible so the bot can verify it.
3. Choose an open issue labelled `wocs`.
4. Read its description and acceptance criteria.
5. Comment with the exact command `/assign`.

The bot assigns the issue only if:

- Your repository star is visible in GitHub's stargazer listing.
- The issue is open, labelled `wocs`, and unassigned.
- You do not already have another open issue assigned in this repository.

Each contributor may hold **one open issue at a time**, and each issue may have **one assignee**.

### Bot commands

- `/assign` — request an eligible open WOCS issue.
- `/unassign` — release an issue currently assigned to you.
- `/help` — display the bot commands.

To request a different issue, first close your completed issue or comment `/unassign` on the issue you are releasing. When submitting a PR, include `Closes #ISSUE_NUMBER` in the description so GitHub closes the issue when the PR is merged.

**Star visibility note:** GitHub's API may not expose stars hidden by profile privacy settings. The bot can verify only stars returned by the repository's stargazer list. If you have starred the repository but verification fails, contact the maintainer for manual review.

## 4. Branch Naming

Create a separate branch for each contribution.

Examples:

- feat/issue-12-weather-improvements
- fix/issue-15-api-security
- docs/issue-18-documentation

## 5. Coding Guidelines

- Follow Python PEP 8 conventions.
- Use descriptive variable and function names.
- Write modular and reusable code.
- Add comments where necessary.
- Handle errors appropriately.
- Avoid unnecessary dependencies.
- Never commit secrets, credentials, or personal data.

## 6. Testing

Before submitting a pull request:

- Run relevant tests.
- Check for errors and regressions.
- Verify that existing functionality still works.
- Add tests for new functionality wherever appropriate.

Run the test suite using:

```bash
python -m pytest
```

## 7. Pull Request Guidelines

Your pull request should include:

- A clear and descriptive title.
- A summary of changes.
- The related issue number.
- Testing performed.
- Screenshots for UI changes, where relevant.

Link the issue using:

```text
Closes #ISSUE_NUMBER
```

Keep pull requests focused and avoid unrelated changes.

## 8. Review Process

Maintainers will review submitted pull requests.

You may be asked to:

- Fix bugs.
- Improve code quality.
- Add missing tests.
- Update documentation.
- Make changes based on review feedback.

Please respond constructively to review comments.

## 9. Winter of Code Social

For WOCS contributions:

- Contributors must register for WOCS.
- PRs must satisfy the project's contribution requirements.
- Project Admins or Mentors assign the final difficulty level.
- Eligible merged PRs require the correct WOCS labels.

The Project Admin or Mentor is responsible for assigning
the WOCS labels before merging.

## 10. Code of Conduct

Be respectful, collaborative, and constructive.

Help beginners, communicate clearly, and maintain a
welcoming open-source environment.

Thank you for helping build CloudBurst! 💙
