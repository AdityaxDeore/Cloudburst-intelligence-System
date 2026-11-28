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
.venv\\Scripts\\activate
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

The WOCS Issue Assignment Bot manages issue claims:

1. Choose an open issue labelled `wocs`.
2. Read its description and acceptance criteria.
3. Comment with the exact command `/assign`.
4. The bot assigns the issue if it is unassigned and you do not already have another open issue assigned in this repository.
5. Each contributor may hold **one open issue at a time**, and each issue may have **one assignee**.

Useful bot commands:

- `/assign` — request an open WOCS issue.
- `/unassign` — release an issue currently assigned to you.
- `/help` — display the bot commands.

To request a different issue, first close your completed issue or comment `/unassign` on the issue you are releasing. When submitting a PR, include `Closes #ISSUE_NUMBER` in the description so GitHub closes the issue when the PR is merged.

The bot may remind you to star the repository if you find it useful. Starring is optional and is not required to claim an issue.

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
