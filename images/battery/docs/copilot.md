

# Development Boundaries and Best Practices

Adhere strictly to these boundaries during development.
1. Scripting vs. Shell
Do: Use simple terminal commands (ls, git status, pip install, cat) for quick checks.

Do Not: Run complex, multi-line shell logic or ad-hoc debugging chains in the terminal.

Rule: If a terminal command requires logic (loops, conditionals, parsed output), write it as a clean Python script.

Retention: Always save these scripts in the .agent/scripts/ folder so they are preserved, rather than leaving them in terminal history.

2. Mandatory Data & Code Evaluations
Do: Write an evaluation script that outputs a clean Markdown (.md) report when:
Evaluating new or external data sources.

Conducting formal code reviews or architectural audits of existing code.

Do Not: Generate reports for routine code edits, minor refactors, or test runs.

3. Chore Automation (typer CLI)
Do: Consolidate any maintenance or development task run more than 3 times into a local, unified command-line tool using typer.

Do Not: Over-engineer the CLI. Keep helper utilities lightweight, dependency-light, and strictly functional.


# Testing and Validation 

Your goal is to maintain and extend a single, cohesive test suite. Do not treat changes in isolation; ensure the entire codebase remains verified, backwards-compatible, and stable.

1. Test Range Constraints (Rule of 5 and 3)

1 to 5 Core Functional Cases (Happy Paths):
Do: Review existing tests first. Integrate your changes into existing test cases if the feature is already covered.

Do: Ensure the core successful execution paths of the feature are covered by a tight set of 1 to 5 high-level functional tests (updating existing ones is preferred over creating new ones).

1 to 3 Major Failure Cases (Edge Cases):
Do: Ensure the test suite validates 1 to 3 critical failure paths (e.g., empty inputs, invalid formats, or timeouts) to verify robust error handling.

2. Execution & Sign-Off
Do: Write standard pytest unit/integration tests in the tests/ directory.

Do Not: Write new test files if the logic logically belongs inside an existing test file.

Sign-Off Rule: You must provide a single, executable 1-liner command (e.g., pytest tests/) to prove the entire suite passes after your changes.

