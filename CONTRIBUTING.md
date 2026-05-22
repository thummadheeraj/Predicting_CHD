# Contributing

Thanks for your interest. Small, focused pull requests are easiest to review.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
pre-commit install
```

## Workflow

1. Fork and branch off `main` (`feat/<name>`, `fix/<name>`, `docs/<name>`).
2. Make your change. Add or update tests when behavior changes.
3. Run checks locally:
   ```bash
   make lint
   make test
   ```
4. Commit using Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`).
5. Open a pull request and link the related issue.

## Code style

- Formatter: `black` (line length 100)
- Linter: `ruff`
- Type hints on public functions
- Use `logging` rather than `print`

`pre-commit` enforces formatting and lint on commit.

## Tests

```bash
pytest -q
```

UI is not covered by automated tests. Focus tests on preprocessing, training,
and prediction logic.

## Security issues

Please use the process described in `SECURITY.md` rather than opening a public issue.
