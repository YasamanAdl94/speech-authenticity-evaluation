# Contributing

Issues and focused pull requests are welcome.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
ruff check .
```

Please include tests for metric, score-orientation, input-validation, or channel
processing changes. Do not contribute licensed datasets, private recordings,
model weights without redistribution permission, or confidential code.

