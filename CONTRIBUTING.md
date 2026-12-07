# Contributing to AOLAB

Contributions that improve security, installation, data integrity and workflow reliability are especially welcome.

- Use synthetic data, fixture transports and a disposable workspace. Keep credentials, local state, proprietary code and external datasets out of patches.
- Unit tests must not need network access or provider credentials.
- Keep the public API, SDK, evidence and report contracts backward compatible. Existing report digests must keep verifying.

Set up a Python 3.12 or newer virtual environment, then run:

```bash
python -m pip install -e '.[dev]'
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m mypy src
git diff --check
```

For changes to dashboard workflows, also run the Chromium acceptance test, `node tests/browser/control_center.mjs`, in the relevant mode. In a pull request, list the commands you ran, their results and anything you could not verify.

Report security issues privately, as described in [SECURITY.md](SECURITY.md).
