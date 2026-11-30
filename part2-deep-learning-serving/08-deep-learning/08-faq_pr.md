**Question**
How do I fix `uv add tensorflow` failing with "No solution found when resolving dependencies ... all versions of tensorflow have no wheels with a matching Python version tag (e.g., `cp314`)"?

**Answer**
Change `requires-python` in `pyproject.toml` to a Python range TensorFlow supports, then re-sync.

**Cause:** `uv init` often sets `requires-python = ">=3.14"` (it uses the newest Python it finds). uv resolves dependencies for every Python version and platform your project allows, not just the one you are running. TensorFlow 2.21.0 only has wheels for Python 3.10–3.13, so resolution fails even if your interpreter is 3.12. The `win32` in the error is just one of the platforms uv checks, not your machine (this also happens in WSL or Linux).

**Fix:**

1. Edit `pyproject.toml`:

```toml
requires-python = ">=3.12,<3.13"
```

2. (Optional) Pin the interpreter. This only works after step 1; before it, uv says `3.12` is incompatible with `>=3.14`:

```bash
uv python pin 3.12
```

3. Recreate the environment and add TensorFlow:

```bash
uv sync
uv add tensorflow
```

4. Check it:

```bash
uv run python -c "import tensorflow as tf; print(tf.__version__)"
```

**Gotchas:**

- Don't write `requires-python = "==3.12"`. It means exactly 3.12.0, so uv rejects 3.12.x interpreters with "incompatible with the project's Python requirement". Use `">=3.12,<3.13"` or `"==3.12.*"`.
- Don't use `--frozen` to force it. It skips locking, so `uv.lock` won't match your dependencies.
- For a new project, start with the right version: `uv init --python 3.12`.
- If you use Jupyter, select the kernel that uses this project's `.venv`. `uv sync` recreates `.venv` when the Python version changes.

See also: https://docs.astral.sh/uv/concepts/python-versions/ and https://www.tensorflow.org/install/pip