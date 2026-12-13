**Question:**

How do I fix `uv sync` failing with "Failed to parse `uv.lock`" in the Module 10 workshop's `service/` folder?

Running `uv sync` in `10-kubernetes/workshop/service/`, or `docker build` with the workshop Dockerfile, stops with:

```
error: Failed to parse `uv.lock`
  cause: Dependency `idna` has no matching package entry in the lockfile
```

**Answer:**

In this folder, `uv.lock` is missing the entry for `idna`, which `anyio` depends on, so uv stops before installing anything. Regenerating the lockfile from `pyproject.toml` fixes it:

```bash
cd 10-kubernetes/workshop/service
rm uv.lock
uv lock
```

Then run `uv sync` again. If you build the Docker image, keep the new `uv.lock` next to the Dockerfile, because the Dockerfile runs `uv sync --locked`.