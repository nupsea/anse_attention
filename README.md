# anse_attention

Personal project on AI Engineering learning. See `WATCHLIST_AND_READING.md` for the full curriculum.

## Setup

Env is managed by [uv](https://docs.astral.sh/uv/). Python 3.12.

```sh
uv sync                 # install/refresh dependencies
uv run jupyter lab      # launch JupyterLab
uv run python <file>    # run a script in the env
uv add <package>        # add a new dependency
```

System dependency: `graphviz` (for micrograd computation graphs) — `brew install graphviz`.

## Layout

- `phase0/` — Karpathy NN: Zero to Hero (micrograd, makemore) + CS336 L1-2
  - `notebooks/` — Jupyter notebooks
  - `src/` — reusable Python modules
