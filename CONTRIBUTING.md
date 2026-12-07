# Contributing

1. `make setup` creates `.venv` and installs everything; run `pre-commit install` once.
2. Work on a branch; `make lint` and `make test` must pass (CI also runs them on Ubuntu and Windows, Python 3.12 and 3.13).
3. Tunable values belong in `params.yaml` (DVC tracks them), not in code. Fast CI settings live in `params.ci.yaml`.
4. After changing `src/`, `params.yaml` or the data, run `dvc repro`, check `dvc metrics diff`, then commit `dvc.lock` and `dvc push`.
5. If reported numbers change, regenerate the evidence (`make report`) and update the LaTeX report.
6. Never put failure-mode columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) into the feature list; `features.py` is the single contract for training and serving.
