# Repository Guidelines

## Project Structure & Module Organization

`legged_gym/legged_gym/` contains the Isaac Gym environments, task configurations, motion libraries, utilities, and `scripts/train.py` and `scripts/play.py`. G1 task implementations live in `envs/g1/`; register new tasks in `envs/__init__.py`. `rsl_rl/rsl_rl/` contains the PPO algorithm, runner, models, and rollout storage. Simulation assets, motion datasets, YAML configs, and pretrained checkpoints are under `legged_gym/resources/`. The root `README.md` is the source for setup and task usage. There is currently no dedicated test directory.

## Build, Test, and Development Commands

Use Python 3.8, the CUDA 11.8 PyTorch build, and NVIDIA Isaac Gym Preview 4 as described in `README.md`. From the repository root, install the local packages with `pip install -e ./rsl_rl` and `pip install -e ./legged_gym`, then run `pip install -r requirements.txt`. Run simulation commands from `legged_gym/`, where documented checkpoint paths are relative:

```bash
python legged_gym/scripts/play.py --task standup --resume_path resources/ckpt/standup.pt
python legged_gym/scripts/play.py --task standup --play_dataset
python legged_gym/scripts/train.py --task standup --headless
```

Training requires an Isaac Gym compatible NVIDIA GPU. Avoid starting a full training run as a quick validation; it can take many iterations.

## Coding Style & Naming Conventions

Follow surrounding Python style: four-space indentation, `snake_case` for functions and modules, and `CamelCase` for classes. Keep task files paired as `<task>.py` and `<task>_config.py`, and update the task registry when adding a task. No formatter or linter is configured; keep changes focused and preserve existing license headers.

## Testing Guidelines

There is no automated test framework or coverage target in this repository. For Python edits, run `python -m compileall -q legged_gym/legged_gym rsl_rl/rsl_rl` from the root. For behavior changes, also run the affected task with `play.py` or a short training smoke check when GPU and Isaac Gym are available. Report the task, command, and any environment limitation in the PR.

## Commit & Pull Request Guidelines

Recent commits use short, imperative subjects such as `update standup task`; keep subjects specific to the task or asset changed. PRs should summarize the behavior or config change, list validation commands and results, and link a related issue when one exists. Include a screenshot or short clip for visual simulation changes. Keep generated `logs/`, `runs/`, and `wandb/` output out of commits; include changed checkpoints or datasets only when necessary and explain their provenance.
