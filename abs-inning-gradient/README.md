# Replication package: Clearer Misses or Lower Bars? Decomposing the Inning Gradient in MLB's 2026 Ball–Strike Challenges

Kuo, T.-Y. (2026). Preprint: [10.5281/zenodo.24706749](https://doi.org/10.5281/zenodo.24706749). Code license: MIT (see `../LICENSE`).

This package reproduces the paper's reported estimates, tables and figure from public input files. All commands below are run from this folder (`cd abs-inning-gradient`).

## 1. Input files (not included; download them yourself)

| Put here | What | Download |
|---|---|---|
| `data/whartonsabi-abs/data/analysis/pitch_ledger.parquet` | 2026 regular-season called-pitch ledger (MIT license; derived from MLB data) | https://raw.githubusercontent.com/WhartonSABI/abs/d05eeac4637a3d570c47c2f0395081186c6b58c7/data/analysis/pitch_ledger.parquet |
| `data/whartonsabi-abs/results/state_values.csv` | Run value of a challenge by game state (MIT license) | https://raw.githubusercontent.com/WhartonSABI/abs/d05eeac4637a3d570c47c2f0395081186c6b58c7/results/state_values.csv |
| `data/retrosheet_events/2023/` | Retrosheet 2023 regular-season event files | https://www.retrosheet.org/events/2023eve.zip |
| `data/retrosheet_events/2024/` | Retrosheet 2024 regular-season event files | https://www.retrosheet.org/events/2024eve.zip |
| `data/retrosheet_events/2025/` | Retrosheet 2025 regular-season event files | https://www.retrosheet.org/events/2025eve.zip |

- The WhartonSABI files are from the repository https://github.com/WhartonSABI/abs; the links above point to commit `d05eeac4637a3d570c47c2f0395081186c6b58c7` (29 October 2026), the version used for the paper. Create the folders first (for example `mkdir -p data/whartonsabi-abs/data/analysis data/whartonsabi-abs/results data/retrosheet_events/2023 data/retrosheet_events/2024 data/retrosheet_events/2025`).
- Unzip each Retrosheet zip directly into its season folder, with no extra folder level: each folder then holds 61 files (15 `.EVA`, 15 `.EVN`, 30 `.ROS` and `TEAM<year>`). The zip files themselves can go anywhere, for example `data/retrosheet_zips/`. The zips used for the paper were 2,532,820, 2,674,738 and 2,527,926 bytes (2023, 2024, 2025); Retrosheet occasionally revises its files.
- The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".
- The ledger contains player names; the scripts do not read them, and no output contains them.

## 2. Environment

Python 3.10 or 3.11 (the pinned packages have no wheels for Python 3.12 or later) with the packages in `requirements.txt`, installed in a virtual environment. A virtual environment is required: `run_all.py` starts each step in Python's isolated mode (`-I`), which ignores packages installed with `pip install --user`.

Windows:

```
py -3.10 -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python check_data.py
```

macOS or Linux:

```
python3.10 -m venv venv
venv/bin/python -m pip install -r requirements.txt
venv/bin/python check_data.py
```

`check_data.py` checks the Python packages and the inputs: the two WhartonSABI files against the SHA-256 hashes of the versions used for the paper (`DIFFERS` means a different version, and results may differ slightly), and the Retrosheet folders by file count. Run every command below with the same Python (`venv\Scripts\python` or `venv/bin/python`). `requirements-lock.txt` lists every package, including indirect ones, of an environment that reproduced the results on a second computer.

Each step uses less than 1 GB of memory (peak about 0.8 GB). A full run took about 2 hours on a desktop computer and 2 hours 47 minutes on a 2018 laptop (Intel i7-8750H), up to an hour of it in the bootstrap of the signal-detection model; a quick run (below) takes about 5 minutes.

## 3. Run

```
python run_all.py            # full run, 2,000 bootstrap replicates (as in the paper)
python run_all.py --boot 20  # quick check, about 5 minutes
python compare.py            # compare your outputs with reference/
```

On a computer with less than 8 GB of free memory, add `--min-free 3 --stop-free 1.5` to `run_all.py` (see the memory guard below); otherwise a step waits silently for up to 30 minutes before stopping.

- `run_all.py --list` lists the steps. A finished step is skipped when you rerun. `--only STEP` reruns one step; `--from STEP` starts the list at that step but still skips steps already finished, so delete `work/_done/<step>` for any step you want to rerun. If you change `--boot`, delete `work/` first.
- Every output goes to `work/p3_abs/`. Progress is printed and written to `work/run_all.log`; per-step time and peak memory are in `work/run_all_status.json`.
- Memory guard: a step starts only with at least 8 GB of free memory (it waits up to 30 minutes, then stops) and is stopped if free memory falls below 6 GB. On a computer with less memory, lower both, for example `--min-free 3 --stop-free 1.5`.
- Bootstrap replicate r uses the seed (20261127, r) whatever the number of replicates, so a quick run with `--boot 20` reproduces reference replicates 0–19 (the replicates of the signal-detection model are not saved, so for that model, and for `dfl.json` and `s1/delta.json`, a quick run checks the point estimates only). `compare.py` checks point estimates, the run-expectancy table and the figure data in full, every replicate present in both runs, and, when your run used 2,000 replicates, the bootstrap summaries and intervals.
- Tolerance: two values agree if they differ by at most 1e-9 times the larger of 1 and their absolute values. The signal-detection model (`sdt.json`) is fitted by an iterative optimizer on a flat likelihood; its estimates agree across computers to about 1e-7, and `compare.py` uses 1e-4 for that file. Its `nonconverged` count (replicates where the optimizer stopped at the limit of floating-point precision, with estimates that agree to about 1e-7) differs between computers (3 and 9 on the reference computer, 1 and 2 on a second one), so `compare.py` prints it for information and does not compare it. All reported digits are unaffected.

## 4. Where each reported number comes from

| Paper | Output |
|---|---|
| Sample sizes, Section 2 | `main/point.json` (`n_rows`, `n_games`, `n_challenges`, `ov_mismatch_challenged`) |
| Overturn rates by inning group, Section 2.3 | `main/point.json` (`O_obs`) |
| Table 1, Section 4.1 | `main/boot_summary.json`; two-part version `two_factor_*`; lost support `main/point.json` (`lost_support`) |
| Table 2 and its note, Section 4.2 | `main_offense/`, `main_defense/`, `main_left1/`, `main_left2/` `boot_summary.json` (`resid` for the note) |
| Robustness shares, Section 4.3 | `<variant>/point.json` for `boundary`, `isov`, `knots05`, `core`, `extra`, `ig79`, `asg_pre`, `asg_post`, `stdpen` |
| Reweighting, Section 4.3 | `dfl.json` |
| Value proxy, Section 4.4 | `s1/boot_summary.json`, `s1/delta.json`; run-expectancy table `re288.csv` |
| Signal-detection model, Section 4.4 | `sdt.json` |
| Figure 1 | `figures/fig1_propensity.png`, data `figures/fig1_data.csv` |
| Synthetic checks of the decomposition | `work/_done/synthetic_test.out` |

## 5. Scripts

- `scripts/p3_abs/p3_lib.py`: sample, design, penalized logit, decomposition.
- `scripts/p3_abs/p3_estimate.py`: point estimates, bootstrap and summaries for the main analysis, subgroups and robustness variants.
- `scripts/p3_abs/p3_re288.py`: run-expectancy table from Retrosheet 2023–2025, using `scripts/wp1_parser/retro.py`.
- `scripts/p3_abs/p3_s1_delta.py`: reduction of the propensity part when the value proxy is added (replicates paired).
- `scripts/p3_abs/p3_dfl.py`: reweighting.
- `scripts/p3_abs/diag_sdt_converge.py`, `diag_sdt_boot.py`: checks that the signal-detection fits reach the same optimum from several starts, and that bootstrap replicates flagged as not converged are at an optimum (not run by `run_all.py`).
- `scripts/p3_abs/p3_sdt.py`: signal-detection model.
- `scripts/p3_abs/fig1_propensity.py`: Figure 1.
- `scripts/p3_abs/test_synthetic.py`: checks with simulated challenges.

The scripts are the ones used for the paper. Only absolute paths, user-specific library paths and one docstring were changed when the package was built, plus a scheduling wait loop removed from `p3_sdt.py`. In the public version, `p3_estimate.py` takes its memory thresholds from `run_all.py` (`--min-free`, `--stop-free`) instead of fixed values, `p3_re288.py` creates its output folder, and internal project labels in comments and docstrings were replaced by plain descriptions. None of these changes affects any result.
