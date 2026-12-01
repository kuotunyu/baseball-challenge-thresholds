# Replication guide: Printable threshold cards for rationed challenges

Kuo, T.-Y. (2026). *Printable threshold cards for rationed challenges: closed-form rules and calibration in baseball replay review.* Preprint: [10.5281/zenodo.24706692](https://doi.org/10.5281/zenodo.24706692). Code license: MIT (see `../LICENSE`).

**Public version.** This guide is the one submitted with the manuscript, with these changes only: this header; the Python-version and Windows notes below; the note on `context_parameters.csv` in Step 2; and the paragraph before the label table. The three files `wp_public.py`, `abs_public.py` and `context_parameters.csv` are byte-identical to the submitted package (SHA-256 `a5dd84081f4477c92f92175fe6478392c4fb62795a411ea789f7f5c246ce895e`, `4ce14835f25b6077fdcc99e1538e9b3d6bf9fae193f948cd89c71a878276ff57` and `4c70f47b3ff37c32dfde9871d1a792d03a95bf7ce71c4c954e87a95d58d56d55`). The text keeps the submitted wording, including "we" and "the authors" for the single author, and internal script names in code comments.

**Python version and Windows.** Use Python 3.10 or 3.11; the pinned packages have no wheels for Python 3.12 or later. On Windows, `venv\Scripts\python -m pip install ...` works without activating the environment. `abs_public.py` prints Chinese labels; on a Windows system whose code page cannot encode them (for example English Windows), run it as `python -X utf8 abs_public.py ...` (or set `PYTHONUTF8=1`) when output is redirected to a file.

This package accompanies the analyses of baseball challenge thresholds. Step 1 reproduces the CPBL win-probability inputs and validation. Step 2 reproduces the main MLB automated ball-strike (ABS) card results and the three game splits in Table 3. Supplement S7, Table S7.1 describes data access for each analysis.

Keep `wp_public.py`, `abs_public.py` and `context_parameters.csv` together. The reference environment used Python 3.10.9, NumPy 1.23.5 and pandas 1.5.3. Step 2 also used SciPy 1.10.0 and pyarrow 25.0.1. We suggest a fresh virtual environment with these versions:

```sh
python -m venv venv
# activate it (Windows: venv\Scripts\activate; macOS/Linux: source venv/bin/activate)
pip install numpy==1.23.5 pandas==1.5.3 scipy==1.10.0 pyarrow==25.0.1
```

A clean rerun on another computer with Python 3.10.11 and these package versions reproduced every Step 1 and Step 2 result listed below, including all 108 integer thresholds and the three Table 3 splits; its comparison and card files were byte-identical to the authors' archived files. The commands below use paths relative to the package directory. Create the input folder first (`mkdir -p inputs/rebas`; on Windows, `mkdir inputs\rebas`), place the inputs in the indicated locations and use a separate output directory for each run. Both scripts work offline once the inputs are available.

Approximate resources in that rerun (6-core laptop, 32 GB RAM): Step 1 about 15 seconds and 0.7 GB of memory; the main Step 2 run about 2 minutes and 2.6 GB; each Table 3 split about 40 minutes alone (the three splits run in parallel finished in under an hour, using about 2.6 GB each).

## Step 1. Win probability (Sections 2.2 and 2.3, Supplement S1)

Obtain the five ZIP archives from the [Rebas Open Data releases](https://github.com/rebas-tw/rebas.tw-open-data/releases) and place them, unopened, in `inputs/rebas/`. Each archive can be downloaded directly from `https://github.com/rebas-tw/rebas.tw-open-data/releases/download/<release tag>/<archive>`. Rebas Open Data is distributed under ODC-By 1.0. For the 2025 archive, use the release tag in the table because another release has a file of the same name.

| Archive | Release tag | Bytes | SHA-256 |
|---|---|---:|---|
| CPBL-2023-G1-G150-OpenData.zip | v0.1.0-2023.0 | 3,048,594 | 65f2f063010e6e0d8d2883af41a61eec30ba808f87cb07267bff40947eaf4b0d |
| CPBL-2023-G151-G300-OpenData.zip | v0.1.0-2023.1 | 2,969,038 | 08c92c86717ddc801b434145bb29540426deff330b8209f0f41734d090937f2c |
| CPBL-2024-OpenData.zip | v0.1.0-2024 | 7,110,760 | 1711009c9d3bac68ca13b2b68f409587fdce2deea3c9fbb5ad68131fccb1d19f |
| CPBL-2025-OpenData.zip | v0.1.1-2026 | 7,054,265 | 3b3289736082076ba825a2931cdd608ba0b9289308daf11a099969d8eb7718f2 |
| CPBL-2026-OpenData.zip | v0.1.1-2026 | 7,048,765 | 5bd4de811edf9623460faf3c605866ec9ff02b1fa6fe8c69a31228a8ad0736b6 |

```sh
python wp_public.py --data inputs/rebas --out output/wp
```

The script writes the input manifest (`manifest.json`), the reconstructed pitch states (`pitch_states.csv.gz`), summary statistics (`results.json`) and the run log (`run.log`). Section 2.2 reports 1,362 non-tied regular-season games and 390,489 pitches, including extra innings. Section 2.3 evaluates 102,301 regulation situations at a 0-0 count. The leave-one-season-out Brier score is 0.156844 and the constant home-win-rate baseline is 0.249868. The calibration slope along observed game paths is 0.968075 (95% game-bootstrap interval 0.943368 to 0.992792).

## Step 2. ABS model and card comparisons (Section 5)

Use the same five Rebas archives. Readers must obtain the following two files from the WhartonSABI ABS repository; both derive from MLB data and neither is redistributed in this package (Supplement S7).

- **Pitch ledger.** Obtain `data/analysis/pitch_ledger.parquet` from the [WhartonSABI ABS repository](https://github.com/WhartonSABI/abs) and place it at `inputs/pitch_ledger.parquet` (direct link at the commit we verified: `https://github.com/WhartonSABI/abs/raw/d05eeac4637a3d570c47c2f0395081186c6b58c7/data/analysis/pitch_ledger.parquet`). The ledger is released under the MIT license and its content derives from MLB data. The reference file is 39,622,795 bytes, SHA-256 `2534cc949cf2654c9fd26e34ca0026cef6531da36ba7a40cdc4e4611f6559364`. Sections 2.2 and 5.1 use 2,425 eligible games out of 2,429 in the ledger, covering 354,722 eligible called pitches.
- **Game metadata.** Obtain `data/analysis/game_metadata.csv` from the same repository and place it at `inputs/game_metadata.csv` (direct link: `https://github.com/WhartonSABI/abs/raw/d05eeac4637a3d570c47c2f0395081186c6b58c7/data/analysis/game_metadata.csv`). The reference file is 221,850 bytes, SHA-256 `7e1c2c79d261d9e4f86ab150f92a8a3511e3c9ba3a97a1a3c8c5ad3deb8e206b`. Step 2 uses it, with the ledger, to infer which half-innings each game played, the denominator of the opportunity rates (function `halfinnings_from_ledger`).

In the authors' run the half-innings played came from MLB StatsAPI play-by-play files, one per game. The ledger-based inference reproduces them exactly for all 2,425 eligible games in innings 1–9 (42,563 half-innings), so every reported result is unchanged. One half-inning has no called pitch in the ledger and is listed explicitly in the script: the bottom of the sixth in game 824807, which was completed early because of rain. The option `--statsapi <folder>` reproduces the authors' route from those files instead; MLB Advanced Media's notice on them permits only individual, non-commercial, non-bulk use.

The included `context_parameters.csv` contains estimates fitted to the ledger. Step 2 uses its role-specific noise and attention parameters for the situational perception model in Section 5.2. Its SHA-256 is `4c70f47b3ff37c32dfde9871d1a792d03a95bf7ce71c4c954e87a95d58d56d55`. It is an input to Step 2, not a reference output; the script that fitted it on the ledger is not included, so the second value of N48 is reproduced from these parameters rather than refitted.

```sh
python abs_public.py --rebas inputs/rebas --ledger inputs/pitch_ledger.parquet --metadata inputs/game_metadata.csv --context-params context_parameters.csv --seeds 24 --out output/abs
```

Read `results.json` for the summary, `card108_int.csv` for the printable card, and `run.log` for the simulation table. The script also writes the full-season and ordered-training-half challenge-value tables. The following differences are **modeled win equivalents per team per 120 games**. Parentheses give 95% game-bootstrap intervals.

| Paper location | Quantity | Reference result |
|---|---|---|
| Section 5.2, Figure 3 and Supplement S6.2 | Integer confidence thresholds | 108 entries, 1% to 70% |
| Section 5.2 | Integer formula card minus simulated baseline players, including extra innings | +0.2855 (+0.2592 to +0.3121) |
| Section 5.2 | Above-50% rule minus simulated baseline players, including extra innings | -0.6454 (-0.6914 to -0.6016) |
| Section 5.2 | Integer formula card minus value recovered by actual players, regulation | +0.2057 (+0.1252 to +0.2899) |
| Section 5.2 | Same regulation comparison under the literature-form perception model | +0.050490 (-0.032668 to +0.135789) |
| Section 5.2 | Same regulation comparison under the situational perception model | +0.069664 (-0.016931 to +0.153974) |
| Section 5.2 | Fit challenge values and card on the earlier 1,212 games in game-identifier order, score against simulated players on the later 1,213, including extra innings | +0.266126 (+0.227288 to +0.305516) |

**Table 3 (Section 5.3).** To run the three game splits, repeat the Step 2 command with `--card-compare`, adding `--split 20261122`, `--split 31` or `--split 47` and changing the output directory for each. For example:

```sh
python abs_public.py --rebas inputs/rebas --ledger inputs/pitch_ledger.parquet --metadata inputs/game_metadata.csv --context-params context_parameters.csv --seeds 24 --card-compare --split 20261122 --out output/split1
```

Each split writes `c54_abs_compare.csv` (split 20261122) or `c54_abs_compare_split31.csv` and `c54_abs_compare_split47.csv`, the corresponding `c54_abs_cards*.csv`, and adds a `card_compare` entry to `results.json`; the search gain and the ordering violations are also printed in `run.log` (lines `search start ... end` and `cells where 'one left >= two left' fails`). In the authors' run these two log lines were saved as `c54_abs_compare*.log`, the file named in the Table 3 sources. The comparison CSV reports alternative card minus integer formula card; Table 3 uses its held-out rows (column `比賽` = `評分半`; rows `中位數卡（整數）` and `搜尋卡（整數）`; columns `比公式卡整數`, `差下界`, `差上界`). The CSV labels are in Chinese because the scripts keep the authors' internal labels. With full-season challenge values, the held-out formula card exceeds the median card by 0.101 to 0.107 and the search card by 0.017 to 0.027 across the three splits. The search gains 2.57% to 2.84% on its tuning objective and violates the one-left versus two-left ordering in 4, 1 and 5 of 54 pairs. The comparison CSV supplies the held-out search-minus-formula intervals in Table 3 and the rightmost group in Figure 4. The other three groups in Figure 4 require a separate cross-check with no public entry point. The three-split sensitivity analysis that re-estimates challenge values on each tuning half (Section 5.3) is also outside this entry point. Supplement S7 records the prior verification of all three Table 3 splits.

## Step 3. CPBL replay review (Section 4, Supplement S7)

The calibration, replay card and comparisons across rule periods require restricted CPBL official play-by-play text. This text cannot be provided. There is no executable Step 3 in this package. The separate cross-league transfer check in Section 5.1 requires CPBL pitch-tracking coordinates, which are also excluded.

## Labels in script output

`wp_public.py` reproduces the reported win-probability results exactly. `abs_public.py` differs from the scripts of the authors' original run only in the source of the half-innings played (above), which leaves every result unchanged. Internal labels of the form `Nxx` appear in the logs, the result keys or the script comments. The labels map to the paper as follows. In `results.json`, N48 appears as `N48a` and `N48b`; with `--card-compare`, the quantities N36–N39 and N61 are in the `card_compare` entry (keys `rows`, `search_gain_pct` and `monotonicity_violations`); N58–N60 have no public entry point (Step 2).

| Label | Quantity | Location in the paper |
|---|---|---|
| N07, N08 | Non-tied games (1,362) and pitches (390,489) in the win-probability sample | Section 2.2; Table S7.1 |
| N14, N15 | Ledger games (2,429; 2,425 eligible) and eligible called pitches (354,722) | Sections 2.2 and 5.1; Table S7.1 |
| N16, N17 | Leave-one-season-out Brier score and constant baseline | Section 2.3 |
| N18 | Calibration slope along observed game paths | Section 2.3 |
| N34, N35 | Integer card and 50% rule versus simulated players, including extra innings | Section 5.2 |
| N36, N37 | Median and search cards versus the integer formula card on held-out halves | Section 5.3, Table 3 |
| N38 | Improvement of the search objective on tuning games | Section 5.3, Table 3 |
| N39 | Cell pairs violating the remaining-challenge ordering in search cards | Section 5.3, Table 3 |
| N47 | Integer card versus value recovered by MLB players, regulation innings | Section 5.2 |
| N48 | The same comparison under the two alternative perception models | Section 5.2 |
| N49 | Card estimated on the earlier 1,212 games, evaluated on the later 1,213 | Section 5.2 |
| N58–N60 | Search minus formula card for the three reuse combinations of games and draws | Section 5.3, Figure 4 |
| N61 | 95% intervals of search minus formula on held-out games with evaluation draws | Section 5.3, Table 3 and Figure 4 |
| N62 | The 108-number integer card | Section 5.2, Figure 3; Supplement S6.2 |

Column names and category labels in some output CSV files are in Chinese, because the scripts were written for compatibility with the original data pipeline; they label aggregate quantities only (for example card, threshold, remaining challenges, count group, runners on base).

