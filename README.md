# Baseball challenge thresholds: code for two preprints

This repository holds the replication code for two papers on how baseball teams should, and do, use rationed challenges.

| Folder | Paper | Preprint |
|---|---|---|
| [`printable-threshold-cards/`](printable-threshold-cards/) | Kuo, T.-Y. (2026). *Printable threshold cards for rationed challenges: closed-form rules and calibration in baseball replay review.* | [10.5281/zenodo.24706692](https://doi.org/10.5281/zenodo.24706692) |
| [`abs-inning-gradient/`](abs-inning-gradient/) | Kuo, T.-Y. (2026). *Clearer Misses or Lower Bars? Decomposing the Inning Gradient in MLB's 2026 Ball–Strike Challenges.* | [10.5281/zenodo.24706749](https://doi.org/10.5281/zenodo.24706749) |

**Code DOI** (all versions): [10.5281/zenodo.24710632](https://doi.org/10.5281/zenodo.24710632).

Each folder has its own README with the input files, environment, commands and the mapping from outputs to reported numbers. Both papers are under peer review. The DOIs above always resolve to the latest version of each preprint; version 1 is the one submitted for review.

## Data

No third-party data are redistributed here. Readers download the inputs themselves from the original sources listed in each README:

- **Rebas Open Data** (CPBL play-by-play): https://github.com/rebas-tw/rebas.tw-open-data. Contains information from Rebas Open Data, which is made available under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/).
- **WhartonSABI ABS repository** (MLB 2026 automated ball–strike pitch ledger, game metadata and run values; MIT license, derived from MLB data): https://github.com/WhartonSABI/abs
- **Retrosheet** event files. The information used here was obtained free of charge from and is copyrighted by Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".

Some analyses in the first paper have no executable entry point here: the CPBL replay-review results use the league's official play-by-play text, and a cross-league check uses CPBL pitch-tracking coordinates, neither of which may be redistributed; a few secondary checks are documented but not scripted (see `printable-threshold-cards/README.md`).

`abs-inning-gradient/reference/` holds the reference outputs (aggregate numbers only) that `compare.py` checks a run against. `printable-threshold-cards/context_parameters.csv` holds fitted model parameters (aggregate numbers only) that the first paper's Step 2 reads as an input.

## License

Code, model outputs and parameter files in this repository: MIT License (see `LICENSE`). The preprints themselves are on Zenodo under CC BY 4.0.

## Citation

See `CITATION.cff`, or cite the preprints by their DOIs above.
