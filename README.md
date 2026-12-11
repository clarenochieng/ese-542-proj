# Does global pretraining help map maize in Kenya?

Course project on CropHarvest (Tseng et al. 2021): does adding the global labelled
satellite data to the Kenyan data raise test AUC for Kenyan maize, and does the
gain shrink as the Kenyan training set grows?

## What is in this repository

| Path | Contents |
|---|---|
| `paper_neurips/` | The paper (`main.tex`, `refs.bib`, the official `neurips_2025.sty`, `build.sh`); `make_assets.py` writes the figures from `results/tables/` |
| `results/tables/` | Aggregated results behind every number and figure in the paper (see provenance below) |
| `scripts/loco_course_baseline.py` | Re-runs the leave-one-country-out protocol with the course baseline (class-balanced logistic regression) on the CropHarvest release 14 files; writes `results/tables/loco_course_baseline.csv` |
| `notebooks/baseline.ipynb` | Colab notebook (about 15 minutes) reproducing the logistic-regression baseline with spatially grouped CV and polygon bootstraps; `make_baseline_notebook.py` regenerates it |
| `notebooks/baseline.txt` | The baseline-checkpoint write-up in the course template |

Build the paper with `python3 paper_neurips/make_assets.py && paper_neurips/build.sh`
(needs TeX Live: `apt-get install texlive-latex-extra texlive-fonts-recommended texlive-bibtex-extra`).
The paper uses the official NeurIPS 2025 style file with the `final` option.
`paper.pdf` at the repository root is the submission file, a copy of `paper_neurips/main.pdf`.

The leave-one-country-out course baseline is re-run with

    python3 scripts/loco_course_baseline.py <data dir> results/tables/loco_course_baseline.csv <country shapefile dir>

where `<data dir>` holds `labels.geojson` and the extracted `features/` directory of the
Zenodo release, and the shapefile directory is `cropharvest/country_shapefile` from the
`cropharvest` package. It takes about 40 minutes on four CPU cores
(needs `scikit-learn`, `pandas`, `h5py`, `shapely`, `pyshp`).

## Provenance of the tables

The experiments (the proposal's model matrix, the transfer study across the three
CropHarvest benchmarks, the leave-one-country-out study, the pretraining-seed and
variance experiments, the metric repairs, and the post-feedback checkpoint with
polygon bootstraps) were run in cloud sessions in October and November 2026. The
session container was recycled on 1 December 2026 and the repository had no remote,
so the per-run outputs and the experiment scripts of those sessions were lost. The
aggregated tables in `results/tables/` were transcribed from the run logs and reports
of those sessions and are the paper's source of truth. The baseline notebook
reproduces the logistic-regression rows of Table 1 from scratch, and
`results/tables/loco_course_baseline.csv` was produced on 9 December 2026 by
`scripts/loco_course_baseline.py` (per country, seed and local-set size).

**Push this repository to a remote before doing more work in a cloud session.**

## Data

CropHarvest, https://github.com/nasaharvest/cropharvest, Zenodo record 10251170
(labels, features and test features; about 1 GB). Licence CC BY-SA 4.0; derived
figures are shared under the same licence.
