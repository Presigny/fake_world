# FakeWorld

Synthetic spatial point sets: a Soneira-Peebles (SP) fractal plus a uniform random
background, calibrated on the two-point correlation function (2PCF) of real datasets.
This file describes the calibration chain of 2026 (`src/`, `scripts/`) and the notebooks
of `notebooks/emile_2026/` that use it. The earlier scripts and notebooks of the
repository are unchanged.

The chain follows three choices made in November 2026:

1. **Border.** The SP is drawn with `sp_helpers.soneira_peebles_nd` (`dim=2` on maps,
   `dim=3` for the fly). A child that falls outside the territory is drawn again around
   its parent, so the tree keeps its η^L points.
2. **Amplitude.** The amplitude ratio is estimated in log,
   log a = ⟨log ξ_data − log ξ_SP⟩ over the fit window.
3. **2PCF.** A single chain everywhere, `PCF_with_variance` of
   `methods_two_point_correlation.py` (metres, 20 logarithmic bins, k = 3 realisations,
   weighted fit), with a minimum-pairs criterion on the small-r bins
   (min(DD, RR) ≥ 100).

## `notebooks/emile_2026/`

The numbering is the one of the `emile-paper-2026` branch: notebooks 01 to 03, on
population metadata, are not part of this version. Each notebook starts with its
question, its data, its outputs and the section of the paper it supports.

| Notebook | What it does |
|---|---|
| `calibration/*.ipynb` | One notebook per dataset (Belgian and Austrian cities, French municipalities, RTE and ENEDIS substations, railway stations, roads, German and Swiss stops): runs the functions of `calibration.py` step by step and explains each choice. Gives the rows of Table 1 (`out/00_dataset_calibration.csv`) |
| `05_fly_2pcf.ipynb` | 2PCF of the 238 909 neuron nuclei of the fruit fly (FlyWire), first 3D system. Lists the changes the 2D code needs in 3D |
| `05bis_fly_sp3d.ipynb` | 3D SP mixture calibrated on the fly 2PCF of notebook 05, and what it misses |
| `06_powergrid_sp_joule.ipynb` | Replaces the 11 city centres of the transmission grid growth model by the SP mixture and compares the Joule losses with the RTE grid |
| `07_model_comparison.ipynb` | Compares the SP mixture with a Poisson process and three point processes inferred by SVI (LGCP, Hawkes, Cox-Hawkes) on the nine datasets: Jensen-Shannon divergence of the 2PCF, nearest-neighbour distances, ranking against N (Table 2) |
| `08_benchmark_complexity.ipynb` | Computational cost of each model against the number of nodes N |
| `09_bstpp_inference.ipynb` | Fits the LGCP, Hawkes and Cox-Hawkes models with BSTPP on each dataset (needed by notebook 07 and `compute_all.py`) |
| `10_gamma_consistency.ipynb` | Stability of γ with the single 2PCF chain: complete dataset against comparison extract, effect of the minimum-pairs criterion, spread over realisations of the mixture |
| `11_calibration_fits.ipynb` | Least squares against maximum likelihood for γ, and dependence of the amplitude ratio on the SP draw (former ratio ρ against log a) |

Run order: the calibration (notebooks of `calibration/` or `scripts/calibrate_all.py`),
then notebook 09, `scripts/compute_all.py`, and notebooks 07 and 10. The other
notebooks run on their own.

## `src/`

| File | What it does |
|---|---|
| `sp_helpers.py` | SP generator in any dimension (`soneira_peebles_nd`), 2PCF fit window (minimum-pairs criterion), power-law fit, amplitude ratio estimated in log, number of background points |
| `calibration.py` | Calibration of one dataset: territory, data 2PCF and exponent γ, branching factor η (k-means silhouette), threshold m* (cross-2PCF between the largest nodes and the others), SP fractal, uniform background |
| `synthesis_utils.py` | Table of datasets and calibrated parameters (`DATASETS`), 2PCF with the single chain, SP + random mixture, competing models (Poisson, LGCP, Hawkes, Cox-Hawkes), Jensen-Shannon divergence, nearest-neighbour distances |
| `powerlaw_fits.py` | Compares four estimators of γ on the same pair counts |
| `powergrid_sp.py` | Grows a power grid on the node positions of the SP mixture and computes its Joule losses with a DC load flow |

`methods_two_point_correlation.py`, already in the repository, can now return the pair
counts (`return_counts=True`) and has a bootstrap version for large point sets and a
3D version. Its existing calls are unchanged.

## `scripts/`

| File | What it does |
|---|---|
| `calibrate_all.py` | Runs `calibration.py` on every dataset whose files are present and writes `out/00_dataset_calibration.csv` |
| `compute_all.py` | Precomputes the model comparison read by notebook `07_model_comparison` into `out/synthesis_cache/`. The BSTPP models must first be fitted with notebook `09_bstpp_inference` |

```bash
pip install -r requirements.txt
python scripts/calibrate_all.py --only "Belgium Cities"
```

## Data

Only the Belgian dataset (`data/cities/`, `data/map/`) is in the repository. The other
datasets are expected under `data/`, at the paths listed in `DATASETS`
(`src/synthesis_utils.py`), and `calibrate_all.py` skips those that are missing.
`powergrid_sp.py` needs a copy of the TransmissionGrowthModel repository in `data/tgm`.
