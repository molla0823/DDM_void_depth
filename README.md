# Damage detection, localization and depth estimation in 3D-printed PLA plates

Machine learning with physics-based Lamb wave features. Final project of Data-Driven Modeling (EECE 798K / MECH 798M), American University of Beirut, Fall 2026.

A hidden void inside a 6 mm PLA plate is found from the out-of-plane displacement recorded along one line on the top face: is there a void, where is it along the plate, and how deep is it. Depth is hard because the plate is symmetric through its thickness: a void at depth d and one at 6 − d scatter the waves almost alike (the mirror problem).

## Method

1. Residual: each run minus the mean of the healthy runs.
2. Mode split: the 2D FFT of the residual is split along the Rayleigh–Lamb curves into five parts (A0 and S0, forward and backward, and the local vibration off both curves).
3. PF-12: 11 physical features (change, drop, delay, echo, local vibration) plus the void position from the echo travel time; a random forest per task.
4. Compared on the same folds with POD + random forest and with a CNN (raw residual or the five parts as channels).
5. Validation: leave one position out (16 folds), then one blind test on 6 hidden runs.

## Results

Leave one position out (50 voids, 6 healthy plates):

| Model | Detection | Position error | Depth accuracy | Depth error | Mirror errors |
|---|---|---|---|---|---|
| Naive baseline | 0.89 | 37.5 mm | 0.20 | 1.20 mm | – |
| PF-12 + random forest | 1.00 | 2.2 mm | 1.00 | 0.11 mm | 0 |
| POD + random forest | 0.96 | 23.2 mm | 0.52 | 1.35 mm | 16 |
| CNN, five parts | 0.95 | 41.2 mm | 0.76 | 0.55 mm | 5 |
| CNN, raw residual | 0.95 | 63.6 mm | 0.76 | 0.58 mm | 5 |

Blind test (4 voids, 2 healthy plates), mean error over the four voids: PF-12 3.2 mm and 0.17 mm; POD 11.9 mm and 1.81 mm; CNN five parts 26.9 mm and 0.66 mm.

## Data

The simulation data is too large for the repository, so it is attached to the release: https://github.com/molla0823/DDM_void_depth/releases/tag/v1.0

Download `data.zip` and unzip it next to the notebook, so the CSVs end up in:

```
data/Training_eta002/   56 COMSOL runs: D##_x<position>_d<depth>.csv (50 voids), H##_healthy.csv (6 healthy)
data/hidden_test_2/     6 blind runs, hidden_test_01 ... 06
```

Each run is a COMSOL 6.3 export of the y-displacement (mm) at 171 points (x = 75–245 mm, 1 mm apart) just below the top face, at 801 times (0–400 µs). Plate: PLA, 200 mm long, 6 mm thick, 60 kHz five-cycle burst; void 15 mm long and 0.5 mm thick; E and ρ vary by ±3% in every run.

## Folder

```
DDM_final_project.ipynb   the whole study, top to bottom
figures/                  figures saved by the notebook
results/                  cross-validation predictions of every model (CSV)
```

## Run

```
pip install -r requirements.txt
jupyter notebook DDM_final_project.ipynb
```

Run all cells in order. Sections 8, 8c and 9 train CNNs and take the longest; everything else uses random forests and POD.
