# Football Tracking Interpolation

Estimate the positions of off-camera players in StatsBomb 360 data.

StatsBomb 360 freeze frames only contain the players visible on the broadcast. This package
tracks players between frames using pre-fitted ARMAX models for their x and y coordinates,
and adds an estimated position for everyone who is off camera.

## Install

Python 3.11 or newer. From the repository root:

```bash
pip install -e .          # package only
pip install -e ".[dev]"   # plus tests, linting and notebook tools
```

## Usage

### Data layout

```
open-data/data/
    three-sixty/<match_id>.json   # 360 freeze frames
    events/<match_id>.json        # event data for the same match
```

To get StatsBomb's open data in this layout, run the following from the repository root. The
repository is large, so it can take a long time.

```bash
git clone https://github.com/statsbomb/open-data
```

Each processed match is written to `Outputs/<match_id>.json`, in the 360 format with a
`visible` flag on every player. Matches that already have an output file are skipped.

### Notebook

Open `Football_Tracking_Interpolation.ipynb` from the repository root. It processes the
bundled test match; set `DATA_DIR = "open-data/data"` to process your own data.

### Command line

```bash
python -m football_tracking_interpolation process --data-dir open-data/data --output-dir Outputs
```

### Python

```python
from football_tracking_interpolation import load_models, process_directory

process_directory("open-data/data", "Outputs", load_models())
```

## Caveats

We believe that the model gives good-quality outputs, and should be useful for, for example,
examining team shape in different phases of play. However **all the outputs are estimates**
and should not be treated as exact measurements of player positions. In particular:

- Off-camera movements are difficult to predict, so this data is not a reliable source for,
  for example, categorising runs that are not captured on screen.
- Predictions are less accurate for players who spend a lot of time off camera. This is
  particularly true for goalkeepers.

## Reproducing the evaluation

The accuracy figures come from
[Metrica Sports sample data](https://github.com/metrica-sports/sample-data), game 1, with a
simulated camera that only sees players near the ball. Download
`Sample_Game_1_RawTrackingData_Home_Team.csv` and
`Sample_Game_1_RawTrackingData_Away_Team.csv`, then run both halves:

```bash
for half in 1 2; do
  python -m football_tracking_interpolation evaluate \
    --home Sample_Game_1_RawTrackingData_Home_Team.csv \
    --away Sample_Game_1_RawTrackingData_Away_Team.csv \
    --half $half --output-dir Outputs/errors
done
```

This saves squared-error arrays, which `football_tracking_interpolation.analysis` loads and
plots. The arrays for the default settings are stored in `results/errors/`.
`results/figures/` holds example frames at the 25th, 50th, 75th and 95th percentiles of error.

## Known quirks

The package deliberately reproduces the original code's behaviour, including these oddities.
Changing any of them would change the results.

- **First frame.** The average position used to set up a team ignores the last detected
  player, and unseen players are placed using that player's index. In the Metrica evaluation,
  the last detected player's slot is overwritten with a placeholder but still marked visible.
- **Ball timing.** For StatsBomb data the ball path has one point per second of play, but the
  prediction step looks it up by frame number.
- **Ball smoothing.** The Gaussian filter runs across the x/y axis as well as along time, so
  the smoothed ball x and y coordinates are partly blended together.
- **Extra time.** Match time assumes every period starts 45 minutes after the previous one.
  The second half of extra time therefore gets negative times, an empty ball path and no model
  forecasts: players are matched against their last known position instead.
- **Loading Metrica data.** The first loaded row is all zeros and the last row of each half
  is lost. The half filter also depends on how `pandas.read_csv` infers column types: the
  first 16,381 rows of sample game 1 (about 11 minutes of the first half) have text period
  labels, are not filtered out, and are included in the published second-half errors.
- **Static benchmark.** The "out-of-phase" static errors (`*_O_static.npy`) are actually
  calculated in phase.

## Repository layout

```
Football_Tracking_Interpolation.ipynb   short walkthrough
src/football_tracking_interpolation/    the package
tests/                                  tests, sample data and the original code (tests/legacy)
scripts/export_params.py                refit the pickled models and export their parameters
models/                                 the original pickled ARMAX models
results/                                saved errors and example figures
```

## Development

```bash
ruff check .
ruff format --check .
pytest -m "not slow"
pytest -m slow
```

The numerical results are tested against a frozen copy of the original code in
`tests/legacy/`. CI runs the linting, the tests and the notebook.

The package loads model parameters from `data/arma_params.json`, not from the pickles.
To regenerate that file, run `python scripts/export_params.py` with the `dev` extra installed.
