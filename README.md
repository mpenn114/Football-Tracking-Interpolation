# Football Tracking Interpolation

Estimate the positions of off-camera players in StatsBomb 360 data.

StatsBomb 360 freeze frames only contain the players visible on the broadcast. This package
tracks players between frames using pre-fitted ARMAX models for their x and y coordinates,
and adds an estimated position for everyone who is off camera.

## Explore a match without writing code

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mpenn114/Football-Tracking-Interpolation/blob/v2.0.0/Explore_a_Match.ipynb)

`Explore_a_Match.ipynb` lets you pick a match from StatsBomb's open data, look through it with
the off-camera players filled in, and save the positions as a spreadsheet. The button above runs
it in a browser with nothing to install (it needs a Google account).

## Install

Python 3.11 or newer. From the repository root:

```bash
pip install -e .              # package only
pip install -e ".[notebook]"  # plus what the notebooks need
pip install -e ".[dev]"       # plus tests and linting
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

`Football_Tracking_Interpolation.ipynb` processes a directory of matches. It uses the bundled
test match by default; set `DATA_DIR = "open-data/data"` to process your own data.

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
- Estimates occasionally fall slightly outside the pitch.
- Predictions are less accurate for players who spend a lot of time off camera. This is
  particularly true for goalkeepers.

## Accuracy

On [Metrica's sample game 1](https://github.com/metrica-sports/sample-data), with a simulated
camera that sees players within 30 m of the ball, for off-camera outfielders at each one-second
step:

| | Mean error | Within 5 m | Within 10 m |
|---|---|---|---|
| Model | 7.2 m | 47% | 74% |
| Without the velocity correction | 8.9 m | 40% | 65% |
| Holding the last seen position | 16.9 m | 18% | 36% |

**Expect larger errors on StatsBomb data**, whose frames are irregular and further apart.
Hiding players more than 20 units from the ball in two matches (`scripts/statsbomb_holdout.py`)
gave a mean error of about 14, with 46% within 10. That is a harsher test than the real camera,
but closer to actual use.

To regenerate everything in `results/`, download
`Sample_Game_1_RawTrackingData_Home_Team.csv` and
`Sample_Game_1_RawTrackingData_Away_Team.csv` from
[Metrica's sample data](https://github.com/metrica-sports/sample-data), then run:

```bash
python scripts/update_results.py HOME_CSV AWAY_CSV
```

`python -m football_tracking_interpolation evaluate` scores a single half.

## Changes in version 2

Version 2 fixes bugs in the original code, so its estimates differ from version 1.

- **Metrica evaluation:** first-half frames no longer leak into the second half, the first row is
  no longer blank, and the "between steps" static benchmark is computed between steps.
- **Ball position:** x and y are no longer blended together by the smoothing, and the model now
  reads the ball at the time of each StatsBomb frame. One event recorded out of order no longer
  corrupts the ball position for the whole period.
- **Extra time:** its second half is timed correctly, so it gets model forecasts.
- **Goalkeepers:** the end each team defends is taken from the data. A wrong guess from the first
  frame could discard a goalkeeper for a whole half.
- **First frame:** every visible player is used, and unseen players are spread out evenly.
- **Penalties:** matches that go straight to a shoot-out no longer crash.

On Metrica, mean error went from 7.33 m to 7.21 m. Part of that is the removal of the leaked
rows; on the same second-half footage it went from 6.68 m to 6.62 m, and in the first half from
7.82 m to 7.77 m. In the StatsBomb test above, versions 1 and 2 are level overall (13.6 each):
fixing the out-of-order events helps, but reading the ball at the right time makes that test
slightly worse. The likely reason is that the model was trained on one-second steps, while
StatsBomb frames are irregular.

## Repository layout

```
Explore_a_Match.ipynb                   browse one match, no coding needed
Football_Tracking_Interpolation.ipynb   process a directory of matches
src/football_tracking_interpolation/    the package
tests/                                  tests, sample data and the original code (tests/legacy)
scripts/                                regenerate the results and the model parameters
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

The tests hold the original code in `tests/legacy/`, along with a list of every version 2 fix as
a small edit to it, and require the package to match the two combined exactly.

The package loads model parameters from `data/arma_params.json`, not from the pickles.
To regenerate that file, run `python scripts/export_params.py` with the `dev` extra installed.
