"""Seeded synthetic matches in the StatsBomb 360 and Metrica tracking formats."""

import json
from pathlib import Path

import numpy as np

# (period, first minute of the period, number of freeze frames)
PERIODS = ((1, 0, 130), (2, 45, 14), (3, 90, 12), (4, 105, 12))
METRICA_FILES = {
    "home": "Sample_Game_1_RawTrackingData_Home_Team.csv",
    "away": "Sample_Game_1_RawTrackingData_Away_Team.csv",
}


def _formation(rng):
    """Home positions for 2x10 outfield players followed by the two keepers."""
    xs = np.array([25, 25, 25, 25, 50, 50, 50, 75, 75, 75], dtype=float)
    ys = np.array([10, 30, 50, 70, 15, 40, 65, 20, 40, 60], dtype=float)
    base = np.zeros((22, 2))
    base[:10] = np.c_[xs, ys]
    base[10:20] = np.c_[120 - xs, 80 - ys]
    base[20:] = [[6, 40], [114, 40]]
    base[:20] += rng.uniform(-3, 3, (20, 2))
    return base


def _world(rng, base, seconds):
    """Smoothly moving players and ball at time ``seconds``."""
    phase = rng.phase
    players = base.copy()
    players[:, 0] += 14 * np.sin(seconds / 23 + phase[:, 0]) * (np.arange(22) < 20)
    players[:, 1] += 6 * np.sin(seconds / 17 + phase[:, 1])
    players = np.clip(players, 1, [119, 79])
    ball = np.array([60 + 42 * np.sin(seconds / 29), 40 + 28 * np.sin(seconds / 13 + 1)])
    return players, ball


class _Rng:
    def __init__(self, seed):
        self.gen = np.random.default_rng(seed)
        self.phase = self.gen.uniform(0, 2 * np.pi, (22, 2))


def statsbomb_match(seed=0, periods=PERIODS):
    """Return ``(frames, events)`` for a four-period match.

    World coordinates are in team A's orientation; frames and events of team B
    are mirrored, as in the real data.
    """
    rng = _Rng(seed)
    gen = rng.gen
    base = _formation(gen)
    frames, events = [], []
    for period, first_minute, count in periods:
        elapsed = 0
        for i in range(count):
            # repeated seconds (step 0) occur regularly
            elapsed += int(gen.choice([0, 1, 2, 3], p=[0.15, 0.3, 0.35, 0.2])) if i else 0
            total = 60 * first_minute + elapsed
            players, ball = _world(rng, base, total + 400 * period)

            side = 0 if (period, i) == (1, 0) else int(gen.integers(2))
            own = np.arange(10) + 10 * side
            actor = int(own[np.argmin(np.sum((players[own] - ball) ** 2, axis=1))])

            visible = [m for m in range(20) if np.linalg.norm(players[m] - ball) < 34]
            visible = [m for m in visible if m == actor or gen.random() > 0.1]
            for team in (0, 1):
                mine = [m for m in range(20) if m // 10 == team]
                if not any(m in visible for m in mine):
                    visible.append(min(mine, key=lambda m: np.linalg.norm(players[m] - ball)))
            if actor not in visible:
                visible.append(actor)
            gen.shuffle(visible)

            def local(xy, side=side):
                xy = np.round(np.asarray(xy) + gen.normal(0, 0.2, 2), 3)
                return xy if side == 0 else np.array([120.0, 80.0]) - xy

            # the first frame of a period always has an actor
            drop_actor = i > 0 and i % 23 == 7
            freeze = [
                {
                    "teammate": bool(m // 10 == side),
                    "actor": bool(m == actor and not drop_actor),
                    "keeper": False,
                    "location": local(players[m]),
                }
                for m in visible
            ]
            for team in (0, 1):
                keeper = players[20 + team]
                if abs(keeper[0] - ball[0]) < 50 or gen.random() < 0.15:
                    copies = 2 if i % 19 == 11 else 1
                    if i % 17 == 5:  # implausible keeper in the wrong half
                        keeper = np.array([120.0, 80.0]) - keeper
                    freeze += [
                        {
                            "teammate": bool(team == side),
                            "actor": False,
                            "keeper": True,
                            "location": local(keeper),
                        }
                        for _ in range(copies)
                    ]

            actor_loc = local(players[actor])
            for entry in freeze:
                if entry["actor"]:
                    actor_loc = entry["location"]
            # occasionally the freeze frame is mirrored relative to its event
            if i % 29 == 13:
                for entry in freeze:
                    entry["location"] = np.array([120.0, 80.0]) - entry["location"]
            for entry in freeze:
                entry["location"] = [float(v) for v in entry["location"]]

            uuid = f"synthetic-{period}-{i}"
            events.append(
                {
                    "id": uuid,
                    "period": period,
                    "minute": total // 60,
                    "second": total % 60,
                    "team": {"name": "AB"[side]},
                    "location": [float(v) for v in actor_loc],
                }
            )
            frames.append(
                {
                    "event_uuid": uuid,
                    "visible_area": [0.0, 0.0, 120.0, 0.0, 120.0, 80.0],
                    "freeze_frame": freeze,
                }
            )
    return frames, events


def write_statsbomb(data_dir, name="synthetic.json", seed=0, **kwargs):
    """Write a match under ``data_dir/{three-sixty,events}/name``."""
    frames, events = statsbomb_match(seed, **kwargs)
    for folder, payload in (("three-sixty", frames), ("events", events)):
        path = Path(data_dir) / folder
        path.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(json.dumps(payload))


def write_metrica(directory, seed=1, first_half=2650, second_half=2650, unused=565):
    """Write home and away tracking CSVs with three header rows.

    The many empty columns make pandas parse the file in 1024-row chunks, as it
    does (in larger chunks) for the real data, so both halves can be told apart.
    """
    rng = _Rng(seed)
    gen = rng.gen
    base = _formation(gen)
    n = first_half + second_half
    seconds = np.arange(n) / 25 * 2.5
    players = np.zeros((n, 22, 2))
    ball = np.zeros((n, 2))
    for i, s in enumerate(seconds):
        players[i], ball[i] = _world(rng, base, s)
    players += gen.normal(0, 0.05, players.shape)
    players /= [120, 80]
    ball /= [120, 80]
    for start in (0, 400, 1500, first_half + 200, first_half + 900):
        ball[start : start + int(gen.integers(10, 60))] = np.nan

    for team, filename in enumerate(METRICA_FILES.values()):
        order = [20 + team, *range(10 * team, 10 * team + 10)]
        columns = 3 + 22 + unused + 2
        titles = ["Period", "Frame", "Time [s]"] + [f"c{i}" for i in range(columns - 3)]
        # as in the Metrica sample data: team names, shirt numbers, column titles
        teams = ["", "", "", *[("Home", "Away")[team]] * (columns - 3)]
        numbers = ["", "", "", *[str(i) for i in range(columns - 3)]]
        lines = [",".join(teams), ",".join(numbers), ",".join(titles)]
        for i in range(n):
            row = [str(1 if i < first_half else 2), str(i + 1), f"{(i + 1) / 25:.2f}"]
            row += [f"{v:.5f}" for v in players[i, order].ravel()]
            row += [""] * unused
            row += ["" if np.isnan(v) else f"{v:.5f}" for v in ball[i]]
            lines.append(",".join(row))
        (Path(directory) / filename).write_text("\n".join(lines) + "\n")
