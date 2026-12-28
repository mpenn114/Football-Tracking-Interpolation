import json

import numpy as np
import pytest
import synthetic

from football_tracking_interpolation import open_data
from football_tracking_interpolation.explore import plot_moment, positions_table, team_names
from football_tracking_interpolation.statsbomb import load_match


@pytest.fixture
def match(tmp_path):
    synthetic.write_statsbomb(tmp_path, periods=((1, 0, 3), (5, 120, 1)))
    match = load_match("synthetic.json", tmp_path)
    for event in match.events:
        event["type"] = {"name": "Pass"}
    return match


@pytest.fixture
def tracked():
    positions = np.arange(3 * 22 * 2, dtype=float).reshape(3, 22, 2)
    visible = np.zeros((3, 22))
    visible[1, [0, 21]] = 1
    return positions, visible


def test_positions_table(match, tracked):
    table = positions_table(match, *tracked)
    assert len(table) == 3 * 22
    assert set(table["period"]) == {"First half"}
    second = table.iloc[22:44].reset_index(drop=True)
    assert list(second["team"]) == ["A"] * 10 + ["B"] * 10 + ["A", "B"]
    assert list(second["player"]) == [*range(2, 12), *range(2, 12), 1, 1]
    np.testing.assert_array_equal(second[["x", "y"]], tracked[0][1])
    assert list(second.index[second["seen"]]) == [0, 21]
    assert second["event_id"].unique() == ["synthetic-1-1"]


def test_plot_moment(match, tracked):
    ax = plot_moment(match, *tracked, 1)
    assert team_names(match) == ("A", "B")
    assert ax.get_title(loc="left").startswith("First half, 0:")
    drawn = sum(len(c.get_offsets()) for c in ax.collections)
    assert drawn == 22


@pytest.fixture
def server(monkeypatch):
    def match_entry(match_id, status):
        return {
            "match_id": match_id,
            "match_date": "2022-12-18",
            "home_team": {"home_team_name": "Argentina"},
            "away_team": {"away_team_name": "France"},
            "home_score": 3,
            "away_score": 3,
            "match_status_360": status,
        }

    competition = {"competition_id": 43, "season_id": 106, "competition_name": "World Cup"}
    files = {
        "competitions.json": [
            {**competition, "season_name": "2022", "match_available_360": "2026-01-01"},
            {**competition, "season_name": "2018", "match_available_360": None},
        ],
        "matches/43/106.json": [match_entry(1, "available"), match_entry(2, "unscheduled")],
        "events/1.json": ["events"],
        "three-sixty/1.json": ["frames"],
    }
    requested = []

    def fetch(path):
        requested.append(path)
        return json.dumps(files[path]).encode()

    monkeypatch.setattr(open_data, "_fetch", fetch)
    return requested


def test_listing(server):
    assert open_data.list_competitions() == {"World Cup 2022": (43, 106)}
    assert open_data.list_matches(43, 106) == {"2022-12-18: Argentina 3-3 France": 1}


def test_download_match_only_once(server, tmp_path):
    for _ in range(2):
        assert open_data.download_match(1, tmp_path) == "1.json"
    assert server == ["events/1.json", "three-sixty/1.json"]
    assert json.loads((tmp_path / "three-sixty" / "1.json").read_text()) == ["frames"]
