import numpy as np
import pytest
import synthetic

from football_tracking_interpolation.statsbomb import Match, load_match, observe


def make_match(event_team, location, players):
    frame = {
        "event_uuid": "e",
        "freeze_frame": [
            {"location": list(xy), "teammate": mate, "keeper": keeper, "actor": actor}
            for xy, mate, keeper, actor in players
        ],
    }
    event = {
        "id": "e",
        "team": {"name": event_team},
        "location": list(location),
        "period": 2,
        "minute": 46,
        "second": 5,
    }
    return Match([frame], [event], {"e": 0}), frame


PLAYERS = [
    ([30.0, 20.0], True, False, True),
    ([50.0, 60.0], False, False, False),
    ([5.0, 40.0], True, True, False),
    ([115.0, 40.0], False, True, False),
]


def test_reference_team_orientation():
    view = observe(*make_match("A", (30, 20), PLAYERS), "A")
    np.testing.assert_array_equal(view.team, [[30, 20]])
    np.testing.assert_array_equal(view.opponents, [[50, 60]])
    np.testing.assert_array_equal(view.ball, [[30, 20]])
    assert view.time == 60 + 5


def test_opponent_event_is_flipped():
    view = observe(*make_match("B", (30, 20), PLAYERS), "A")
    np.testing.assert_array_equal(view.team, [[70, 20]])
    np.testing.assert_array_equal(view.opponents, [[90, 60]])
    np.testing.assert_array_equal(view.team_keeper, [[5, 40]])
    np.testing.assert_array_equal(view.opponent_keeper, [[115, 40]])
    np.testing.assert_array_equal(view.ball, [[90, 60]])


def test_misoriented_frame_is_corrected():
    view = observe(*make_match("A", (90, 60), PLAYERS), "A")
    np.testing.assert_array_equal(view.team, [[90, 60]])
    np.testing.assert_array_equal(view.ball, [[90, 60]])


def test_keeper_at_wrong_end_is_rejected():
    players = [*PLAYERS[:2], ([115.0, 40.0], True, True, False), ([5.0, 40.0], False, True, False)]
    view = observe(*make_match("A", (30, 20), players), "A")
    assert view.team_keeper.shape == view.opponent_keeper.shape == (0, 2)


@pytest.mark.parametrize(
    ("period", "minute", "expected"), [(1, 3, 183), (2, 46, 63), (3, 91, 63), (4, 107, 123)]
)
def test_time_is_measured_from_the_start_of_each_period(period, minute, expected):
    match, frame = make_match("A", (30, 20), PLAYERS)
    match.events[0].update(period=period, minute=minute, second=3)
    assert observe(match, frame, "A").time == expected


def test_duplicate_keepers_ignored():
    for copies in (2, 3):
        players = PLAYERS[:2] + [PLAYERS[2]] * copies
        view = observe(*make_match("A", (30, 20), players), "A")
        assert view.team_keeper.shape == (0, 2)


def test_synthetic_match_covers_edge_cases(tmp_path):
    synthetic.write_statsbomb(tmp_path)
    match = load_match("synthetic.json", tmp_path)
    frames = [f["freeze_frame"] for f in match.frames]
    assert any(not any(p["actor"] for p in f) for f in frames)
    for teammate in (True, False):
        assert any(sum(p["keeper"] and p["teammate"] == teammate for p in f) == 2 for f in frames)
    times = [(e["period"], e["minute"], e["second"]) for e in match.events]
    assert len(set(times)) < len(times)
    assert {e["team"]["name"] for e in match.events} == {"A", "B"}
