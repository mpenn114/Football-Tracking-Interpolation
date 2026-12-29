import copy

import numpy as np
import pytest
import synthetic

from football_tracking_interpolation import pipeline
from football_tracking_interpolation.statsbomb import Match, frame_event, frames_in_play, load_match
from football_tracking_interpolation.tracker import Observation


def make_match(actor_location):
    frame = {
        "event_uuid": "e",
        "visible_area": [1, 2],
        "freeze_frame": [
            {"location": actor_location, "teammate": True, "keeper": False, "actor": True}
        ],
    }
    shootout = {**copy.deepcopy(frame), "event_uuid": "p"}
    events = [{"id": "e", "period": 1}, {"id": "p", "period": 5}]
    return Match([frame, shootout], events, {"e": 0, "p": 1})


def positions_for_one_frame():
    positions = np.zeros((1, 22, 2))
    positions[0, :, 0] = np.arange(22) + 1
    positions[0, :, 1] = 7
    visible = np.zeros((1, 22))
    visible[0, 0] = 1
    return positions, visible


def test_build_output_flags_and_coordinates():
    match = make_match([1.0, 7.0])
    original = copy.deepcopy(match)
    output = pipeline.build_output(match, *positions_for_one_frame())

    assert match == original
    assert len(output) == 1  # the penalty shoot-out is left out
    assert output[0]["event_uuid"] == "e"
    assert output[0]["visible_area"] == [1, 2]
    players = output[0]["freeze_frame"]
    assert len(players) == 22
    assert players[0]["visible"] is True
    hidden = players[1:]
    assert not any(p["visible"] or p["actor"] for p in hidden)
    assert [p["location"] for p in hidden] == [[n + 1, 7] for n in range(1, 22)]
    assert [p["teammate"] for p in hidden] == [True] * 9 + [False] * 10 + [True, False]
    assert [p["keeper"] for p in hidden] == [False] * 19 + [True, True]


def test_build_output_rotated_frame():
    output = pipeline.build_output(make_match([119.0, 73.0]), *positions_for_one_frame())
    hidden = output[0]["freeze_frame"][1:]
    assert hidden[0]["location"] == [118, 73]


def test_process_directory_skips_done_and_non_json(tmp_path, monkeypatch):
    frames = tmp_path / "data" / "three-sixty"
    frames.mkdir(parents=True)
    for name in ("done.json", "new.json", "notes.txt"):
        (frames / name).write_text("[]")
    output = tmp_path / "out"
    output.mkdir()
    (output / "done.json").write_text("kept")
    calls = []

    def process_file(name, data_dir, output_dir, models):
        calls.append(name)
        return output_dir / name

    monkeypatch.setattr(pipeline, "process_file", process_file)
    written = pipeline.process_directory(tmp_path / "data", output, models=())
    assert calls == ["new.json"]
    assert written == [output / "new.json"]
    assert (output / "done.json").read_text() == "kept"


def test_process_directory_creates_output_dir(tmp_path):
    output = tmp_path / "a" / "b"
    assert pipeline.process_directory(tmp_path, output, models=()) == []
    assert output.is_dir()


NONE = np.empty((0, 2))


def ball_at(times, locations):
    return [
        Observation(NONE, NONE, NONE, NONE, np.array([xy], dtype=float) if xy else NONE, time)
        for time, xy in zip(times, locations, strict=True)
    ]


def test_ball_path_is_aligned_with_frames_and_keeps_axes_apart():
    times = [0, 2, 2, 50, 100, 101, 200]
    path = pipeline.ball_path(ball_at(times, [[t / 2, 30] for t in times]))
    assert path.shape == (7, 2)
    np.testing.assert_allclose(path[:, 1], 30)
    np.testing.assert_allclose(path[3:6, 0], [25, 50, 50.5])  # smoothing keeps a straight line
    np.testing.assert_array_equal(path[1], path[2])


def test_ball_path_with_unknown_locations():
    path = pipeline.ball_path(ball_at([0, 1, 2], [None, [40, 20], None]))
    np.testing.assert_allclose(path, [[40, 20]] * 3)
    with pytest.raises(ValueError):
        pipeline.ball_path(ball_at([0], [None]))


@pytest.fixture
def short_match(tmp_path):
    synthetic.write_statsbomb(tmp_path, periods=((1, 0, 12), (2, 45, 12), (4, 105, 6), (5, 120, 4)))
    return load_match("synthetic.json", tmp_path)


def test_penalty_shootout_without_extra_time_is_left_out(short_match, models):
    positions, visible = pipeline.process_match(short_match, models)
    assert len(positions) == len(visible) == 30
    output = pipeline.build_output(short_match, positions, visible)
    assert [f["event_uuid"] for f in output] == [f["event_uuid"] for f in short_match.frames[:30]]


def test_frame_order_does_not_matter(short_match, models):
    """Out-of-order frames get the same estimates as when they are sorted."""
    positions, visible = pipeline.process_match(short_match, models)
    # Move one frame with a unique time to the end; keep the first, which sets the direction.
    times = [
        (frame_event(short_match, f)["minute"], frame_event(short_match, f)["second"])
        for f in short_match.frames
    ]
    moved = next(i for i in range(3, 12) if times.count(times[i]) == 1)
    order = [i for i in range(len(short_match.frames)) if i != moved] + [moved]
    shuffled = short_match._replace(frames=[short_match.frames[i] for i in order])
    kept = [i for i in order if i < 30]
    assert len(frames_in_play(shuffled)) == 30
    new_positions, new_visible = pipeline.process_match(shuffled, models)
    np.testing.assert_array_equal(new_positions, positions[kept])
    np.testing.assert_array_equal(new_visible, visible[kept])
