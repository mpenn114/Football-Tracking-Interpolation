import copy

import numpy as np

from football_tracking_interpolation import pipeline
from football_tracking_interpolation.statsbomb import Match


def make_match(actor_location):
    frame = {
        "event_uuid": "e",
        "visible_area": [1, 2],
        "freeze_frame": [
            {"location": actor_location, "teammate": True, "keeper": False, "actor": True}
        ],
    }
    return Match([frame, copy.deepcopy(frame)], [{"id": "e"}], {"e": 0})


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
    assert len(output) == 1  # frames beyond the positions are dropped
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
