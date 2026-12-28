"""The package must equal the original StatsBomb notebook plus the listed fixes, bit for bit."""

import shutil
import types
from pathlib import Path

import fixes
import numpy as np
import pytest
import statsbomb_processing as legacy
import synthetic
from conftest import TESTS

from football_tracking_interpolation.pipeline import process_file, process_match, process_period
from football_tracking_interpolation.statsbomb import (
    frames_in_play,
    load_match,
    observe,
    reference_team,
)
from football_tracking_interpolation.tracker import predict

MATCHES = ("test.json", "synthetic.json")


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("statsbomb")
    data = root / "open-data" / "data"
    for folder in ("three-sixty", "events"):
        (data / folder).mkdir(parents=True)
        shutil.copy(TESTS / "data" / folder / "test.json", data / folder / "test.json")
    synthetic.write_statsbomb(data)
    return data


@pytest.fixture(scope="module")
def reference(legacy_models):
    """The original module with the v2 fixes applied."""
    source = Path(legacy.__file__).read_text()
    module = types.ModuleType("fixed_legacy")
    exec(fixes.apply(source, fixes.STATSBOMB), vars(module))
    module.results_x, module.results_y = legacy_models
    return module


@pytest.mark.parametrize("name", MATCHES)
def test_load_match(name, data_dir, monkeypatch):
    monkeypatch.chdir(data_dir.parent.parent)
    assert tuple(load_match(name, data_dir)) == legacy.Load_Data(name)


@pytest.mark.parametrize(
    ("name", "period"),
    [("test.json", 1), ("test.json", 2), *(("synthetic.json", p) for p in (1, 2, 3, 4))],
)
def test_process_period(name, period, data_dir, models, reference, monkeypatch):
    monkeypatch.chdir(data_dir.parent.parent)
    expected = reference.Process(name, period)
    match = load_match(name, data_dir)
    team = reference_team(match)
    times = [observe(match, frame, team).time for frame in frames_in_play(match, period)]
    order = np.argsort(times, kind="stable")  # the reference returns frames in time order
    for actual, wanted in zip(process_period(match, period, models), expected, strict=True):
        np.testing.assert_array_equal(actual[order], wanted, strict=True)


@pytest.mark.parametrize("name", MATCHES)
def test_output_byte_identical(name, data_dir, models, tmp_path, monkeypatch):
    """The unmodified original writer agrees, given the same positions."""
    monkeypatch.chdir(data_dir.parent.parent)
    Path("Outputs").mkdir(exist_ok=True)
    legacy.Write(name, *process_match(load_match(name, data_dir), models))
    path = process_file(name, data_dir, tmp_path, models)
    assert path.read_bytes() == (Path("Outputs") / name).read_bytes()


CORRUPTIONS = {
    "nulls": '[{"a": fa\x00lselse, "b": \x001}]',
    "unclosed_area": '[{"visible_area": [ \x00 0.0, 80.0 ],\n  "freeze_frame" : []}]',
    "known_block": '[{"a": 1, \x00r" : false,\n    "keeper" : false,\n    "location" : '
    "[ 89.65213668295611, 43.49361697801779 ]\n  },]}]",
    "known_area": '[{ "visible_area" : [ 61.0396536912917, 80.0, 58.7798520016688, '
    '11.5724945829715, 82.5839064198706, 0.0, 83.8\x00 "a": 1}]',
}


@pytest.mark.parametrize("kind", CORRUPTIONS)
def test_corrupted_json_repair(kind, tmp_path, monkeypatch):
    data = tmp_path / "open-data" / "data"
    for folder, text in (("three-sixty", CORRUPTIONS[kind]), ("events", '[{"id": "e"}]')):
        (data / folder).mkdir(parents=True)
        (data / folder / "bad.json").write_text(text)
    monkeypatch.chdir(tmp_path)
    expected = legacy.Load_Data("bad.json")
    assert tuple(load_match("bad.json", data)) == expected


@pytest.mark.parametrize("frame", (2, 60, 101, 129))
def test_predictions_identical(frame, legacy_models, models, monkeypatch):
    """Forecasts themselves must match: assignments can hide small differences."""
    monkeypatch.setattr(legacy, "results_x", legacy_models[0])
    monkeypatch.setattr(legacy, "results_y", legacy_models[1])
    gen = np.random.default_rng(frame)
    positions = 40 + np.cumsum(gen.normal(0, 1, (130, 22, 2)), axis=0)
    seen = np.where(gen.random((130, 22)) < 0.4, np.arange(130)[:, None], -10)
    last_seen = np.maximum.accumulate(seen, axis=0).astype(float)
    ball = 40 + np.cumsum(gen.normal(0, 1, (200, 2)), axis=0)

    old_seen, new_seen = last_seen.copy(), last_seen.copy()
    expected = legacy.Predict(positions[:frame], old_seen[:frame], frame, ball)
    actual = predict(positions, new_seen, frame, ball, models)
    np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(new_seen, old_seen)
