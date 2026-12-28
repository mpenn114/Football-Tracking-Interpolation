"""The package must reproduce Statsbomb_Processing.ipynb bit for bit."""

import json
import os
import shutil

import numpy as np
import pytest
import statsbomb_processing as legacy
import synthetic
from conftest import TESTS

from football_tracking_interpolation import pipeline
from football_tracking_interpolation.statsbomb import load_match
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
def old(data_dir, legacy_models):
    """Run the verbatim processing cell, recording every ``Process`` call."""
    root = data_dir.parent.parent
    periods = {}

    def process(direc, period):
        periods[direc, period] = legacy.Process(direc, period)
        return periods[direc, period]

    namespace = {**vars(legacy), "os": os, "Process": process}
    cell = TESTS / "legacy" / "cells" / "statsbomb_08.py"
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        patch.setattr(legacy, "results_x", legacy_models[0])
        patch.setattr(legacy, "results_y", legacy_models[1])
        exec(compile(cell.read_text(), str(cell), "exec"), namespace)
    return periods, root / "Outputs"


@pytest.fixture(scope="module")
def new(data_dir, models):
    periods = {}
    original_period = pipeline.process_period
    original_load = pipeline.load_match
    current = []

    def load(filename, directory):
        current.append(filename)
        return original_load(filename, directory)

    def process_period(match, period, *args, **kwargs):
        periods[current[-1], period] = original_period(match, period, *args, **kwargs)
        return periods[current[-1], period]

    output = data_dir.parent.parent / "new"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "load_match", load)
        patch.setattr(pipeline, "process_period", process_period)
        pipeline.process_directory(data_dir, output, models)
    return periods, output


@pytest.mark.parametrize("name", MATCHES)
def test_load_match(name, data_dir):
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(data_dir.parent.parent)
        frames, events, index = legacy.Load_Data(name)
    assert tuple(load_match(name, data_dir)) == (frames, events, index)


@pytest.mark.parametrize("name", MATCHES)
def test_periods_identical(name, old, new):
    keys = sorted(key for key in old[0] if key[0] == name)
    assert keys == sorted(key for key in new[0] if key[0] == name)
    assert keys
    for key in keys:
        for expected, actual in zip(old[0][key], new[0][key], strict=True):
            np.testing.assert_array_equal(actual, expected, strict=True, err_msg=str(key))


def test_synthetic_processes_four_periods(old):
    assert [p for name, p in sorted(old[0]) if name == "synthetic.json"] == [1, 2, 3, 4]
    assert len(old[0]["synthetic.json", 1][0]) > 100


@pytest.mark.parametrize("name", MATCHES)
def test_output_byte_identical(name, old, new):
    expected = (old[1] / name).read_bytes()
    assert json.loads(expected)
    assert (new[1] / name).read_bytes() == expected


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
