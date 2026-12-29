import shutil
import subprocess
import sys

import pytest
from conftest import TESTS

from football_tracking_interpolation.__main__ import main


def test_help():
    result = subprocess.run(
        [sys.executable, "-m", "football_tracking_interpolation", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "process" in result.stdout and "evaluate" in result.stdout


def test_requires_command():
    with pytest.raises(SystemExit):
        main([])


def test_process(tmp_path, capsys):
    shutil.copytree(TESTS / "data", tmp_path / "data")
    output = tmp_path / "out"
    main(["process", "--data-dir", str(tmp_path / "data"), "--output-dir", str(output)])
    assert (output / "test.json").is_file()
    assert "Wrote 1 file(s)" in capsys.readouterr().out
