import numpy as np

from football_tracking_interpolation.metrica import load_tracking

HEADERS = ",,,Home,,Home,,Home,,Ball,\n,,,11,,1,,2,,,\nPeriod,Frame,Time,P11,,P1,,P2,,Ball,\n"


def test_load_tracking(tmp_path):
    path = tmp_path / "home.csv"
    path.write_text(
        HEADERS
        + "1,1,0.04,0.1,0.5,0.25,0.5,,,,\n"
        + "1,2,0.08,0.1,0.5,0.25,0.5,,,0.5,0.25\n"
        + "2,3,0.12,0.1,0.5,,,0.75,1,1,1\n"  # player 1 replaced by player 2
        + "2,4,0.16,0.1,0.5,,,0.5,1,,\n"
    )
    # Pad to the 11 players expected by the loader.
    lines = path.read_text().splitlines()
    pad = ",".join(["0.5"] * 18)
    padded = [
        ",".join([*line.split(",")[:9], pad if i > 2 else "," * 17, *line.split(",")[9:]])
        for i, line in enumerate(lines)
    ]
    path.write_text("\n".join(padded) + "\n")

    outfield, keepers, ball = load_tracking(path, 1)
    assert outfield.shape == (2, 20)
    np.testing.assert_array_equal(keepers, [[12, 40], [12, 40]])
    np.testing.assert_array_equal(outfield[:, :2], [[30, 40], [30, 40]])
    np.testing.assert_array_equal(ball, [[60, 40], [60, 20]])

    outfield, _, ball = load_tracking(path, 2)
    np.testing.assert_array_equal(outfield[:, :2], [[90, 80], [60, 80]])
    np.testing.assert_array_equal(ball, [[120, 80], [120, 80]])
