"""Find and download matches with 360 data from StatsBomb's open data repository."""

import json
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"


def _fetch(path: str) -> bytes:
    with urllib.request.urlopen(f"{BASE_URL}/{path}", timeout=60) as response:
        return response.read()


def list_competitions() -> dict[str, tuple[int, int]]:
    """Return ``{name: (competition_id, season_id)}`` for competitions with 360 data."""
    competitions = [c for c in json.loads(_fetch("competitions.json")) if c["match_available_360"]]
    return {
        f"{c['competition_name']} {c['season_name']}": (c["competition_id"], c["season_id"])
        for c in sorted(competitions, key=lambda c: (c["competition_name"], c["season_name"]))
    }


def list_matches(competition_id: int, season_id: int) -> dict[str, int]:
    """Return ``{description: match_id}`` for a competition's matches with 360 data."""
    matches = json.loads(_fetch(f"matches/{competition_id}/{season_id}.json"))
    return {
        f"{m['match_date']}: {m['home_team']['home_team_name']} {m['home_score']}-"
        f"{m['away_score']} {m['away_team']['away_team_name']}": m["match_id"]
        for m in sorted(matches, key=lambda m: (m["match_date"], m["match_id"]))
        if m["match_status_360"] == "available"
    }


def download_match(match_id: int, data_dir: Path | str = "open-data/data") -> str:
    """Download a match's files into ``data_dir`` unless present, and return their name."""
    filename = f"{match_id}.json"
    for folder in ("events", "three-sixty"):
        path = Path(data_dir) / folder / filename
        if not path.is_file():
            content = _fetch(f"{folder}/{filename}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    return filename
