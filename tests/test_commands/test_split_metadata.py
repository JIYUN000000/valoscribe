"""Tests for splitting series metadata into per-map files."""

import json

from valoscribe.commands.utils import split_metadata


def test_split_metadata_preserves_duration(tmp_path) -> None:
    series_path = tmp_path / "series.json"
    output_dir = tmp_path / "maps"
    series_path.write_text(
        json.dumps(
            {
                "match_url": "https://www.vlr.gg/123/example",
                "teams": ["Team One", "Team Two"],
                "maps": [
                    {
                        "map_number": 1,
                        "map_name": "Split",
                        "vod_url": "https://youtu.be/example?t=100",
                        "duration": 3717.0,
                        "teams": [
                            {
                                "name": "Team One",
                                "starting_side": "attack",
                                "players": [],
                            },
                            {
                                "name": "Team Two",
                                "starting_side": "defense",
                                "players": [],
                            },
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    split_metadata(series_path, output_dir=output_dir, prefix="map")

    map_metadata = json.loads((output_dir / "map1.json").read_text(encoding="utf-8"))
    assert map_metadata["duration"] == 3717.0
