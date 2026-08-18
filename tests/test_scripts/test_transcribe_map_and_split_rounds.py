from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "transcribe_map_and_split_rounds.py"
)
SPEC = importlib.util.spec_from_file_location("transcribe_map_and_split_rounds", SCRIPT_PATH)
assert SPEC is not None
assert SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_build_round_bounds_rejects_missing_end() -> None:
    events = [
        {"type": "round_start", "round_number": 1, "timestamp": 10.0},
        {"type": "round_start", "round_number": 2, "timestamp": 30.0},
        {
            "type": "round_end",
            "round_number": 2,
            "timestamp": 40.0,
            "score_team1": 1,
            "score_team2": 1,
        },
    ]

    try:
        MODULE.build_round_bounds(events, pre_padding=0, post_padding=0)
    except ValueError as exc:
        assert "Round 1" in str(exc)
    else:
        raise AssertionError("Expected missing round_end to fail validation")


def test_split_transcript_uses_word_timestamps_at_round_boundary(tmp_path: Path) -> None:
    events = [
        {"type": "round_start", "round_number": 1, "timestamp": 10.0},
        {
            "type": "round_end",
            "round_number": 1,
            "timestamp": 20.0,
            "score_team1": 1,
            "score_team2": 0,
        },
        {"type": "round_start", "round_number": 2, "timestamp": 20.0},
        {
            "type": "round_end",
            "round_number": 2,
            "timestamp": 30.0,
            "score_team1": 1,
            "score_team2": 1,
        },
    ]
    bounds = MODULE.build_round_bounds(events, pre_padding=0, post_padding=0)
    segments = [
        {
            "segment_id": 7,
            "start": 19.0,
            "end": 21.0,
            "text_raw": "첫째 둘째",
            "model": "test",
            "language": "ko",
            "words": [
                {"start": 19.0, "end": 19.8, "word": " 첫째", "probability": 0.9},
                {"start": 20.2, "end": 21.0, "word": " 둘째", "probability": 0.8},
            ],
        }
    ]

    result = MODULE.split_transcript_by_round(
        map_segments=segments,
        events=events,
        metadata={"teams": [], "players": []},
        round_bounds=bounds,
        map_video=tmp_path / "map.mp4",
        map_transcript=tmp_path / "map.jsonl",
        round_video_dir=tmp_path / "rounds",
    )

    assert result[1][0]["text_raw"] == "첫째"
    assert result[1][0]["start"] == 9.0
    assert result[1][0]["end"] == 9.8
    assert result[2][0]["text_raw"] == "둘째"
    assert result[2][0]["start"] == 0.2
    assert result[2][0]["end"] == 1.0
    assert result[2][0]["source_segment_id"] == 7


def test_build_round_bounds_applies_padding() -> None:
    events = [
        {"type": "round_start", "round_number": 1, "timestamp": 3.0},
        {
            "type": "round_end",
            "round_number": 1,
            "timestamp": 9.0,
            "score_team1": 0,
            "score_team2": 1,
        },
    ]

    bounds = MODULE.build_round_bounds(events, pre_padding=5.0, post_padding=2.0)

    assert bounds[0]["clip_start"] == 0.0
    assert bounds[0]["clip_end"] == 11.0
