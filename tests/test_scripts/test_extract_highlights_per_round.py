from __future__ import annotations

import importlib.util
from argparse import Namespace
from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "extract_highlights_per_round.py"
)
SPEC = importlib.util.spec_from_file_location("extract_highlights_per_round", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_numbering_is_the_round_number() -> None:
    assert MODULE.highlight_stem(1) == "highlight_001_r01"
    assert MODULE.highlight_stem(17) == "highlight_017_r17"


def test_best_kill_window_prefers_more_kills() -> None:
    kills = [
        {"timestamp": 1.0},
        {"timestamp": 8.0},
        {"timestamp": 9.0},
        {"timestamp": 10.0},
    ]

    selected = MODULE.best_kill_window(kills, 3.0)

    assert [row["timestamp"] for row in selected] == [8.0, 9.0, 10.0]


def test_fallback_bounds_fully_contain_commentary() -> None:
    start, end = MODULE.clamp_fallback_bounds(
        anchor_start=20.0,
        anchor_end=22.0,
        segment_start=24.0,
        segment_end=28.0,
        end_limit=40.0,
        pre_padding=8.0,
        post_padding=8.0,
        min_duration=16.0,
        max_duration=45.0,
    )

    assert start <= 24.0
    assert end >= 28.0
    assert end - start >= 16.0


def test_commentary_fallback_is_created_without_kills() -> None:
    args = Namespace(
        kill_window=6.0,
        pre_padding=8.0,
        post_padding=8.0,
        min_duration=16.0,
        max_duration=45.0,
    )
    transcripts = [
        {
            "start": 5.0,
            "end": 8.0,
            "text_raw": "라운드 해설",
            "avg_logprob": -0.2,
            "no_speech_prob": 0.1,
        }
    ]

    candidate = MODULE.fallback_candidate(
        round_number=3,
        events=[{"type": "round_end", "timestamp": 30.0, "winner": "A"}],
        transcripts=transcripts,
        video_path=Path("round03.mp4"),
        video_duration=35.0,
        end_limit=35.0,
        args=args,
    )

    assert candidate["kind"] == "commentary_fallback"
    assert candidate["fallback"] is True
    assert candidate["clip_start"] <= 5.0
    assert candidate["clip_end"] >= 8.0
