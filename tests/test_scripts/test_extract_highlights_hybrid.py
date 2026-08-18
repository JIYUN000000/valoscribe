from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "extract_highlights_hybrid.py"
SPEC = importlib.util.spec_from_file_location("extract_highlights_hybrid", SCRIPT_PATH)
assert SPEC is not None
assert SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def candidate(round_number: int, score: float, start: float, end: float) -> dict:
    return {
        "round_number": round_number,
        "kind": "multi_kill",
        "score": score,
        "clip_start": start,
        "clip_end": end,
        "events": [],
    }


def test_select_best_per_round_keeps_only_highest_scoring_candidate() -> None:
    candidates = [
        candidate(1, 12.0, 1.0, 9.0),
        candidate(1, 16.0, 20.0, 28.0),
        candidate(2, 14.0, 4.0, 12.0),
    ]

    selected = MODULE.select_best_per_round(candidates)

    assert len(selected) == 2
    assert {item["round_number"] for item in selected} == {1, 2}
    assert next(item for item in selected if item["round_number"] == 1)["score"] == 16.0


def test_select_top_candidates_respects_configured_limit() -> None:
    candidates = [candidate(index, float(index), 0.0, 8.0) for index in range(1, 8)]

    selected = MODULE.select_top_candidates(candidates, top_n=3)

    assert [item["round_number"] for item in selected] == [7, 6, 5]


def test_padded_bounds_keeps_post_kill_context_and_clamps_to_round() -> None:
    item = {
        "start": 18.0,
        "end": 20.0,
        "events": [{"type": "kill", "timestamp": 20.0}],
        "includes_round_end": False,
    }

    clip_start, clip_end = MODULE.padded_bounds(
        item,
        pre_padding=1.0,
        post_padding=8.0,
        round_end_padding=3.0,
        min_duration=8.0,
        max_duration=35.0,
        end_limit=25.0,
    )

    assert clip_start == 17.0
    assert clip_end == 25.0
    assert item["last_kill_timestamp"] == 20.0


def test_merge_does_not_double_count_same_candidate_kind() -> None:
    left = {
        **candidate(1, 12.0, 1.0, 9.0),
        "reason": "first multi-kill",
        "start": 2.0,
        "end": 8.0,
        "component_scores": {"multi_kill": 12.0},
        "events": [{"type": "kill", "timestamp": 5.0}],
        "includes_round_end": False,
    }
    right = {
        **candidate(1, 16.0, 7.0, 15.0),
        "reason": "second multi-kill",
        "start": 8.0,
        "end": 14.0,
        "component_scores": {"multi_kill": 16.0},
        "events": [{"type": "kill", "timestamp": 10.0}],
        "includes_round_end": False,
    }

    merged = MODULE.merge_two_candidates(left, right)

    assert merged["score"] == 16.0
    assert merged["component_scores"] == {"multi_kill": 16.0}
    assert len(merged["events"]) == 2
