from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "repair_round_boundaries.py"
)
SPEC = importlib.util.spec_from_file_location("repair_round_boundaries", SCRIPT_PATH)
assert SPEC is not None
assert SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def event(event_type: str, timestamp: float, round_number: int, **values: object) -> dict:
    return {
        "type": event_type,
        "timestamp": timestamp,
        "round_number": round_number,
        **values,
    }


def test_repairs_false_start_and_orphan_end_without_changing_payload() -> None:
    rows = [
        event("round_start", 0.0, 1),
        event("kill", 10.0, 1, player="alpha"),
        event("round_end", 20.0, 1, score_team1=1, score_team2=0),
        event("round_start", 30.0, 2),
        event("death", 31.0, 2, player="cleanup"),
        event("round_start", 40.0, 3),
        event("kill", 50.0, 3, player="bravo"),
        event("round_end", 60.0, 3, score_team1=1, score_team2=1),
        event("round_end", 70.0, 3, score_team1=2, score_team2=1),
    ]

    result = MODULE.repair_round_boundaries(rows)

    assert len(result.false_starts) == 1
    assert result.false_starts[0]["timestamp"] == 30.0
    assert len(result.orphan_ends) == 1
    assert result.orphan_ends[0]["timestamp"] == 70.0
    assert [row["round_number"] for row in result.rows] == [1, 1, 1, 1, 2, 2, 2]
    cleanup = next(row for row in result.rows if row.get("player") == "cleanup")
    assert cleanup == event("death", 31.0, 1, player="cleanup")
    assert MODULE.validation_errors(result.rows) == []
    assert rows[3]["round_number"] == 2


def test_repairs_multiple_false_starts_with_cumulative_offset() -> None:
    rows = [
        event("round_start", 0.0, 1),
        event("round_end", 1.0, 1, score_team1=1, score_team2=0),
        event("round_start", 2.0, 2),
        event("round_start", 3.0, 3),
        event("round_start", 4.0, 4),
        event("round_end", 5.0, 4, score_team1=1, score_team2=1),
        event("round_end", 6.0, 4, score_team1=2, score_team2=1),
        event("round_end", 7.0, 4, score_team1=3, score_team2=1),
    ]

    result = MODULE.repair_round_boundaries(rows)

    assert len(result.false_starts) == 2
    assert len(result.orphan_ends) == 2
    assert [row["round_number"] for row in result.rows] == [1, 1, 2, 2]
    assert MODULE.validation_errors(result.rows) == []


def test_clean_log_is_unchanged() -> None:
    rows = [
        event("round_start", 0.0, 1),
        event("round_end", 1.0, 1, score_team1=0, score_team2=1),
    ]

    result = MODULE.repair_round_boundaries(rows)

    assert result.rows == rows
    assert result.rows is not rows
    assert result.false_starts == []
    assert result.orphan_ends == []
    assert MODULE.validation_errors(result.rows) == []
