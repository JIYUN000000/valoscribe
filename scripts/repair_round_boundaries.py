#!/usr/bin/env python3
"""Repair false round starts and orphan round ends in an event log.

The source JSONL is never modified. The repaired log removes only invalid round
boundary records and shifts subsequent ``round_number`` values to close the gap.
All other event fields, including timestamps and event payloads, are preserved.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, NamedTuple


class RepairResult(NamedTuple):
    rows: list[dict[str, Any]]
    false_starts: list[dict[str, Any]]
    orphan_ends: list[dict[str, Any]]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(value)
    return rows


def find_invalid_boundaries(
    rows: list[dict[str, Any]],
) -> tuple[set[int], set[int]]:
    """Find an earlier start superseded by another start and unmatched ends."""
    false_start_indices: set[int] = set()
    orphan_end_indices: set[int] = set()
    active_start_index: int | None = None

    for index, row in enumerate(rows):
        event_type = row.get("type")
        if event_type == "round_start":
            if active_start_index is not None:
                false_start_indices.add(active_start_index)
            active_start_index = index
        elif event_type == "round_end":
            if active_start_index is None:
                orphan_end_indices.add(index)
            else:
                active_start_index = None

    return false_start_indices, orphan_end_indices


def repair_round_boundaries(rows: list[dict[str, Any]]) -> RepairResult:
    false_indices, orphan_indices = find_invalid_boundaries(rows)
    repaired: list[dict[str, Any]] = []
    false_starts: list[dict[str, Any]] = []
    orphan_ends: list[dict[str, Any]] = []
    removed_start_count = 0

    for index, original in enumerate(rows):
        if index in false_indices:
            false_starts.append(copy.deepcopy(original))
            removed_start_count += 1
            continue
        if index in orphan_indices:
            orphan_ends.append(copy.deepcopy(original))
            continue

        row = copy.deepcopy(original)
        round_number = row.get("round_number")
        if isinstance(round_number, int) and not isinstance(round_number, bool):
            row["round_number"] = round_number - removed_start_count
        repaired.append(row)

    return RepairResult(
        rows=repaired,
        false_starts=false_starts,
        orphan_ends=orphan_ends,
    )


def validation_errors(rows: list[dict[str, Any]]) -> list[str]:
    starts = [row for row in rows if row.get("type") == "round_start"]
    ends = [row for row in rows if row.get("type") == "round_end"]
    errors: list[str] = []

    if len(starts) != len(ends):
        errors.append(f"round_start={len(starts)}, round_end={len(ends)}")

    expected = list(range(1, len(starts) + 1))
    start_numbers = [row.get("round_number") for row in starts]
    end_numbers = [row.get("round_number") for row in ends]
    if start_numbers != expected:
        errors.append(f"round_start numbers are not continuous: {start_numbers}")
    if end_numbers != expected:
        errors.append(f"round_end numbers are not continuous: {end_numbers}")

    for start, end in zip(starts, ends):
        number = start.get("round_number")
        if number != end.get("round_number"):
            errors.append(
                f"paired boundary mismatch: start={number}, end={end.get('round_number')}"
            )
            continue
        start_time = start.get("timestamp")
        end_time = end.get("timestamp")
        if (
            isinstance(start_time, (int, float))
            and isinstance(end_time, (int, float))
            and start_time >= end_time
        ):
            errors.append(f"round {number}: start timestamp is not before end timestamp")

    for end in ends:
        number = end.get("round_number")
        score1 = end.get("score_team1")
        score2 = end.get("score_team2")
        if all(isinstance(value, int) for value in (number, score1, score2)):
            if score1 + score2 != number:
                errors.append(
                    f"round {number}: score sum is {score1 + score2}, expected {number}"
                )

    return errors


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create repaired copies of event logs with invalid round boundaries removed."
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="Source event_log.jsonl files")
    parser.add_argument(
        "--output-name",
        default="event_log_round_fixed.jsonl",
        help="Filename written next to each source log",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    exit_code = 0
    for source in args.inputs:
        output = source.with_name(args.output_name)
        if output.resolve() == source.resolve():
            print(f"[ERROR] output must differ from source: {source}", file=sys.stderr)
            exit_code = 2
            continue
        if output.exists() and not args.overwrite:
            print(f"[ERROR] output exists; pass --overwrite: {output}", file=sys.stderr)
            exit_code = 2
            continue

        try:
            result = repair_round_boundaries(read_jsonl(source))
        except (OSError, ValueError, json.JSONDecodeError) as error:
            print(f"[ERROR] {source}: {error}", file=sys.stderr)
            exit_code = 2
            continue

        errors = validation_errors(result.rows)
        if errors:
            print(f"[ERROR] repaired log did not validate: {source}", file=sys.stderr)
            for error in errors:
                print(f"  - {error}", file=sys.stderr)
            exit_code = 1
            continue

        write_jsonl(output, result.rows)
        summary = {
            "source": str(source),
            "output": str(output),
            "removed_false_starts": len(result.false_starts),
            "removed_orphan_ends": len(result.orphan_ends),
            "rounds": sum(row.get("type") == "round_end" for row in result.rows),
            "final_score": None,
        }
        round_ends = [row for row in result.rows if row.get("type") == "round_end"]
        if round_ends:
            summary["final_score"] = [
                round_ends[-1].get("score_team1"),
                round_ends[-1].get("score_team2"),
            ]
        print(json.dumps(summary, ensure_ascii=False))

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
