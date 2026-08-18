#!/usr/bin/env python3
"""Extract one representative highlight per round, then select the map's top N.

This hybrid extractor combines the semantic candidate types from
``extract_highlights.py`` with the duplicate-resistant clip handling from the
dense-kill-window extractor:

* generate kill burst, multi-kill, high-kill-round, round-decider, and clutch
  candidates;
* merge nearby candidates in the same round while deduplicating evidence;
* retain only the highest-scoring merged candidate from each round;
* select a configurable number of round representatives across the map;
* keep commentary after the final kill and clamp clips to their round video.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create duplicate-resistant hybrid highlights from Valoscribe round logs."
    )
    parser.add_argument("--round-video-dir", required=True, type=Path)
    parser.add_argument("--round-log-dir", required=True, type=Path)
    parser.add_argument("--video-output", required=True, type=Path)
    parser.add_argument("--manifest-output", required=True, type=Path)
    parser.add_argument(
        "--candidate-manifest-output",
        type=Path,
        default=None,
        help=(
            "All per-round representatives in score order; defaults to "
            "<manifest-output directory>/candidate_manifest.json."
        ),
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=18,
        help="Maximum number of highlights to export for the map (default: 18).",
    )
    parser.add_argument(
        "--pre-padding",
        type=float,
        default=8.0,
        help="Seconds to keep before the highlight evidence (default: 8).",
    )
    parser.add_argument(
        "--post-padding",
        type=float,
        default=8.0,
        help="Seconds to keep after the final kill (default: 8).",
    )
    parser.add_argument(
        "--round-end-padding",
        type=float,
        default=3.0,
        help="Extra seconds for a round-ending candidate with no kill evidence.",
    )
    parser.add_argument("--min-duration", type=float, default=16.0)
    parser.add_argument("--max-duration", type=float, default=45.0)
    parser.add_argument("--kill-window", type=float, default=6.0)
    parser.add_argument(
        "--merge-gap",
        type=float,
        default=6.0,
        help="Merge same-round candidates separated by at most this many seconds.",
    )
    parser.add_argument(
        "--max-merged-duration",
        type=float,
        default=45.0,
        help="Maximum duration of a merged same-round candidate.",
    )
    parser.add_argument(
        "--reel-output",
        type=Path,
        default=None,
        help="Combined reel path; defaults to <video-output>/highlight_mapN.mp4.",
    )
    parser.add_argument("--no-reel", action="store_true")
    parser.add_argument("--clean-output", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(
                    f"[WARN] Skipping malformed JSONL line {path}:{line_number}: {exc}",
                    file=sys.stderr,
                )
    return rows


def parse_round_number(path: Path) -> int | None:
    match = re.search(r"round(\d+)", path.stem, re.IGNORECASE)
    return int(match.group(1)) if match else None


def event_time(event: dict[str, Any]) -> float | None:
    timestamp = event.get("timestamp")
    return float(timestamp) if isinstance(timestamp, (int, float)) else None


def event_identity(event: dict[str, Any]) -> tuple[Any, ...]:
    return (
        event.get("type"),
        event.get("timestamp"),
        event.get("killer_name"),
        event.get("victim_name"),
        event.get("killer_team"),
        event.get("victim_team"),
        event.get("player"),
        event.get("team"),
        event.get("winner"),
        event.get("ability"),
        event.get("weapon"),
    )


def unique_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    result: list[dict[str, Any]] = []
    for event in sorted(events, key=lambda item: float(item.get("timestamp", 0.0) or 0.0)):
        identity = event_identity(event)
        if identity in seen:
            continue
        seen.add(identity)
        result.append(event)
    return result


def collect_round_bounds(events: list[dict[str, Any]]) -> tuple[float, float]:
    start = 0.0
    end = 0.0
    for event in events:
        timestamp = event_time(event)
        if timestamp is None:
            continue
        if event.get("type") == "round_start":
            start = timestamp
        elif event.get("type") == "round_end":
            end = max(end, timestamp)

    if end <= start:
        valid = [timestamp for event in events if (timestamp := event_time(event)) is not None]
        if valid:
            end = max(valid)
    return start, end


def round_winner(events: list[dict[str, Any]]) -> str | None:
    for event in reversed(events):
        if event.get("type") == "round_end" and isinstance(event.get("winner"), str):
            return event["winner"]
    return None


def kill_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kills = [
        event
        for event in unique_events(events)
        if event.get("type") == "kill" and event_time(event) is not None
    ]
    return sorted(kills, key=lambda event: float(event["timestamp"]))


def summarize_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for event in unique_events(events):
        item: dict[str, Any] = {
            "type": event.get("type"),
            "timestamp": event.get("timestamp"),
        }
        for key in (
            "killer_name",
            "victim_name",
            "killer_team",
            "victim_team",
            "killer_agent",
            "victim_agent",
            "confidence",
            "player",
            "team",
            "winner",
            "ability",
            "weapon",
        ):
            if key in event:
                item[key] = event[key]
        summary.append(item)
    return summary


def add_candidate(
    candidates: list[dict[str, Any]],
    *,
    round_number: int,
    kind: str,
    reason: str,
    score: float,
    start: float,
    end: float,
    events: list[dict[str, Any]],
    winner: str | None,
    includes_round_end: bool = False,
) -> None:
    if end < start:
        return
    rounded_score = round(score, 3)
    candidates.append(
        {
            "round_number": round_number,
            "kind": kind,
            "reason": reason,
            "score": rounded_score,
            "component_scores": {kind: rounded_score},
            "start": round(start, 3),
            "end": round(end, 3),
            "winner": winner,
            "includes_round_end": includes_round_end,
            "events": summarize_events(events),
        }
    )


def build_team_rosters(events: list[dict[str, Any]]) -> dict[str, set[str]]:
    rosters: dict[str, set[str]] = defaultdict(set)
    for event in events:
        for player_key, team_key in (
            ("player", "team"),
            ("killer_name", "killer_team"),
            ("victim_name", "victim_team"),
        ):
            player = event.get(player_key)
            team = event.get(team_key)
            if isinstance(player, str) and isinstance(team, str):
                rosters[team].add(player)
    return rosters


def build_clutch_candidate(
    *,
    round_number: int,
    events: list[dict[str, Any]],
    kills: list[dict[str, Any]],
    winner: str | None,
    round_end: float,
) -> list[dict[str, Any]]:
    if not winner:
        return []
    rosters = build_team_rosters(events)
    if winner not in rosters or len(rosters) < 2:
        return []

    alive = {team: set(players) for team, players in rosters.items()}
    clutch_start: float | None = None
    clutch_state: tuple[int, int] | None = None
    for kill in kills:
        timestamp = event_time(kill)
        if timestamp is None:
            continue
        victim = kill.get("victim_name")
        victim_team = kill.get("victim_team")
        if isinstance(victim, str) and isinstance(victim_team, str):
            alive.setdefault(victim_team, set()).discard(victim)

        winner_alive = len(alive.get(winner, set()))
        opponent_alive = sum(len(players) for team, players in alive.items() if team != winner)
        if winner_alive <= 2 and opponent_alive >= winner_alive + 1 and clutch_start is None:
            clutch_start = timestamp
            clutch_state = (winner_alive, opponent_alive)

    candidates: list[dict[str, Any]] = []
    if clutch_start is None or clutch_state is None:
        return candidates

    nearby_events = [
        event
        for event in events
        if (timestamp := event_time(event)) is not None and clutch_start <= timestamp <= round_end
    ]
    winner_alive, opponent_alive = clutch_state
    add_candidate(
        candidates,
        round_number=round_number,
        kind="clutch",
        reason=f"{winner_alive}v{opponent_alive} comeback by {winner}",
        score=10 + max(0, opponent_alive - winner_alive) * 3,
        start=clutch_start,
        end=round_end,
        events=nearby_events,
        winner=winner,
        includes_round_end=True,
    )
    return candidates


def build_candidates(
    round_number: int,
    events: list[dict[str, Any]],
    kill_window: float,
) -> list[dict[str, Any]]:
    kills = kill_events(events)
    if not kills:
        return []

    winner = round_winner(events)
    _, round_end = collect_round_bounds(events)
    candidates: list[dict[str, Any]] = []

    for index, first in enumerate(kills):
        window = [
            kill
            for kill in kills[index:]
            if float(kill["timestamp"]) - float(first["timestamp"]) <= kill_window
        ]
        if len(window) < 3:
            continue
        players = Counter(
            kill.get("killer_name")
            for kill in window
            if isinstance(kill.get("killer_name"), str)
        )
        top_player, top_count = players.most_common(1)[0] if players else ("unknown", 0)
        add_candidate(
            candidates,
            round_number=round_number,
            kind="kill_burst",
            reason=(
                f"{len(window)} kills in {kill_window:g}s; "
                f"top fragger {top_player} ({top_count})"
            ),
            score=6 + len(window) * 2 + top_count,
            start=float(window[0]["timestamp"]),
            end=float(window[-1]["timestamp"]),
            events=window,
            winner=winner,
        )

    kills_by_player: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for kill in kills:
        killer = kill.get("killer_name")
        if isinstance(killer, str):
            kills_by_player[killer].append(kill)

    for killer, player_kills in kills_by_player.items():
        if len(player_kills) >= 4:
            add_candidate(
                candidates,
                round_number=round_number,
                kind="high_kill_round",
                reason=f"{killer} {len(player_kills)}K round",
                score=12 + len(player_kills) * 3,
                start=float(player_kills[0]["timestamp"]),
                end=round_end,
                events=player_kills,
                winner=winner,
                includes_round_end=True,
            )

        for index, first in enumerate(player_kills):
            window = [
                kill
                for kill in player_kills[index:]
                if float(kill["timestamp"]) - float(first["timestamp"])
                <= max(kill_window, 8.0)
            ]
            if len(window) < 2:
                continue
            add_candidate(
                candidates,
                round_number=round_number,
                kind="multi_kill",
                reason=f"{killer} {len(window)}K sequence",
                score=4 + len(window) * 4,
                start=float(window[0]["timestamp"]),
                end=float(window[-1]["timestamp"]),
                events=window,
                winner=winner,
            )

    last_kill = kills[-1]
    last_kill_timestamp = float(last_kill["timestamp"])
    if round_end and round_end - last_kill_timestamp <= 8.0:
        add_candidate(
            candidates,
            round_number=round_number,
            kind="round_decider",
            reason="last kill before round_end",
            score=8,
            start=last_kill_timestamp,
            end=round_end,
            events=[last_kill]
            + [event for event in events if event.get("type") == "round_end"],
            winner=winner,
            includes_round_end=True,
        )

    candidates.extend(
        build_clutch_candidate(
            round_number=round_number,
            events=events,
            kills=kills,
            winner=winner,
            round_end=round_end,
        )
    )
    return candidates


def round_video_duration(events: list[dict[str, Any]]) -> float:
    for event in events:
        clip_start = event.get("clip_start")
        clip_end = event.get("clip_end")
        if isinstance(clip_start, (int, float)) and isinstance(clip_end, (int, float)):
            duration = float(clip_end) - float(clip_start)
            if duration > 0:
                return duration
    _, round_end = collect_round_bounds(events)
    return round_end


def round_clip_start(events: list[dict[str, Any]]) -> float | None:
    for event in events:
        clip_start = event.get("clip_start")
        if isinstance(clip_start, (int, float)):
            return float(clip_start)
    return None


def source_round_start(events: list[dict[str, Any]]) -> float | None:
    for event in events:
        if event.get("type") != "round_start":
            continue
        source_timestamp = event.get("source_timestamp")
        if isinstance(source_timestamp, (int, float)):
            return float(source_timestamp)
    return None


def padded_bounds(
    candidate: dict[str, Any],
    *,
    pre_padding: float,
    post_padding: float,
    round_end_padding: float,
    min_duration: float,
    max_duration: float,
    end_limit: float,
) -> tuple[float, float]:
    clip_start = max(0.0, float(candidate["start"]) - pre_padding)
    kill_timestamps = [
        float(event["timestamp"])
        for event in candidate.get("events", [])
        if event.get("type") == "kill" and isinstance(event.get("timestamp"), (int, float))
    ]
    if kill_timestamps:
        last_kill_timestamp = max(kill_timestamps)
        candidate["last_kill_timestamp"] = round(last_kill_timestamp, 3)
        clip_end = last_kill_timestamp + post_padding
    else:
        extra = round_end_padding if candidate.get("includes_round_end") else 0.0
        clip_end = float(candidate["end"]) + post_padding + extra

    clip_end = min(max(clip_end, clip_start), end_limit)
    available_duration = max(0.0, end_limit)
    target_min_duration = min(min_duration, available_duration)
    if clip_end - clip_start < target_min_duration:
        missing = target_min_duration - (clip_end - clip_start)
        before = min(missing / 2, clip_start)
        clip_start -= before
        missing -= before
        after = min(missing, end_limit - clip_end)
        clip_end += after
        missing -= after
        clip_start = max(0.0, clip_start - missing)

    if clip_end - clip_start > max_duration:
        clip_start = max(0.0, clip_end - max_duration)
    return round(clip_start, 3), round(clip_end, 3)


def combine_component_scores(component_scores: dict[str, float]) -> float:
    values = sorted((float(value) for value in component_scores.values()), reverse=True)
    if not values:
        return 0.0
    return round(values[0] + sum(values[1:]) * 0.35 + max(0, len(values) - 1) * 2, 3)


def merge_two_candidates(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    merged = dict(left)
    component_scores: dict[str, float] = {}
    for candidate in (left, right):
        component_values = candidate.get(
            "component_scores",
            {candidate["kind"]: candidate["score"]},
        )
        for kind, score in component_values.items():
            component_scores[kind] = max(float(score), component_scores.get(kind, float("-inf")))

    merged_kinds = sorted(component_scores)
    merged["kind"] = "merged" if len(merged_kinds) > 1 else merged_kinds[0]
    merged["reason"] = (
        f"merged nearby highlights: {', '.join(merged_kinds)}"
        if len(merged_kinds) > 1
        else f"merged nearby {merged_kinds[0]} candidates"
    )
    merged["component_scores"] = component_scores
    merged["score"] = combine_component_scores(component_scores)
    merged["start"] = min(float(left["start"]), float(right["start"]))
    merged["end"] = max(float(left["end"]), float(right["end"]))
    merged["clip_start"] = min(float(left["clip_start"]), float(right["clip_start"]))
    merged["clip_end"] = max(float(left["clip_end"]), float(right["clip_end"]))
    merged["includes_round_end"] = bool(
        left.get("includes_round_end") or right.get("includes_round_end")
    )
    merged["events"] = summarize_events(
        list(left.get("events", [])) + list(right.get("events", []))
    )
    merged["merged_count"] = int(left.get("merged_count", 1)) + int(
        right.get("merged_count", 1)
    )
    merged["merged_kinds"] = merged_kinds
    kill_timestamps = [
        float(event["timestamp"])
        for event in merged["events"]
        if event.get("type") == "kill" and isinstance(event.get("timestamp"), (int, float))
    ]
    if kill_timestamps:
        merged["last_kill_timestamp"] = round(max(kill_timestamps), 3)
    return merged


def merge_nearby_candidates(
    candidates: list[dict[str, Any]],
    *,
    merge_gap: float,
    max_merged_duration: float,
) -> list[dict[str, Any]]:
    if merge_gap < 0:
        return candidates
    by_round: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        by_round[int(candidate["round_number"])].append(candidate)

    result: list[dict[str, Any]] = []
    for round_number in sorted(by_round):
        round_candidates = sorted(
            by_round[round_number],
            key=lambda item: (
                float(item["clip_start"]),
                float(item["clip_end"]),
                -float(item["score"]),
            ),
        )
        current: dict[str, Any] | None = None
        for candidate in round_candidates:
            if current is None:
                current = dict(candidate)
                current.setdefault("merged_count", 1)
                current.setdefault("merged_kinds", [candidate["kind"]])
                continue

            gap = float(candidate["clip_start"]) - float(current["clip_end"])
            merged_start = min(float(current["clip_start"]), float(candidate["clip_start"]))
            merged_end = max(float(current["clip_end"]), float(candidate["clip_end"]))
            if gap <= merge_gap and merged_end - merged_start <= max_merged_duration:
                current = merge_two_candidates(current, candidate)
            else:
                result.append(current)
                current = dict(candidate)
                current.setdefault("merged_count", 1)
                current.setdefault("merged_kinds", [candidate["kind"]])
        if current is not None:
            result.append(current)
    return result


def candidate_key(candidate: dict[str, Any]) -> tuple[float, int, float, float]:
    kill_count = len(
        {
            event_identity(event)
            for event in candidate.get("events", [])
            if event.get("type") == "kill"
        }
    )
    duration = float(candidate["clip_end"]) - float(candidate["clip_start"])
    return (
        float(candidate["score"]),
        kill_count,
        -duration,
        -float(candidate["clip_start"]),
    )


def select_best_per_round(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best_by_round: dict[int, dict[str, Any]] = {}
    for candidate in candidates:
        round_number = int(candidate["round_number"])
        current = best_by_round.get(round_number)
        if current is None or candidate_key(candidate) > candidate_key(current):
            best_by_round[round_number] = candidate
    return [best_by_round[round_number] for round_number in sorted(best_by_round)]


def select_top_candidates(candidates: list[dict[str, Any]], top_n: int) -> list[dict[str, Any]]:
    return sorted(candidates, key=candidate_key, reverse=True)[:top_n]


def default_reel_output(video_output: Path) -> Path:
    for parent in [video_output, *video_output.parents]:
        match = re.match(r"map(\d+)(?:_|$)", parent.name, re.IGNORECASE)
        if match:
            return video_output / f"highlight_map{int(match.group(1))}.mp4"
    return video_output / "highlight_reel.mp4"


def run_ffmpeg(
    video: Path,
    clip_start: float,
    clip_end: float,
    output_path: Path,
    overwrite: bool,
) -> None:
    command = [
        "ffmpeg",
        "-y" if overwrite else "-n",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{clip_start:.3f}",
        "-i",
        str(video),
        "-t",
        f"{max(0.0, clip_end - clip_start):.3f}",
        "-c",
        "copy",
        str(output_path),
    ]
    subprocess.run(command, check=True)


def run_ffmpeg_concat(
    video_paths: list[Path],
    output_path: Path,
    overwrite: bool,
) -> None:
    concat_list = output_path.with_suffix(output_path.suffix + ".concat.txt")
    with concat_list.open("w", encoding="utf-8") as handle:
        for video_path in video_paths:
            escaped = str(video_path.resolve()).replace("'", "'\\''")
            handle.write(f"file '{escaped}'\n")

    command = [
        "ffmpeg",
        "-y" if overwrite else "-n",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list),
        "-c",
        "copy",
        str(output_path),
    ]
    try:
        subprocess.run(command, check=True)
    finally:
        concat_list.unlink(missing_ok=True)


def clean_output_dir(video_output: Path, reel_output: Path) -> int:
    removed = 0
    for path in video_output.glob("highlight_*.mp4"):
        if path.is_file():
            path.unlink()
            removed += 1
    if reel_output.exists() and reel_output.is_file():
        reel_output.unlink()
        removed += 1
    return removed


def main() -> int:
    args = parse_args()
    if not args.round_video_dir.exists():
        print(f"[ERROR] Round video dir not found: {args.round_video_dir}", file=sys.stderr)
        return 1
    if not args.round_log_dir.exists():
        print(f"[ERROR] Round log dir not found: {args.round_log_dir}", file=sys.stderr)
        return 1
    if args.top_n < 1:
        print("[ERROR] --top-n must be 1 or greater", file=sys.stderr)
        return 1

    log_paths = sorted(args.round_log_dir.glob("round*.log"))
    events_by_log = {path: read_jsonl(path) for path in log_paths}
    candidates: list[dict[str, Any]] = []
    for log_index, log_path in enumerate(log_paths):
        round_number = parse_round_number(log_path)
        if round_number is None:
            continue
        video_path = args.round_video_dir / f"round{round_number:02d}.mp4"
        if not video_path.exists():
            print(f"[WARN] Missing round video for {log_path.name}: {video_path}", file=sys.stderr)
            continue

        events = events_by_log[log_path]
        video_duration = round_video_duration(events)
        if video_duration <= 0:
            print(f"[WARN] Cannot determine round video duration: {log_path}", file=sys.stderr)
            continue
        end_limit = video_duration
        if log_index + 1 < len(log_paths):
            current_clip_start = round_clip_start(events)
            next_start = source_round_start(events_by_log[log_paths[log_index + 1]])
            if current_clip_start is not None and next_start is not None:
                next_start_in_video = next_start - current_clip_start
                if next_start_in_video > 0:
                    end_limit = min(end_limit, next_start_in_video)

        for candidate in build_candidates(round_number, events, args.kill_window):
            clip_start, clip_end = padded_bounds(
                candidate,
                pre_padding=args.pre_padding,
                post_padding=args.post_padding,
                round_end_padding=args.round_end_padding,
                min_duration=args.min_duration,
                max_duration=args.max_duration,
                end_limit=end_limit,
            )
            candidate["clip_start"] = clip_start
            candidate["clip_end"] = clip_end
            candidate["round_video_duration"] = round(video_duration, 3)
            candidate["highlight_end_limit"] = round(end_limit, 3)
            candidate["round_video"] = str(video_path)
            candidates.append(candidate)

    if not candidates:
        print("[ERROR] No highlight candidates found", file=sys.stderr)
        return 1

    merged_candidates = merge_nearby_candidates(
        candidates,
        merge_gap=args.merge_gap,
        max_merged_duration=args.max_merged_duration,
    )
    round_representatives = select_best_per_round(merged_candidates)
    ranked_representatives = sorted(
        round_representatives,
        key=candidate_key,
        reverse=True,
    )
    for candidate_rank, candidate in enumerate(ranked_representatives, 1):
        candidate["candidate_rank"] = candidate_rank

    candidate_manifest_output = (
        args.candidate_manifest_output
        or args.manifest_output.with_name("candidate_manifest.json")
    )
    candidate_manifest_output.parent.mkdir(parents=True, exist_ok=True)
    with candidate_manifest_output.open("w", encoding="utf-8") as handle:
        json.dump(ranked_representatives, handle, ensure_ascii=False, indent=2)

    selected = ranked_representatives[: args.top_n]
    for score_rank, candidate in enumerate(selected, 1):
        candidate["score_rank"] = score_rank
    selected = sorted(
        selected,
        key=lambda item: (
            int(item["round_number"]),
            float(item["clip_start"]),
            float(item["clip_end"]),
        ),
    )

    args.video_output.mkdir(parents=True, exist_ok=True)
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    reel_output = args.reel_output or default_reel_output(args.video_output)
    if not args.no_reel:
        reel_output.parent.mkdir(parents=True, exist_ok=True)
    if args.clean_output:
        removed = clean_output_dir(args.video_output, reel_output)
        print(f"[INFO] Removed {removed} existing highlight video(s)")

    print(
        f"[INFO] Extracting {len(selected)} highlight clip(s) from "
        f"{len(candidates)} raw candidate(s), {len(merged_candidates)} merged candidate(s), "
        f"and {len(round_representatives)} round representative(s)"
    )
    manifest: list[dict[str, Any]] = []
    extracted_videos: list[Path] = []
    for index, candidate in enumerate(selected, 1):
        output_path = args.video_output / (
            f"highlight_{index:03d}_r{int(candidate['round_number']):02d}.mp4"
        )
        run_ffmpeg(
            Path(candidate["round_video"]),
            float(candidate["clip_start"]),
            float(candidate["clip_end"]),
            output_path,
            args.overwrite,
        )
        item = dict(candidate)
        item["rank"] = index
        item["output_video"] = str(output_path)
        manifest.append(item)
        extracted_videos.append(output_path)
        print(
            f"[INFO] #{index:03d} R{int(candidate['round_number']):02d} "
            f"{candidate['kind']} score={candidate['score']} "
            f"{candidate['clip_start']:.3f}-{candidate['clip_end']:.3f}s -> {output_path.name}"
        )

    if not args.no_reel and extracted_videos:
        run_ffmpeg_concat(extracted_videos, reel_output, args.overwrite)
        for item in manifest:
            item["reel_video"] = str(reel_output)
        print(f"[INFO] Highlight reel -> {reel_output}")

    with args.manifest_output.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(f"[INFO] Candidate manifest -> {candidate_manifest_output}")
    print(f"[SUCCESS] Hybrid highlight extraction complete: {args.manifest_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
