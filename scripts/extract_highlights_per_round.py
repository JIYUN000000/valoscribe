#!/usr/bin/env python3
"""Extract exactly one transcript-backed highlight for every round."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_highlights_hybrid as hybrid  # noqa: E402
import prepare_highlight_transcripts as highlight_stt  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create exactly one transcript-backed highlight per round."
    )
    parser.add_argument("--round-video-dir", required=True, type=Path)
    parser.add_argument("--round-log-dir", required=True, type=Path)
    parser.add_argument("--round-transcript-dir", required=True, type=Path)
    parser.add_argument("--video-output", required=True, type=Path)
    parser.add_argument("--manifest-output", required=True, type=Path)
    parser.add_argument("--transcript-output-dir", required=True, type=Path)
    parser.add_argument("--candidate-manifest-output", type=Path, default=None)
    parser.add_argument("--pre-padding", type=float, default=8.0)
    parser.add_argument("--post-padding", type=float, default=8.0)
    parser.add_argument("--round-end-padding", type=float, default=3.0)
    parser.add_argument("--kill-window", type=float, default=6.0)
    parser.add_argument("--min-duration", type=float, default=16.0)
    parser.add_argument("--max-duration", type=float, default=45.0)
    parser.add_argument("--merge-gap", type=float, default=6.0)
    parser.add_argument("--max-merged-duration", type=float, default=45.0)
    parser.add_argument("--reel-output", type=Path, default=None)
    parser.add_argument("--no-reel", action="store_true")
    parser.add_argument("--clean-output", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL {path}:{line_number}: {exc}") from exc
            if isinstance(value, dict):
                rows.append(value)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def highlight_stem(round_number: int) -> str:
    return f"highlight_{round_number:03d}_r{round_number:02d}"


def nonempty_segments(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row in rows:
        start = row.get("start")
        end = row.get("end")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        if float(end) < float(start):
            continue
        if not str(row.get("text_raw", row.get("text", ""))).strip():
            continue
        result.append(row)
    return result


def interval_distance(
    segment: dict[str, Any], anchor_start: float, anchor_end: float
) -> float:
    start = float(segment["start"])
    end = float(segment["end"])
    if end < anchor_start:
        return anchor_start - end
    if start > anchor_end:
        return start - anchor_end
    return 0.0


def best_kill_window(
    kills: list[dict[str, Any]], window_seconds: float
) -> list[dict[str, Any]]:
    best: list[dict[str, Any]] = []
    for index, first in enumerate(kills):
        first_time = float(first["timestamp"])
        current = [
            kill
            for kill in kills[index:]
            if float(kill["timestamp"]) - first_time <= window_seconds
        ]
        if not current:
            continue
        current_span = float(current[-1]["timestamp"]) - first_time
        best_span = (
            float(best[-1]["timestamp"]) - float(best[0]["timestamp"])
            if best
            else math.inf
        )
        if len(current) > len(best) or (
            len(current) == len(best) and current_span < best_span
        ):
            best = current
    return best


def clamp_fallback_bounds(
    *,
    anchor_start: float,
    anchor_end: float,
    segment_start: float,
    segment_end: float,
    end_limit: float,
    pre_padding: float,
    post_padding: float,
    min_duration: float,
    max_duration: float,
) -> tuple[float, float]:
    """Keep the chosen commentary segment and event anchor whenever possible."""
    required_start = min(anchor_start, segment_start)
    required_end = max(anchor_end, segment_end)
    start = max(0.0, min(anchor_start - pre_padding, segment_start))
    end = min(end_limit, max(anchor_end + post_padding, segment_end))

    target_min = min(min_duration, end_limit)
    if end - start < target_min:
        missing = target_min - (end - start)
        before = min(missing / 2.0, start)
        start -= before
        missing -= before
        after = min(missing, end_limit - end)
        end += after
        missing -= after
        start = max(0.0, start - missing)

    if end - start > max_duration:
        if required_end - required_start <= max_duration:
            slack = max_duration - (required_end - required_start)
            start = max(0.0, required_start - slack / 2.0)
            end = min(end_limit, start + max_duration)
            start = max(0.0, end - max_duration)
        else:
            # A distant commentary segment is more useful as a training target
            # than an event-only clip with no fully contained speech.
            start = max(0.0, segment_end - max_duration)
            end = min(end_limit, max(segment_end, start + max_duration))
            start = max(0.0, end - max_duration)

    start = min(start, segment_start)
    end = max(end, segment_end)
    start = max(0.0, start)
    end = min(end_limit, end)
    if segment_start < start or segment_end > end:
        raise ValueError("Cannot fit the chosen STT segment inside fallback bounds")
    if end <= start:
        raise ValueError("Fallback clip has non-positive duration")
    return round(start, 3), round(end, 3)


def fallback_candidate(
    *,
    round_number: int,
    events: list[dict[str, Any]],
    transcripts: list[dict[str, Any]],
    video_path: Path,
    video_duration: float,
    end_limit: float,
    args: argparse.Namespace,
) -> dict[str, Any]:
    segments = nonempty_segments(transcripts)
    if not segments:
        raise ValueError(
            f"Round {round_number} has no non-empty STT segment; "
            "a supervised highlight target cannot be created"
        )

    kills = hybrid.kill_events(events)
    evidence: list[dict[str, Any]] = []
    if kills:
        evidence = best_kill_window(kills, args.kill_window)
        anchor_start = float(evidence[0]["timestamp"])
        anchor_end = float(evidence[-1]["timestamp"])
        segment = max(
            segments,
            key=lambda row: (
                -interval_distance(row, anchor_start, anchor_end),
                float(row.get("avg_logprob", -100.0)),
                len(str(row.get("text_raw", ""))),
            ),
        )
        kind = "kill_density_fallback"
        reason = f"fallback: {len(evidence)} kill(s) in {args.kill_window:g}s"
        score = round(2.0 + len(evidence) * 2.0, 3)
    else:
        segment = max(
            segments,
            key=lambda row: (
                float(row.get("avg_logprob", -100.0)),
                -float(row.get("no_speech_prob", 1.0)),
                len(str(row.get("text_raw", ""))),
            ),
        )
        anchor_start = float(segment["start"])
        anchor_end = float(segment["end"])
        kind = "commentary_fallback"
        reason = "fallback: no eligible event candidate; strongest STT segment"
        score = 1.0

    clip_start, clip_end = clamp_fallback_bounds(
        anchor_start=anchor_start,
        anchor_end=anchor_end,
        segment_start=float(segment["start"]),
        segment_end=float(segment["end"]),
        end_limit=end_limit,
        pre_padding=args.pre_padding,
        post_padding=args.post_padding,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
    )
    nearby_events = [
        event
        for event in events
        if (timestamp := hybrid.event_time(event)) is not None
        and clip_start <= timestamp <= clip_end
    ]
    return {
        "round_number": round_number,
        "kind": kind,
        "reason": reason,
        "score": score,
        "component_scores": {kind: score},
        "start": round(anchor_start, 3),
        "end": round(anchor_end, 3),
        "winner": hybrid.round_winner(events),
        "includes_round_end": any(
            event.get("type") == "round_end" for event in nearby_events
        ),
        "events": hybrid.summarize_events(evidence or nearby_events),
        "clip_start": clip_start,
        "clip_end": clip_end,
        "round_video_duration": round(video_duration, 3),
        "highlight_end_limit": round(end_limit, 3),
        "round_video": str(video_path),
        "fallback": True,
    }


def normal_candidate(
    *,
    round_number: int,
    events: list[dict[str, Any]],
    transcript_path: Path,
    video_path: Path,
    video_duration: float,
    end_limit: float,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    candidates: list[dict[str, Any]] = []
    for candidate in hybrid.build_candidates(round_number, events, args.kill_window):
        clip_start, clip_end = hybrid.padded_bounds(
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
        candidate["fallback"] = False
        candidates.append(candidate)

    merged = hybrid.merge_nearby_candidates(
        candidates,
        merge_gap=args.merge_gap,
        max_merged_duration=args.max_merged_duration,
    )
    for candidate in sorted(merged, key=hybrid.candidate_key, reverse=True):
        if highlight_stt.derive_transcript(candidate, transcript_path)["valid"]:
            return candidate
    return None


def clean_outputs(
    video_output: Path, transcript_output: Path, reel_output: Path
) -> int:
    removed = 0
    for directory, pattern in (
        (video_output, "highlight_*.mp4"),
        (transcript_output, "highlight_*.jsonl"),
    ):
        if not directory.exists():
            continue
        for path in directory.glob(pattern):
            path.unlink()
            removed += 1
    for path in (transcript_output / "transcript_manifest.json", reel_output):
        if path.is_file():
            path.unlink()
            removed += 1
    return removed


def validate_round_sets(
    videos: dict[int, Path], log_dir: Path, transcript_dir: Path
) -> list[int]:
    if not videos:
        raise ValueError("No roundXX.mp4 files found")
    rounds = sorted(videos)
    expected = list(range(1, rounds[-1] + 1))
    if rounds != expected:
        raise ValueError(f"Round videos are not continuous: found={rounds}")
    missing = []
    for round_number in rounds:
        for path in (
            log_dir / f"round{round_number:02d}.log",
            transcript_dir / f"round{round_number:02d}.jsonl",
        ):
            if not path.is_file():
                missing.append(str(path))
    if missing:
        raise FileNotFoundError("Missing round inputs: " + ", ".join(missing))
    return rounds


def main() -> int:
    args = parse_args()
    for path, label in (
        (args.round_video_dir, "Round video directory"),
        (args.round_log_dir, "Round log directory"),
        (args.round_transcript_dir, "Round transcript directory"),
    ):
        if not path.is_dir():
            print(f"[ERROR] {label} not found: {path}", file=sys.stderr)
            return 1
    if args.min_duration <= 0 or args.max_duration < args.min_duration:
        print("[ERROR] Invalid duration limits", file=sys.stderr)
        return 1

    videos = {
        round_number: path
        for path in sorted(args.round_video_dir.glob("round*.mp4"))
        if (round_number := hybrid.parse_round_number(path)) is not None
    }
    try:
        rounds = validate_round_sets(
            videos, args.round_log_dir, args.round_transcript_dir
        )
        plans: list[tuple[dict[str, Any], Path, dict[str, Any]]] = []
        for round_number in rounds:
            video_path = videos[round_number]
            log_path = args.round_log_dir / f"round{round_number:02d}.log"
            transcript_path = (
                args.round_transcript_dir / f"round{round_number:02d}.jsonl"
            )
            events = read_jsonl(log_path)
            transcript_rows = read_jsonl(transcript_path)
            video_duration = hybrid.round_video_duration(events)
            if video_duration <= 0:
                raise ValueError(f"Cannot determine duration for {video_path}")
            transcript_end = max(
                (
                    float(row["end"])
                    for row in transcript_rows
                    if isinstance(row.get("end"), (int, float))
                ),
                default=0.0,
            )
            end_limit = max(video_duration, transcript_end)
            candidate = normal_candidate(
                round_number=round_number,
                events=events,
                transcript_path=transcript_path,
                video_path=video_path,
                video_duration=video_duration,
                end_limit=end_limit,
                args=args,
            )
            if candidate is None:
                candidate = fallback_candidate(
                    round_number=round_number,
                    events=events,
                    transcripts=transcript_rows,
                    video_path=video_path,
                    video_duration=video_duration,
                    end_limit=end_limit,
                    args=args,
                )
            plans.append((candidate, transcript_path, {}))

        ranked = sorted(plans, key=lambda plan: hybrid.candidate_key(plan[0]), reverse=True)
        score_ranks = {
            int(candidate["round_number"]): rank
            for rank, (candidate, _, _) in enumerate(ranked, 1)
        }
        manifest: list[dict[str, Any]] = []
        transcript_manifest: list[dict[str, Any]] = []
        for candidate, transcript_path, _ in plans:
            round_number = int(candidate["round_number"])
            stem = highlight_stem(round_number)
            output_video = args.video_output / f"{stem}.mp4"
            output_transcript = args.transcript_output_dir / f"{stem}.jsonl"
            derived = highlight_stt.derive_transcript(
                candidate,
                transcript_path,
                highlight_id=stem,
                output_video=str(output_video),
            )
            if not derived["valid"]:
                raise ValueError(f"Round {round_number} has an empty highlight target")
            item = dict(candidate)
            item.update(
                {
                    "rank": round_number,
                    "score_rank": score_ranks[round_number],
                    "output_video": str(output_video),
                    "transcript": str(output_transcript),
                    "transcript_path": str(output_transcript),
                    "transcript_source": "map_split",
                    "included_segment_count": len(derived["segments"]),
                    "excluded_boundary_segment_count": len(
                        derived["excluded_boundary_segments"]
                    ),
                    "excluded_boundary_segments": derived[
                        "excluded_boundary_segments"
                    ],
                    "target_raw": derived["target_raw"],
                    "target_high_conf": derived["target_high_conf"],
                }
            )
            manifest.append(item)
            transcript_manifest.append(
                {
                    "highlight_id": stem,
                    "rank": round_number,
                    "score_rank": score_ranks[round_number],
                    "round_number": round_number,
                    "video": str(output_video),
                    "transcript": str(output_transcript),
                    "clip_start": candidate["clip_start"],
                    "clip_end": candidate["clip_end"],
                    "target_raw": derived["target_raw"],
                    "target_high_conf": derived["target_high_conf"],
                }
            )
            plans[round_number - 1] = (candidate, transcript_path, derived)
            print(
                f"[PLAN] R{round_number:02d} {candidate['kind']} "
                f"{candidate['clip_start']:.3f}-{candidate['clip_end']:.3f}s "
                f"segments={len(derived['segments'])} -> {output_video.name}"
            )

        if len(manifest) != len(rounds) or {
            int(item["round_number"]) for item in manifest
        } != set(rounds):
            raise ValueError("Final manifest does not cover every round exactly once")
    except (OSError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"[DRY-RUN] Validated {len(rounds)} one-per-round highlight(s)")
        return 0

    args.video_output.mkdir(parents=True, exist_ok=True)
    args.transcript_output_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    reel_output = args.reel_output or hybrid.default_reel_output(args.video_output)
    if args.clean_output:
        print(
            f"[INFO] Removed {clean_outputs(args.video_output, args.transcript_output_dir, reel_output)} "
            "existing highlight output(s)"
        )

    output_videos: list[Path] = []
    for candidate, _, derived in plans:
        round_number = int(candidate["round_number"])
        stem = highlight_stem(round_number)
        output_video = args.video_output / f"{stem}.mp4"
        output_transcript = args.transcript_output_dir / f"{stem}.jsonl"
        hybrid.run_ffmpeg(
            Path(candidate["round_video"]),
            float(candidate["clip_start"]),
            float(candidate["clip_end"]),
            output_video,
            args.overwrite,
        )
        write_jsonl(output_transcript, derived["segments"])
        output_videos.append(output_video)

    if not args.no_reel:
        reel_output.parent.mkdir(parents=True, exist_ok=True)
        hybrid.run_ffmpeg_concat(output_videos, reel_output, args.overwrite)
        for item in manifest:
            item["reel_video"] = str(reel_output)

    candidate_output = args.candidate_manifest_output or args.manifest_output.with_name(
        "candidate_manifest.json"
    )
    write_json(candidate_output, sorted(manifest, key=lambda item: item["score_rank"]))
    write_json(args.manifest_output, manifest)
    write_json(
        args.transcript_output_dir / "transcript_manifest.json", transcript_manifest
    )
    print(
        f"[SUCCESS] Extracted exactly one highlight for each of {len(rounds)} rounds: "
        f"{args.manifest_output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
