#!/usr/bin/env python3
"""Select transcript-backed highlights, retry missing STT, and backfill by score."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Choose the top transcript-backed round representatives, retry empty "
            "rounds without VAD, and backfill from lower-ranked candidates."
        )
    )
    parser.add_argument("--candidate-manifest", required=True, type=Path)
    parser.add_argument("--round-transcript-dir", required=True, type=Path)
    parser.add_argument("--round-video-dir", required=True, type=Path)
    parser.add_argument("--round-log-dir", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--video-output", required=True, type=Path)
    parser.add_argument("--manifest-output", required=True, type=Path)
    parser.add_argument("--transcript-output-dir", required=True, type=Path)
    parser.add_argument("--retry-transcript-dir", type=Path, default=None)
    parser.add_argument("--top-n", type=int, default=18)
    parser.add_argument("--model", default="large-v3")
    parser.add_argument("--language", default="ko")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compute-type", default="default")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument(
        "--retry-empty-stt",
        dest="retry_empty_stt",
        action="store_true",
        default=False,
        help="Retry blocking empty rounds with VAD disabled (disabled by default).",
    )
    parser.add_argument(
        "--no-retry-empty-stt",
        dest="retry_empty_stt",
        action="store_false",
    )
    parser.add_argument("--reel-output", type=Path, default=None)
    parser.add_argument("--no-reel", action="store_true")
    parser.add_argument("--clean-output", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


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


def fully_contained(
    segment_start: float,
    segment_end: float,
    clip_start: float,
    clip_end: float,
) -> bool:
    return segment_start >= clip_start and segment_end <= clip_end


def overlaps(
    segment_start: float,
    segment_end: float,
    clip_start: float,
    clip_end: float,
) -> bool:
    return segment_end > clip_start and segment_start < clip_end


def convert_words(
    words: list[dict[str, Any]],
    *,
    clip_start: float,
) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for word in words:
        start = word.get("start")
        end = word.get("end")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        item = dict(word)
        item["round_start"] = round(float(start), 3)
        item["round_end"] = round(float(end), 3)
        item["start"] = round(float(start) - clip_start, 3)
        item["end"] = round(float(end) - clip_start, 3)
        converted.append(item)
    return converted


def convert_segment(
    source: dict[str, Any],
    *,
    segment_id: int,
    clip_start: float,
    highlight_id: str,
    output_video: str,
) -> dict[str, Any]:
    round_start = float(source["start"])
    round_end = float(source["end"])
    record = dict(source)
    source_clip_start = record.pop("clip_start", None)
    source_clip_end = record.pop("clip_end", None)
    if source_clip_start is not None:
        record["source_round_clip_start"] = source_clip_start
    if source_clip_end is not None:
        record["source_round_clip_end"] = source_clip_end
    record["segment_id"] = segment_id
    record["source_segment_id"] = source.get("source_segment_id", source.get("segment_id"))
    record["highlight_id"] = highlight_id
    record["highlight_video"] = output_video
    record["round_start"] = round(round_start, 3)
    record["round_end"] = round(round_end, 3)
    record["start"] = round(round_start - clip_start, 3)
    record["end"] = round(round_end - clip_start, 3)
    words = source.get("words")
    if isinstance(words, list):
        record["words"] = convert_words(words, clip_start=clip_start)
    return record


def derive_transcript(
    candidate: dict[str, Any],
    transcript_path: Path,
    *,
    highlight_id: str = "",
    output_video: str = "",
) -> dict[str, Any]:
    clip_start = float(candidate["clip_start"])
    clip_end = float(candidate["clip_end"])
    included: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for source in read_jsonl(transcript_path):
        start = source.get("start")
        end = source.get("end")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        start = float(start)
        end = float(end)
        if fully_contained(start, end, clip_start, clip_end):
            included.append(
                convert_segment(
                    source,
                    segment_id=len(included),
                    clip_start=clip_start,
                    highlight_id=highlight_id,
                    output_video=output_video,
                )
            )
        elif overlaps(start, end, clip_start, clip_end):
            excluded.append(
                {
                    "source_segment_id": source.get(
                        "source_segment_id", source.get("segment_id")
                    ),
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "text_raw": source.get("text_raw", ""),
                    "reason": "crosses_highlight_boundary",
                }
            )

    target_raw = " ".join(
        str(segment.get("text_raw", "")).strip()
        for segment in included
        if str(segment.get("text_raw", "")).strip()
    )
    target_high_conf = " ".join(
        str(segment.get("text", "")).strip()
        for segment in included
        if str(segment.get("text", "")).strip()
    )
    return {
        "segments": included,
        "excluded_boundary_segments": excluded,
        "target_raw": target_raw,
        "target_high_conf": target_high_conf,
        "valid": bool(target_raw or target_high_conf),
    }


def find_blocking_empty_rounds(
    candidates: list[dict[str, Any]],
    *,
    transcript_dir: Path,
    top_n: int,
) -> list[int]:
    valid_count = 0
    empty_rounds: list[int] = []
    for candidate in candidates:
        round_number = int(candidate["round_number"])
        transcript_path = transcript_dir / f"round{round_number:02d}.jsonl"
        if not transcript_path.is_file():
            empty_rounds.append(round_number)
        elif derive_transcript(candidate, transcript_path)["valid"]:
            valid_count += 1
        else:
            empty_rounds.append(round_number)
        if valid_count >= top_n:
            break
    return sorted(set(empty_rounds))


def retry_round_transcripts(args: argparse.Namespace, rounds: list[int]) -> None:
    if not rounds:
        return
    retry_dir = retry_transcript_dir(args)
    command = [
        sys.executable,
        str(Path(__file__).with_name("transcribe_rounds.py")),
        "--round-video-dir",
        str(args.round_video_dir),
        "--metadata",
        str(args.metadata),
        "--output-dir",
        str(retry_dir),
        "--round-log-dir",
        str(args.round_log_dir),
        "--model",
        args.model,
        "--language",
        args.language,
        "--device",
        args.device,
        "--compute-type",
        args.compute_type,
        "--beam-size",
        str(args.beam_size),
        "--no-vad-filter",
        "--overwrite",
    ]
    for round_number in rounds:
        command.extend(["--round", str(round_number)])
    print(
        "[STEP] Retrying empty transcript round(s) without VAD: "
        + ", ".join(f"R{round_number:02d}" for round_number in rounds)
    )
    subprocess.run(command, check=True)


def retry_transcript_dir(args: argparse.Namespace) -> Path:
    return args.retry_transcript_dir or (
        args.round_transcript_dir.parent / "rounds_no_vad_retry"
    )


def preferred_transcript_path(args: argparse.Namespace, round_number: int) -> tuple[Path, str]:
    if args.retry_empty_stt:
        retry_path = retry_transcript_dir(args) / f"round{round_number:02d}.jsonl"
        if retry_path.is_file():
            return retry_path, "round_no_vad_retry"
    return args.round_transcript_dir / f"round{round_number:02d}.jsonl", "map_split"


def select_transcript_backed_candidates(
    args: argparse.Namespace,
    candidates: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], Path, str]]:
    selected: list[tuple[dict[str, Any], Path, str]] = []
    for candidate in candidates:
        round_number = int(candidate["round_number"])
        transcript_path, source = preferred_transcript_path(args, round_number)
        if not transcript_path.is_file():
            continue
        if not derive_transcript(candidate, transcript_path)["valid"]:
            continue
        selected.append((candidate, transcript_path, source))
        if len(selected) >= args.top_n:
            break
    return selected


def run_ffmpeg_clip(
    video: Path,
    clip_start: float,
    clip_end: float,
    output: Path,
    *,
    overwrite: bool,
) -> None:
    subprocess.run(
        [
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
            f"{clip_end - clip_start:.3f}",
            "-c",
            "copy",
            str(output),
        ],
        check=True,
    )


def run_ffmpeg_concat(videos: list[Path], output: Path, *, overwrite: bool) -> None:
    concat_path = output.with_suffix(output.suffix + ".concat.txt")
    with concat_path.open("w", encoding="utf-8") as handle:
        for video in videos:
            escaped = str(video.resolve()).replace("'", "'\\''")
            handle.write(f"file '{escaped}'\n")
    try:
        subprocess.run(
            [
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
                str(concat_path),
                "-c",
                "copy",
                str(output),
            ],
            check=True,
        )
    finally:
        concat_path.unlink(missing_ok=True)


def default_reel_output(video_output: Path) -> Path:
    for parent in (video_output, *video_output.parents):
        if parent.name.startswith("map"):
            map_number = parent.name[3:].split("_", 1)[0]
            if map_number.isdigit():
                return video_output / f"highlight_map{int(map_number)}.mp4"
    return video_output / "highlight_reel.mp4"


def clean_outputs(args: argparse.Namespace, reel_output: Path) -> int:
    removed = 0
    for directory, pattern in (
        (args.video_output, "highlight_*.mp4"),
        (args.transcript_output_dir, "highlight_*.jsonl"),
    ):
        if not directory.exists():
            continue
        for path in directory.glob(pattern):
            path.unlink()
            removed += 1
    if reel_output.is_file():
        reel_output.unlink()
        removed += 1
    return removed


def main() -> int:
    args = parse_args()
    for path, label in (
        (args.candidate_manifest, "Candidate manifest"),
        (args.round_transcript_dir, "Round transcript directory"),
        (args.round_video_dir, "Round video directory"),
        (args.round_log_dir, "Round log directory"),
        (args.metadata, "Metadata"),
    ):
        if not path.exists():
            print(f"[ERROR] {label} not found: {path}", file=sys.stderr)
            return 1
    if args.top_n < 1:
        print("[ERROR] --top-n must be 1 or greater", file=sys.stderr)
        return 1

    candidates = read_json(args.candidate_manifest)
    if not isinstance(candidates, list):
        print("[ERROR] Candidate manifest must be a JSON array", file=sys.stderr)
        return 1
    candidates = sorted(
        candidates,
        key=lambda item: int(item.get("candidate_rank", 10**9)),
    )

    if args.retry_empty_stt:
        empty_rounds = find_blocking_empty_rounds(
            candidates,
            transcript_dir=args.round_transcript_dir,
            top_n=args.top_n,
        )
        retry_round_transcripts(args, empty_rounds)

    selected = select_transcript_backed_candidates(args, candidates)
    if not selected:
        print("[ERROR] No transcript-backed highlight candidates found", file=sys.stderr)
        return 1
    if len(selected) < args.top_n:
        print(
            f"[WARN] Only {len(selected)} transcript-backed candidate(s) available; "
            f"requested {args.top_n}",
            file=sys.stderr,
        )

    selected.sort(
        key=lambda item: (
            int(item[0]["round_number"]),
            float(item[0]["clip_start"]),
        )
    )
    args.video_output.mkdir(parents=True, exist_ok=True)
    args.transcript_output_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    reel_output = args.reel_output or default_reel_output(args.video_output)
    if args.clean_output:
        print(f"[INFO] Removed {clean_outputs(args, reel_output)} existing output file(s)")

    manifest: list[dict[str, Any]] = []
    transcript_manifest: list[dict[str, Any]] = []
    videos: list[Path] = []
    for rank, (candidate, transcript_path, transcript_source) in enumerate(selected, 1):
        round_number = int(candidate["round_number"])
        stem = f"highlight_{rank:03d}_r{round_number:02d}"
        video_path = args.video_output / f"{stem}.mp4"
        transcript_output = args.transcript_output_dir / f"{stem}.jsonl"
        source_video = args.round_video_dir / f"round{round_number:02d}.mp4"
        if not source_video.is_file():
            print(f"[ERROR] Missing round video: {source_video}", file=sys.stderr)
            return 1
        run_ffmpeg_clip(
            source_video,
            float(candidate["clip_start"]),
            float(candidate["clip_end"]),
            video_path,
            overwrite=args.overwrite,
        )
        derived = derive_transcript(
            candidate,
            transcript_path,
            highlight_id=stem,
            output_video=str(video_path),
        )
        write_jsonl(transcript_output, derived["segments"])

        item = dict(candidate)
        item.update(
            {
                "rank": rank,
                "output_video": str(video_path),
                "transcript": str(transcript_output),
                "transcript_source": transcript_source,
                "included_segment_count": len(derived["segments"]),
                "excluded_boundary_segment_count": len(
                    derived["excluded_boundary_segments"]
                ),
                "target_raw": derived["target_raw"],
                "target_high_conf": derived["target_high_conf"],
            }
        )
        manifest.append(item)
        transcript_manifest.append(
            {
                "highlight_id": stem,
                "rank": rank,
                "candidate_rank": candidate.get("candidate_rank"),
                "round_number": round_number,
                "video": str(video_path),
                "transcript": str(transcript_output),
                "transcript_source": transcript_source,
                "clip_start": candidate["clip_start"],
                "clip_end": candidate["clip_end"],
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
        videos.append(video_path)
        print(
            f"[INFO] #{rank:03d} R{round_number:02d} "
            f"candidate_rank={candidate.get('candidate_rank')} "
            f"segments={len(derived['segments'])} source={transcript_source}"
        )

    if not args.no_reel:
        reel_output.parent.mkdir(parents=True, exist_ok=True)
        run_ffmpeg_concat(videos, reel_output, overwrite=args.overwrite)
        for item in manifest:
            item["reel_video"] = str(reel_output)

    write_json(args.manifest_output, manifest)
    write_json(args.transcript_output_dir / "transcript_manifest.json", transcript_manifest)
    print(
        f"[SUCCESS] Selected {len(manifest)} transcript-backed highlight(s): "
        f"{args.manifest_output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
