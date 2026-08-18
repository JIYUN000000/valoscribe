#!/usr/bin/env python3
"""Transcribe one full-map video, then split its transcript into round JSONL files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from transcribe_rounds import (  # noqa: E402
    build_prompt,
    link_transcript_entities,
    load_json,
    read_jsonl,
)


QUALITY_FIELDS = (
    "avg_logprob",
    "compression_ratio",
    "no_speech_prob",
    "temperature",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Transcribe a full-map video once and derive round transcripts from "
            "event_log.jsonl round boundaries."
        )
    )
    parser.add_argument("--video", required=True, type=Path, help="Full-map video path")
    parser.add_argument("--metadata", required=True, type=Path, help="Map metadata JSON")
    parser.add_argument("--events", required=True, type=Path, help="Map event_log.jsonl")
    parser.add_argument(
        "--map-output",
        required=True,
        type=Path,
        help="Full-map transcript JSONL output",
    )
    parser.add_argument(
        "--round-output-dir",
        required=True,
        type=Path,
        help="Directory for derived roundXX.jsonl transcripts",
    )
    parser.add_argument(
        "--round-video-dir",
        type=Path,
        default=None,
        help="Optional round video directory, recorded as provenance in round JSONL",
    )
    parser.add_argument("--round-pre-padding", type=float, default=0.0)
    parser.add_argument("--round-post-padding", type=float, default=0.0)
    parser.add_argument("--model", default="large-v3")
    parser.add_argument("--language", default="ko")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compute-type", default="default")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--split-only",
        action="store_true",
        help="Skip Whisper and split an existing --map-output again",
    )
    parser.add_argument(
        "--word-timestamps",
        dest="word_timestamps",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-word-timestamps",
        dest="word_timestamps",
        action="store_false",
    )
    parser.add_argument("--vad-filter", dest="vad_filter", action="store_true", default=True)
    parser.add_argument("--no-vad-filter", dest="vad_filter", action="store_false")
    parser.add_argument(
        "--condition-on-previous-text",
        action="store_true",
        help="Let Whisper condition each segment on previous text",
    )
    return parser.parse_args()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp_path.replace(path)


def build_round_bounds(
    events: list[dict[str, Any]],
    *,
    pre_padding: float,
    post_padding: float,
) -> list[dict[str, Any]]:
    if pre_padding < 0 or post_padding < 0:
        raise ValueError("Round padding must be zero or greater")

    starts: dict[int, list[dict[str, Any]]] = {}
    ends: dict[int, list[dict[str, Any]]] = {}
    for event in events:
        round_number = event.get("round_number")
        if not isinstance(round_number, int):
            continue
        if event.get("type") == "round_start":
            starts.setdefault(round_number, []).append(event)
        elif event.get("type") == "round_end":
            ends.setdefault(round_number, []).append(event)

    round_numbers = sorted(set(starts) | set(ends))
    if not round_numbers:
        raise ValueError("No round_start/round_end events found")

    expected_numbers = list(range(1, round_numbers[-1] + 1))
    if round_numbers != expected_numbers:
        missing = sorted(set(expected_numbers) - set(round_numbers))
        raise ValueError(f"Round numbers are not continuous; missing={missing}")

    bounds: list[dict[str, Any]] = []
    for round_number in round_numbers:
        round_starts = starts.get(round_number, [])
        round_ends = ends.get(round_number, [])
        if len(round_starts) != 1 or len(round_ends) != 1:
            raise ValueError(
                f"Round {round_number} must have exactly one start and one end; "
                f"starts={len(round_starts)} ends={len(round_ends)}"
            )

        start_event = round_starts[0]
        end_event = round_ends[0]
        round_start = float(start_event["timestamp"])
        round_end = float(end_event["timestamp"])
        if round_end <= round_start:
            raise ValueError(
                f"Round {round_number} end must be after start: "
                f"{round_end:.3f} <= {round_start:.3f}"
            )

        score_team1 = end_event.get("score_team1")
        score_team2 = end_event.get("score_team2")
        if isinstance(score_team1, int) and isinstance(score_team2, int):
            if score_team1 + score_team2 != round_number:
                raise ValueError(
                    f"Round {round_number} score sum is inconsistent: "
                    f"{score_team1}+{score_team2}"
                )

        bounds.append(
            {
                "round_number": round_number,
                "round_start": round_start,
                "round_end": round_end,
                "clip_start": max(0.0, round_start - pre_padding),
                "clip_end": round_end + post_padding,
            }
        )

    return bounds


def event_in_round(event: dict[str, Any], round_number: int) -> bool:
    return event.get("round_number") == round_number


def interval_overlaps(start: float, end: float, window_start: float, window_end: float) -> bool:
    if end <= start:
        return window_start <= start <= window_end
    return end > window_start and start < window_end


def select_words(
    words: list[dict[str, Any]],
    *,
    clip_start: float,
    clip_end: float,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for word in words:
        start = word.get("start")
        end = word.get("end")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            continue
        if not interval_overlaps(float(start), float(end), clip_start, clip_end):
            continue
        selected.append(word)
    return selected


def copy_quality_fields(source: dict[str, Any], target: dict[str, Any]) -> None:
    for field in QUALITY_FIELDS:
        if field in source:
            target[field] = source[field]


def split_transcript_by_round(
    *,
    map_segments: list[dict[str, Any]],
    events: list[dict[str, Any]],
    metadata: dict[str, Any],
    round_bounds: list[dict[str, Any]],
    map_video: Path,
    map_transcript: Path,
    round_video_dir: Path | None,
) -> dict[int, list[dict[str, Any]]]:
    result: dict[int, list[dict[str, Any]]] = {}

    for bound in round_bounds:
        round_number = int(bound["round_number"])
        clip_start = float(bound["clip_start"])
        clip_end = float(bound["clip_end"])
        round_events = [event for event in events if event_in_round(event, round_number)]
        records: list[dict[str, Any]] = []

        for source in map_segments:
            source_start = source.get("start")
            source_end = source.get("end")
            if not isinstance(source_start, (int, float)) or not isinstance(
                source_end, (int, float)
            ):
                continue
            if not interval_overlaps(
                float(source_start),
                float(source_end),
                clip_start,
                clip_end,
            ):
                continue

            source_words = source.get("words")
            selected_words: list[dict[str, Any]] = []
            if isinstance(source_words, list):
                selected_words = select_words(
                    source_words,
                    clip_start=clip_start,
                    clip_end=clip_end,
                )

            if selected_words:
                map_start = max(float(selected_words[0]["start"]), clip_start)
                map_end = min(float(selected_words[-1]["end"]), clip_end)
                raw_text = "".join(str(word.get("word", "")) for word in selected_words).strip()
            else:
                map_start = max(float(source_start), clip_start)
                map_end = min(float(source_end), clip_end)
                raw_text = str(source.get("text_raw", "")).strip()

            if not raw_text or map_end < map_start:
                continue

            linked_text, entity_links, entity_candidates = link_transcript_entities(
                raw_text,
                metadata,
                round_events,
                map_start,
                map_end,
            )

            record: dict[str, Any] = {
                "segment_id": len(records),
                "source_segment_id": source.get("segment_id"),
                "round_number": round_number,
                "start": round(map_start - clip_start, 3),
                "end": round(map_end - clip_start, 3),
                "map_start": round(map_start, 3),
                "map_end": round(map_end, 3),
                "text": linked_text,
                "text_raw": raw_text,
                "source_video": str(map_video),
                "source_map_transcript": str(map_transcript),
                "model": source.get("model"),
                "language": source.get("language"),
                "language_probability": source.get("language_probability"),
                "clip_start": round(clip_start, 3),
                "clip_end": round(clip_end, 3),
            }
            if round_video_dir is not None:
                record["round_video"] = str(
                    round_video_dir / f"round{round_number:02d}.mp4"
                )
            if entity_links:
                record["entity_links"] = entity_links
            if entity_candidates:
                record["entity_candidates"] = entity_candidates
            copy_quality_fields(source, record)

            if selected_words:
                record["words"] = []
                for word in selected_words:
                    word_start = max(float(word["start"]), clip_start)
                    word_end = min(float(word["end"]), clip_end)
                    word_record: dict[str, Any] = {
                        "start": round(word_start - clip_start, 3),
                        "end": round(word_end - clip_start, 3),
                        "map_start": round(word_start, 3),
                        "map_end": round(word_end, 3),
                        "word": word.get("word", ""),
                    }
                    if "probability" in word:
                        word_record["probability"] = word["probability"]
                    record["words"].append(word_record)

            records.append(record)

        result[round_number] = records

    return result


def segment_to_map_record(
    *,
    segment: Any,
    segment_id: int,
    video_path: Path,
    model_name: str,
    metadata: dict[str, Any],
    events: list[dict[str, Any]],
    language: str | None,
    language_probability: float | None,
    include_words: bool,
) -> dict[str, Any]:
    raw_text = segment.text.strip()
    start = float(segment.start)
    end = float(segment.end)
    linked_text, entity_links, entity_candidates = link_transcript_entities(
        raw_text,
        metadata,
        events,
        start,
        end,
    )

    record: dict[str, Any] = {
        "segment_id": segment_id,
        "start": round(start, 3),
        "end": round(end, 3),
        "text": linked_text,
        "text_raw": raw_text,
        "source_video": str(video_path),
        "model": model_name,
        "language": language,
        "language_probability": language_probability,
    }
    for field in QUALITY_FIELDS:
        value = getattr(segment, field, None)
        if value is not None:
            record[field] = round(float(value), 6)
    if entity_links:
        record["entity_links"] = entity_links
    if entity_candidates:
        record["entity_candidates"] = entity_candidates

    if include_words and getattr(segment, "words", None):
        record["words"] = []
        for word in segment.words:
            word_record: dict[str, Any] = {
                "start": round(float(word.start), 3),
                "end": round(float(word.end), 3),
                "word": word.word,
            }
            probability = getattr(word, "probability", None)
            if probability is not None:
                word_record["probability"] = round(float(probability), 6)
            record["words"].append(word_record)

    return record


def transcribe_map(
    *,
    video: Path,
    metadata: dict[str, Any],
    events: list[dict[str, Any]],
    output: Path,
    model_name: str,
    language_name: str,
    device: str,
    compute_type: str,
    beam_size: int,
    vad_filter: bool,
    word_timestamps: bool,
    condition_on_previous_text: bool,
) -> int:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("faster-whisper is not installed. Run: uv sync") from exc

    print(
        f"[INFO] Loading faster-whisper model={model_name} "
        f"device={device} compute_type={compute_type}"
    )
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    prompt = build_prompt(metadata, events)
    segments, info = model.transcribe(
        str(video),
        language=language_name,
        task="transcribe",
        beam_size=beam_size,
        vad_filter=vad_filter,
        word_timestamps=word_timestamps,
        initial_prompt=prompt,
        condition_on_previous_text=condition_on_previous_text,
    )

    detected_language = getattr(info, "language", language_name)
    language_probability = getattr(info, "language_probability", None)
    rows: list[dict[str, Any]] = []
    for segment_id, segment in enumerate(segments):
        rows.append(
            segment_to_map_record(
                segment=segment,
                segment_id=segment_id,
                video_path=video,
                model_name=model_name,
                metadata=metadata,
                events=events,
                language=detected_language,
                language_probability=language_probability,
                include_words=word_timestamps,
            )
        )

    write_jsonl(output, rows)
    return len(rows)


def main() -> int:
    args = parse_args()

    for path, label in (
        (args.video, "Full-map video"),
        (args.metadata, "Metadata"),
        (args.events, "Event log"),
    ):
        if not path.exists():
            print(f"[ERROR] {label} not found: {path}", file=sys.stderr)
            return 1
    if args.beam_size < 1:
        print("[ERROR] --beam-size must be 1 or greater", file=sys.stderr)
        return 1

    metadata = load_json(args.metadata)
    events = read_jsonl(args.events)
    try:
        round_bounds = build_round_bounds(
            events,
            pre_padding=args.round_pre_padding,
            post_padding=args.round_post_padding,
        )
    except ValueError as exc:
        print(f"[ERROR] Invalid round boundaries: {exc}", file=sys.stderr)
        return 1

    if args.split_only:
        if not args.map_output.exists():
            print(
                f"[ERROR] --split-only requires existing map transcript: {args.map_output}",
                file=sys.stderr,
            )
            return 1
        print(f"[INFO] Using existing map transcript: {args.map_output}")
    elif args.map_output.exists() and not args.overwrite:
        print(f"[INFO] Skipping existing map transcript: {args.map_output}")
    else:
        print(f"[STEP] Transcribing full map: {args.video}")
        try:
            count = transcribe_map(
                video=args.video,
                metadata=metadata,
                events=events,
                output=args.map_output,
                model_name=args.model,
                language_name=args.language,
                device=args.device,
                compute_type=args.compute_type,
                beam_size=args.beam_size,
                vad_filter=args.vad_filter,
                word_timestamps=args.word_timestamps,
                condition_on_previous_text=args.condition_on_previous_text,
            )
        except RuntimeError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 1
        print(f"[SUCCESS] Wrote {count} map transcript segment(s): {args.map_output}")

    try:
        map_segments = read_jsonl(args.map_output)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[ERROR] Cannot read map transcript: {exc}", file=sys.stderr)
        return 1

    round_transcripts = split_transcript_by_round(
        map_segments=map_segments,
        events=events,
        metadata=metadata,
        round_bounds=round_bounds,
        map_video=args.video,
        map_transcript=args.map_output,
        round_video_dir=args.round_video_dir,
    )

    args.round_output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []
    for bound in round_bounds:
        round_number = int(bound["round_number"])
        rows = round_transcripts[round_number]
        output_path = args.round_output_dir / f"round{round_number:02d}.jsonl"
        write_jsonl(output_path, rows)
        manifest_rows.append(
            {
                **bound,
                "segment_count": len(rows),
                "output": str(output_path),
            }
        )
        print(
            f"[INFO] round{round_number:02d}: wrote {len(rows)} segment(s) "
            f"-> {output_path}"
        )

    manifest_path = args.round_output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source_video": str(args.video),
                "source_map_transcript": str(args.map_output),
                "round_pre_padding": args.round_pre_padding,
                "round_post_padding": args.round_post_padding,
                "rounds": manifest_rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[SUCCESS] Derived {len(round_bounds)} round transcript(s): "
        f"{args.round_output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
