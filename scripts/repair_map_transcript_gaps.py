#!/usr/bin/env python3
"""Repair long in-round gaps in a map transcript without changing the source JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from transcribe_rounds import build_prompt, link_transcript_entities, load_json, read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fill long active-round transcript gaps into a separate JSONL file."
    )
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--map-transcript", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report-output", type=Path)
    parser.add_argument("--min-gap", type=float, default=20.0)
    parser.add_argument("--context", type=float, default=15.0)
    parser.add_argument("--max-gaps", type=int, default=None)
    parser.add_argument("--model", default="large-v3")
    parser.add_argument("--language", default="ko")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compute-type", default="default")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def round_bounds(events: list[dict[str, Any]]) -> list[tuple[int, float, float]]:
    starts: dict[int, float] = {}
    ends: dict[int, float] = {}
    for event in events:
        round_number = event.get("round_number")
        timestamp = event.get("timestamp")
        if not isinstance(round_number, int) or not isinstance(timestamp, (int, float)):
            continue
        if event.get("type") == "round_start":
            starts[round_number] = float(timestamp)
        elif event.get("type") == "round_end":
            ends[round_number] = float(timestamp)
    return [
        (number, starts[number], ends[number])
        for number in sorted(set(starts) & set(ends))
        if ends[number] > starts[number]
    ]


def find_gaps(
    segments: list[dict[str, Any]],
    events: list[dict[str, Any]],
    min_gap: float,
) -> list[dict[str, Any]]:
    intervals = sorted(
        (float(row["start"]), float(row["end"]))
        for row in segments
        if isinstance(row.get("start"), (int, float))
        and isinstance(row.get("end"), (int, float))
        and float(row["end"]) > float(row["start"])
    )
    gaps: list[dict[str, Any]] = []
    for round_number, round_start, round_end in round_bounds(events):
        covered = sorted(
            (max(round_start, start), min(round_end, end))
            for start, end in intervals
            if end > round_start and start < round_end
        )
        merged: list[list[float]] = []
        for start, end in covered:
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        cursor = round_start
        for start, end in merged:
            if start - cursor >= min_gap:
                gaps.append(
                    {
                        "round_number": round_number,
                        "start": round(cursor, 3),
                        "end": round(start, 3),
                        "duration": round(start - cursor, 3),
                    }
                )
            cursor = max(cursor, end)
        if round_end - cursor >= min_gap:
            gaps.append(
                {
                    "round_number": round_number,
                    "start": round(cursor, 3),
                    "end": round(round_end, 3),
                    "duration": round(round_end - cursor, 3),
                }
            )
    return gaps


def repaired_rows_for_gap(
    *,
    model: Any,
    video: Path,
    metadata: dict[str, Any],
    events: list[dict[str, Any]],
    gap: dict[str, Any],
    context: float,
    language: str,
    beam_size: int,
    model_name: str,
) -> list[dict[str, Any]]:
    gap_start = float(gap["start"])
    gap_end = float(gap["end"])
    window_start = max(0.0, gap_start - context)
    window_end = gap_end + context
    prompt = build_prompt(metadata, events)
    generated, info = model.transcribe(
        str(video),
        language=language,
        task="transcribe",
        beam_size=beam_size,
        vad_filter=False,
        no_speech_threshold=None,
        word_timestamps=True,
        initial_prompt=prompt,
        condition_on_previous_text=True,
        clip_timestamps=[window_start, window_end],
    )
    detected_language = getattr(info, "language", language)
    language_probability = getattr(info, "language_probability", None)
    rows: list[dict[str, Any]] = []
    for segment in generated:
        selected_words = []
        for word in getattr(segment, "words", None) or []:
            start = float(word.start)
            end = float(word.end)
            midpoint = (start + end) / 2
            if gap_start <= midpoint <= gap_end:
                selected_words.append(word)
        if not selected_words:
            continue
        start = float(selected_words[0].start)
        end = float(selected_words[-1].end)
        raw_text = "".join(word.word for word in selected_words).strip()
        if not raw_text:
            continue
        linked_text, entity_links, entity_candidates = link_transcript_entities(
            raw_text, metadata, events, start, end
        )
        row: dict[str, Any] = {
            "start": round(start, 3),
            "end": round(end, 3),
            "text": linked_text,
            "text_raw": raw_text,
            "source_video": str(video),
            "model": model_name,
            "language": detected_language,
            "repair_source": "contextual_gap_retry",
            "repair_round_number": gap["round_number"],
            "repair_gap_start": gap["start"],
            "repair_gap_end": gap["end"],
            "repair_window_start": round(window_start, 3),
            "repair_window_end": round(window_end, 3),
            "words": [
                {
                    "start": round(float(word.start), 3),
                    "end": round(float(word.end), 3),
                    "word": word.word,
                    **(
                        {"probability": round(float(word.probability), 6)}
                        if getattr(word, "probability", None) is not None
                        else {}
                    ),
                }
                for word in selected_words
            ],
        }
        if language_probability is not None:
            row["language_probability"] = round(float(language_probability), 6)
        for field in ("avg_logprob", "compression_ratio", "no_speech_prob", "temperature"):
            value = getattr(segment, field, None)
            if value is not None:
                row[field] = round(float(value), 6)
        if entity_links:
            row["entity_links"] = entity_links
        if entity_candidates:
            row["entity_candidates"] = entity_candidates
        rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    if args.output.resolve() == args.map_transcript.resolve():
        print("[ERROR] --output must differ from --map-transcript", file=sys.stderr)
        return 2
    if args.output.exists() and not args.overwrite and not args.dry_run:
        print(f"[ERROR] Output exists; pass --overwrite: {args.output}", file=sys.stderr)
        return 2
    metadata = load_json(args.metadata)
    events = read_jsonl(args.events)
    original = read_jsonl(args.map_transcript)
    gaps = find_gaps(original, events, args.min_gap)
    if args.max_gaps is not None:
        gaps = gaps[: args.max_gaps]
    print(json.dumps({"gap_count": len(gaps), "gaps": gaps}, ensure_ascii=False, indent=2))
    if args.dry_run or not gaps:
        return 0

    from faster_whisper import WhisperModel

    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    inserted: list[dict[str, Any]] = []
    report_gaps: list[dict[str, Any]] = []
    for gap in gaps:
        rows = repaired_rows_for_gap(
            model=model,
            video=args.video,
            metadata=metadata,
            events=events,
            gap=gap,
            context=args.context,
            language=args.language,
            beam_size=args.beam_size,
            model_name=args.model,
        )
        inserted.extend(rows)
        report_gaps.append({**gap, "inserted_segment_count": len(rows)})
        print(
            f"[INFO] R{gap['round_number']:02d} {gap['start']:.3f}-{gap['end']:.3f}: "
            f"inserted {len(rows)} segment(s)"
        )

    combined = sorted(original + inserted, key=lambda row: (float(row["start"]), float(row["end"])))
    for segment_id, row in enumerate(combined):
        row["segment_id"] = segment_id
    write_jsonl(args.output, combined)
    report_path = args.report_output or args.output.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "source_transcript": str(args.map_transcript),
                "output_transcript": str(args.output),
                "original_segment_count": len(original),
                "inserted_segment_count": len(inserted),
                "gaps": report_gaps,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[SUCCESS] Repaired transcript: {args.output}")
    print(f"[SUCCESS] Repair report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
