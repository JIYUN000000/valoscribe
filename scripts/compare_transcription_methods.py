#!/usr/bin/env python3
"""Compare full-map, padded-round, and exact-round Whisper transcripts."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


METHOD_LABELS = {
    "A_full_map": "A: 풀영상 STT→라운드 분할",
    "B_padded_round": "B: 라운드별 STT(앞뒤 5초)",
    "C_exact_round": "C: 기존 라운드별 STT",
}
QUALITY_FIELDS = ("avg_logprob", "no_speech_prob", "compression_ratio")
INTERJECTIONS = {
    "아",
    "아아",
    "아악",
    "어",
    "어어",
    "오",
    "오오",
    "와",
    "와아",
    "우와",
    "이야",
    "캬",
    "크",
    "음",
    "음음",
    "네",
    "예",
    "오케이",
    "대박",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate JSON/Markdown quality reports for three STT methods."
    )
    parser.add_argument("--full-map-round-dir", required=True, type=Path)
    parser.add_argument("--padded-round-dir", required=True, type=Path)
    parser.add_argument("--padded-round-log-dir", required=True, type=Path)
    parser.add_argument("--exact-round-dir", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-markdown", required=True, type=Path)
    parser.add_argument(
        "--timing-json",
        type=Path,
        default=None,
        help="Optional runner-produced timing/provenance JSON",
    )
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
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if isinstance(value, dict):
                rows.append(value)
    return rows


def round_number_from_path(path: Path) -> int:
    match = re.fullmatch(r"round(\d+)", path.stem)
    if not match:
        raise ValueError(f"Unexpected round transcript name: {path.name}")
    return int(match.group(1))


def load_round_directory(path: Path) -> dict[int, list[dict[str, Any]]]:
    if not path.is_dir():
        raise FileNotFoundError(f"Round transcript directory not found: {path}")
    result: dict[int, list[dict[str, Any]]] = {}
    for transcript_path in sorted(path.glob("round*.jsonl")):
        result[round_number_from_path(transcript_path)] = read_jsonl(transcript_path)
    if not result:
        raise ValueError(f"No roundXX.jsonl files found in {path}")
    return result


def padded_core_window(log_path: Path) -> tuple[float, float]:
    rows = read_jsonl(log_path)
    starts = [float(row["timestamp"]) for row in rows if row.get("type") == "round_start"]
    ends = [float(row["timestamp"]) for row in rows if row.get("type") == "round_end"]
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError(
            f"{log_path} must contain exactly one round_start and round_end; "
            f"starts={len(starts)} ends={len(ends)}"
        )
    if ends[0] <= starts[0]:
        raise ValueError(f"Invalid core window in {log_path}: {starts[0]}-{ends[0]}")
    return starts[0], ends[0]


def interval_overlaps(start: float, end: float, window_start: float, window_end: float) -> bool:
    return end > window_start and start < window_end


def crop_rows_to_window(
    rows: list[dict[str, Any]], window_start: float, window_end: float
) -> list[dict[str, Any]]:
    """Crop padded STT to the exact round window for a fair text comparison."""
    cropped: list[dict[str, Any]] = []
    for row in rows:
        start = float(row.get("start", 0.0))
        end = float(row.get("end", start))
        if not interval_overlaps(start, end, window_start, window_end):
            continue

        selected_words = []
        words = row.get("words")
        if isinstance(words, list):
            for word in words:
                word_start = float(word.get("start", start))
                word_end = float(word.get("end", word_start))
                if interval_overlaps(word_start, word_end, window_start, window_end):
                    selected_words.append(dict(word))
            if words and not selected_words:
                continue

        copied = dict(row)
        copied["start"] = round(max(start, window_start) - window_start, 3)
        copied["end"] = round(min(end, window_end) - window_start, 3)
        if selected_words:
            for word in selected_words:
                word["start"] = round(max(float(word["start"]), window_start) - window_start, 3)
                word["end"] = round(min(float(word["end"]), window_end) - window_start, 3)
            raw_text = "".join(str(word.get("word", "")) for word in selected_words).strip()
            copied["words"] = selected_words
            copied["text_raw"] = raw_text
            copied["text"] = raw_text
        cropped.append(copied)
    return cropped


def raw_text(row: dict[str, Any]) -> str:
    value = row.get("text_raw", row.get("text", ""))
    return str(value).strip()


def normalized_text(rows: list[dict[str, Any]]) -> str:
    text = " ".join(raw_text(row) for row in rows)
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE)


def is_interjection_only(text: str) -> bool:
    tokens = re.findall(r"[가-힣A-Za-z]+", text)
    if not tokens:
        return False
    if all(token in INTERJECTIONS for token in tokens):
        return True
    return len(tokens) == 1 and bool(re.fullmatch(r"([아어오와우음크캬])\1{1,}", tokens[0]))


def segment_flags(text: str) -> list[str]:
    flags: list[str] = []
    if "\ufffd" in text:
        flags.append("replacement_character")
    if re.search(r"(.)\1{7,}", text):
        flags.append("long_character_repeat")
    compact = re.sub(r"\s+", "", text)
    letters = re.findall(r"[A-Za-z가-힣]", compact)
    latin = re.findall(r"[A-Za-z]", compact)
    if len(letters) >= 15 and len(latin) / len(letters) >= 0.55:
        flags.append("mostly_latin")
    if is_interjection_only(text):
        flags.append("interjection_only")
    return flags


def safe_mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 6) if values else None


def method_metrics(rounds: dict[int, list[dict[str, Any]]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    all_rows = [row for round_rows in rounds.values() for row in round_rows]
    texts = [raw_text(row) for row in all_rows]
    flag_counts: Counter[str] = Counter()
    flagged_examples: list[dict[str, Any]] = []

    for round_number, rows in rounds.items():
        for row in rows:
            text = raw_text(row)
            flags = segment_flags(text)
            flag_counts.update(flags)
            if flags:
                flagged_examples.append(
                    {
                        "round": round_number,
                        "start": row.get("start"),
                        "flags": flags,
                        "text": text,
                    }
                )

    quality: dict[str, float | None] = {}
    for field in QUALITY_FIELDS:
        values = [
            float(row[field])
            for row in all_rows
            if isinstance(row.get(field), (int, float))
        ]
        quality[f"mean_{field}"] = safe_mean(values)

    metrics: dict[str, Any] = {
        "round_count": len(rounds),
        "segment_count": len(all_rows),
        "character_count": sum(len(text) for text in texts),
        "empty_round_count": sum(not normalized_text(rows) for rows in rounds.values()),
        "flagged_segment_count": len(flagged_examples),
        "flag_counts": dict(sorted(flag_counts.items())),
        **quality,
    }
    return metrics, flagged_examples


def pairwise_similarity(
    left: dict[int, list[dict[str, Any]]],
    right: dict[int, list[dict[str, Any]]],
    rounds: list[int],
) -> dict[str, Any]:
    per_round = []
    for round_number in rounds:
        left_text = normalized_text(left[round_number])
        right_text = normalized_text(right[round_number])
        if not left_text and not right_text:
            similarity = 1.0
        else:
            similarity = SequenceMatcher(None, left_text, right_text).ratio()
        per_round.append({"round": round_number, "similarity": round(similarity, 6)})
    return {
        "mean_similarity": safe_mean([row["similarity"] for row in per_round]),
        "per_round": per_round,
    }


def markdown_value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def build_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# A/B/C STT 비교",
        "",
        "모든 텍스트 품질 비교는 B의 앞뒤 5초 중 실제 `round_start`~`round_end` 구간만 "
        "남긴 공통 구간 기준입니다. B의 패딩은 Whisper 문맥 제공용입니다.",
        "",
        "## 요약",
        "",
        "| 방식 | 라운드 | 세그먼트 | 문자 | 빈 라운드 | 의심 세그먼트 | avg_logprob | no_speech_prob | compression_ratio | STT 시간(초) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    timing = report.get("timing", {})
    for method, label in METHOD_LABELS.items():
        metrics = report["methods"][method]["metrics"]
        seconds = timing.get(method, {}).get("stt_seconds")
        lines.append(
            "| "
            + " | ".join(
                [
                    label,
                    markdown_value(metrics["round_count"]),
                    markdown_value(metrics["segment_count"]),
                    markdown_value(metrics["character_count"]),
                    markdown_value(metrics["empty_round_count"]),
                    markdown_value(metrics["flagged_segment_count"]),
                    markdown_value(metrics["mean_avg_logprob"]),
                    markdown_value(metrics["mean_no_speech_prob"]),
                    markdown_value(metrics["mean_compression_ratio"]),
                    markdown_value(seconds),
                ]
            )
            + " |"
        )

    lines.extend(["", "## 방법 간 텍스트 유사도", ""])
    for pair, result in report["pairwise"].items():
        lines.append(f"- {pair}: 평균 `{result['mean_similarity']:.4f}`")

    lines.extend(["", "## 자동 의심 항목", ""])
    found = False
    for method, label in METHOD_LABELS.items():
        examples = report["methods"][method]["flagged_examples"]
        if not examples:
            continue
        found = True
        lines.extend([f"### {label}", ""])
        for example in examples[:50]:
            preview = example["text"].replace("\n", " ")[:180]
            flags = ", ".join(example["flags"])
            lines.append(
                f"- round{example['round']:02d} {markdown_value(example['start'])}s "
                f"`{flags}`: {preview}"
            )
        lines.append("")
    if not found:
        lines.append("자동 규칙으로 검출된 항목이 없습니다.")

    lines.extend(
        [
            "",
            "## 해석 주의",
            "",
            "- 자동 의심 규칙은 깨진 문자, 과도한 반복, 긴 라틴 문자 비율, 감탄사-only를 찾는 1차 필터입니다.",
            "- 유사도는 정답 정확도가 아니라 방식끼리 얼마나 비슷한지 나타냅니다.",
            "- `avg_logprob`는 높을수록, `no_speech_prob`는 낮을수록 일반적으로 유리하지만 절대적인 정답 판정값은 아닙니다.",
            "- 처리 시간은 `--overwrite`로 실제 재실행했을 때만 공정하게 비교할 수 있습니다.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    method_rounds = {
        "A_full_map": load_round_directory(args.full_map_round_dir),
        "B_padded_round": load_round_directory(args.padded_round_dir),
        "C_exact_round": load_round_directory(args.exact_round_dir),
    }

    round_sets = {method: set(rounds) for method, rounds in method_rounds.items()}
    first_set = next(iter(round_sets.values()))
    if any(round_set != first_set for round_set in round_sets.values()):
        raise ValueError(f"Round sets differ between methods: {round_sets}")
    round_numbers = sorted(first_set)

    cropped_padded: dict[int, list[dict[str, Any]]] = {}
    for round_number in round_numbers:
        log_path = args.padded_round_log_dir / f"round{round_number:02d}.log"
        if not log_path.exists():
            raise FileNotFoundError(f"Padded round log not found: {log_path}")
        window_start, window_end = padded_core_window(log_path)
        cropped_padded[round_number] = crop_rows_to_window(
            method_rounds["B_padded_round"][round_number],
            window_start,
            window_end,
        )
    method_rounds["B_padded_round"] = cropped_padded

    methods: dict[str, Any] = {}
    for method, rounds in method_rounds.items():
        metrics, examples = method_metrics(rounds)
        methods[method] = {"metrics": metrics, "flagged_examples": examples}

    pairwise = {
        "A↔B": pairwise_similarity(
            method_rounds["A_full_map"], method_rounds["B_padded_round"], round_numbers
        ),
        "A↔C": pairwise_similarity(
            method_rounds["A_full_map"], method_rounds["C_exact_round"], round_numbers
        ),
        "B↔C": pairwise_similarity(
            method_rounds["B_padded_round"], method_rounds["C_exact_round"], round_numbers
        ),
    }
    timing = {}
    if args.timing_json and args.timing_json.exists():
        timing = json.loads(args.timing_json.read_text(encoding="utf-8"))

    report = {
        "comparison_window": "exact round_start through round_end",
        "round_numbers": round_numbers,
        "methods": methods,
        "pairwise": pairwise,
        "timing": timing,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.output_markdown.write_text(build_markdown(report), encoding="utf-8")
    print(f"[SUCCESS] JSON report: {args.output_json}")
    print(f"[SUCCESS] Markdown report: {args.output_markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
