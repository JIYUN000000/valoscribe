from __future__ import annotations

import importlib.util
import json
from argparse import Namespace
from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "prepare_highlight_transcripts.py"
)
SPEC = importlib.util.spec_from_file_location("prepare_highlight_transcripts", SCRIPT_PATH)
assert SPEC is not None
assert SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_derive_transcript_uses_raw_and_high_conf_text(tmp_path: Path) -> None:
    transcript = tmp_path / "round01.jsonl"
    write_jsonl(
        transcript,
        [
            {
                "segment_id": 0,
                "start": 1.0,
                "end": 3.0,
                "text_raw": "나인테일즈가 진입합니다",
                "text": "Ninetails가 진입합니다",
            },
            {
                "segment_id": 1,
                "start": 4.0,
                "end": 7.0,
                "text_raw": "경계 문장",
                "text": "경계 문장",
            },
        ],
    )

    result = MODULE.derive_transcript(
        {"clip_start": 0.5, "clip_end": 5.0},
        transcript,
    )

    assert result["valid"] is True
    assert result["target_raw"] == "나인테일즈가 진입합니다"
    assert result["target_high_conf"] == "Ninetails가 진입합니다"
    assert len(result["segments"]) == 1
    assert len(result["excluded_boundary_segments"]) == 1


def test_blocking_empty_round_is_replaced_by_next_valid_candidate(
    tmp_path: Path,
) -> None:
    transcript_dir = tmp_path / "rounds"
    write_jsonl(
        transcript_dir / "round01.jsonl",
        [{"start": 0.0, "end": 2.0, "text_raw": "첫 번째", "text": "첫 번째"}],
    )
    write_jsonl(
        transcript_dir / "round02.jsonl",
        [{"start": 20.0, "end": 22.0, "text_raw": "범위 밖", "text": "범위 밖"}],
    )
    write_jsonl(
        transcript_dir / "round03.jsonl",
        [{"start": 1.0, "end": 3.0, "text_raw": "대체 후보", "text": "대체 후보"}],
    )
    candidates = [
        {"round_number": 1, "clip_start": 0.0, "clip_end": 5.0},
        {"round_number": 2, "clip_start": 0.0, "clip_end": 5.0},
        {"round_number": 3, "clip_start": 0.0, "clip_end": 5.0},
    ]

    empty_rounds = MODULE.find_blocking_empty_rounds(
        candidates,
        transcript_dir=transcript_dir,
        top_n=2,
    )

    assert empty_rounds == [2]


def test_low_confidence_segment_is_kept_when_text_exists(tmp_path: Path) -> None:
    transcript = tmp_path / "round01.jsonl"
    write_jsonl(
        transcript,
        [
            {
                "start": 1.0,
                "end": 3.0,
                "text_raw": "낮은 확률이어도 유지",
                "text": "낮은 확률이어도 유지",
                "avg_logprob": -3.0,
                "compression_ratio": 3.0,
                "words": [{"word": " 유지", "probability": 0.1}],
            }
        ],
    )

    result = MODULE.derive_transcript(
        {"clip_start": 0.0, "clip_end": 5.0},
        transcript,
    )

    assert result["valid"] is True
    assert result["target_raw"] == "낮은 확률이어도 유지"


def test_retry_transcript_is_ignored_when_retry_is_disabled(tmp_path: Path) -> None:
    original_dir = tmp_path / "rounds"
    retry_dir = tmp_path / "retry"
    original_dir.mkdir()
    retry_dir.mkdir()
    retry_file = retry_dir / "round01.jsonl"
    retry_file.write_text("{}\n", encoding="utf-8")
    args = Namespace(
        retry_empty_stt=False,
        retry_transcript_dir=retry_dir,
        round_transcript_dir=original_dir,
    )

    path, source = MODULE.preferred_transcript_path(args, 1)

    assert path == original_dir / "round01.jsonl"
    assert source == "map_split"
