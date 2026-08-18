from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "compare_transcription_methods.py"
)
SPEC = importlib.util.spec_from_file_location("compare_transcription_methods", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_crop_padded_transcript_uses_only_core_words() -> None:
    rows = [
        {
            "start": 3.0,
            "end": 12.0,
            "text_raw": "패딩 안쪽 바깥",
            "words": [
                {"start": 3.0, "end": 4.0, "word": " 패딩"},
                {"start": 5.2, "end": 6.0, "word": " 안쪽"},
                {"start": 10.5, "end": 11.0, "word": " 바깥"},
            ],
        }
    ]

    cropped = MODULE.crop_rows_to_window(rows, 5.0, 10.0)

    assert len(cropped) == 1
    assert cropped[0]["text_raw"] == "안쪽"
    assert cropped[0]["words"] == [
        {"start": 0.2, "end": 1.0, "word": " 안쪽"}
    ]


def test_crop_discards_segment_when_all_timestamped_words_are_padding() -> None:
    rows = [
        {
            "start": 4.0,
            "end": 5.5,
            "text_raw": "라운드 전 발화",
            "words": [{"start": 4.0, "end": 4.8, "word": " 라운드 전 발화"}],
        }
    ]

    assert MODULE.crop_rows_to_window(rows, 5.0, 10.0) == []


def test_interjection_only_is_a_conservative_proxy() -> None:
    assert MODULE.is_interjection_only("아아! 우와!")
    assert MODULE.is_interjection_only("오오오")
    assert not MODULE.is_interjection_only("우와 텐테일 선수가 잡았습니다")


def test_method_metrics_reports_quality_and_suspicious_text() -> None:
    rounds = {
        1: [
            {
                "start": 1.0,
                "text_raw": "아아아",
                "avg_logprob": -0.2,
                "no_speech_prob": 0.1,
                "compression_ratio": 1.2,
            },
            {
                "start": 2.0,
                "text_raw": "English hallucination sentence here",
                "avg_logprob": -0.6,
                "no_speech_prob": 0.3,
                "compression_ratio": 1.4,
            },
        ]
    }

    metrics, examples = MODULE.method_metrics(rounds)

    assert metrics["round_count"] == 1
    assert metrics["segment_count"] == 2
    assert metrics["mean_avg_logprob"] == -0.4
    assert metrics["flag_counts"]["interjection_only"] == 1
    assert metrics["flag_counts"]["mostly_latin"] == 1
    assert len(examples) == 2
