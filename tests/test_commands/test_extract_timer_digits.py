import cv2
import numpy as np
import pytest
import typer

from valoscribe.commands.extract import (
    _crop_with_padding,
    _parse_timer_value,
    _segment_timer_digit_boxes,
)


def test_parse_timer_value() -> None:
    assert _parse_timer_value("1:04") == ["1", "0", "4"]
    assert _parse_timer_value("09.67") == ["0", "9", "6", "7"]


@pytest.mark.parametrize("value", ["104", "1.04", "9.67", "1:4", "timer"])
def test_parse_timer_value_rejects_ambiguous_formats(value: str) -> None:
    with pytest.raises(typer.BadParameter):
        _parse_timer_value(value)


def test_segment_timer_digits_excludes_colon_components() -> None:
    binary = np.zeros((120, 240), dtype=np.uint8)
    cv2.rectangle(binary, (30, 15), (58, 110), 255, -1)
    cv2.rectangle(binary, (99, 15), (146, 110), 255, -1)
    cv2.rectangle(binary, (157, 15), (205, 110), 255, -1)
    cv2.rectangle(binary, (72, 36), (89, 56), 255, -1)
    cv2.rectangle(binary, (71, 90), (89, 110), 255, -1)

    assert _segment_timer_digit_boxes(binary, expected_count=3) == [
        (30, 15, 29, 96),
        (99, 15, 48, 96),
        (157, 15, 49, 96),
    ]


def test_segment_timer_digits_rejects_label_count_mismatch() -> None:
    binary = np.zeros((120, 240), dtype=np.uint8)
    cv2.rectangle(binary, (30, 15), (58, 110), 255, -1)
    cv2.rectangle(binary, (99, 15), (146, 110), 255, -1)
    cv2.rectangle(binary, (157, 15), (205, 110), 255, -1)

    with pytest.raises(typer.BadParameter, match="Detected 3"):
        _segment_timer_digit_boxes(binary, expected_count=4)


def test_crop_with_padding_is_bounded_by_image() -> None:
    image = np.zeros((20, 20), dtype=np.uint8)

    crop = _crop_with_padding(image, (1, 2, 5, 6), padding=4)

    assert crop.shape == (12, 10)
