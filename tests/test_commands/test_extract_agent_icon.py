from pathlib import Path

import cv2
import numpy as np
import pytest
import typer

from valoscribe.commands.extract import (
    AgentTemplateType,
    KillfeedRole,
    _agent_template_output_path,
    _extract_agent_template_crop,
    _parse_icon_box,
)


class FakeCropper:
    def crop_player_info_preround(self, frame: np.ndarray) -> list[dict]:
        return [{"agent_icon": np.full((52, 78, 3), i, dtype=np.uint8)} for i in range(10)]

    def crop_player_info(self, frame: np.ndarray) -> list[dict]:
        return [{"agent_icon": np.full((36, 66, 3), i, dtype=np.uint8)} for i in range(10)]

    def crop_killfeed(self, frame: np.ndarray) -> list[np.ndarray]:
        entries = []
        for i in range(10):
            entry = np.zeros((35, 625, 3), dtype=np.uint8)
            entry[1:35, 559:625] = np.arange(66, dtype=np.uint8)[None, :, None]
            entries.append(entry + i)
        return entries


@pytest.mark.parametrize(
    ("template_type", "relative_path"),
    [
        (
            AgentTemplateType.PREROUND_ATTACK,
            "preround_agents/attack/phoenix_atk.jpg",
        ),
        (
            AgentTemplateType.PREROUND_DEFENSE,
            "preround_agents/defense/phoenix_def.jpg",
        ),
        (AgentTemplateType.ACTIVE, "active_round_agents/phoenix.jpg"),
        (
            AgentTemplateType.KILLFEED_ATTACK,
            "killfeed_agents/attack/phoenix.png",
        ),
        (
            AgentTemplateType.KILLFEED_DEFENSE,
            "killfeed_agents/defense/phoenix.png",
        ),
    ],
)
def test_agent_template_output_path(
    template_type: AgentTemplateType,
    relative_path: str,
) -> None:
    root = Path("/templates")
    assert _agent_template_output_path(root, template_type, "phoenix") == (
        root / relative_path
    )


def test_extract_preround_template_uses_existing_template_dimensions() -> None:
    crop = _extract_agent_template_crop(
        frame=np.zeros((1080, 1920, 3), dtype=np.uint8),
        cropper=FakeCropper(),
        template_type=AgentTemplateType.PREROUND_ATTACK,
        player_index=9,
        killfeed_entry=0,
        killfeed_role=KillfeedRole.VICTIM,
        icon_box=None,
    )

    assert crop.shape == (50, 75, 3)
    assert np.all(crop == 9)


def test_extract_active_template_uses_full_configured_agent_crop() -> None:
    crop = _extract_agent_template_crop(
        frame=np.zeros((1080, 1920, 3), dtype=np.uint8),
        cropper=FakeCropper(),
        template_type=AgentTemplateType.ACTIVE,
        player_index=4,
        killfeed_entry=0,
        killfeed_role=KillfeedRole.VICTIM,
        icon_box=None,
    )

    assert crop.shape == (36, 66, 3)
    assert np.all(crop == 4)


def test_extract_killfeed_victim_auto_crops_and_flips_portrait() -> None:
    cropper = FakeCropper()
    source = cropper.crop_killfeed(np.zeros((1, 1, 3), dtype=np.uint8))[2]
    expected = cv2.flip(source[1:35, 559:625], 1)

    crop = _extract_agent_template_crop(
        frame=np.zeros((1080, 1920, 3), dtype=np.uint8),
        cropper=cropper,
        template_type=AgentTemplateType.KILLFEED_DEFENSE,
        player_index=0,
        killfeed_entry=2,
        killfeed_role=KillfeedRole.VICTIM,
        icon_box=None,
    )

    assert crop.shape == (34, 66, 3)
    assert np.array_equal(crop, expected)


def test_extract_killfeed_killer_requires_explicit_box() -> None:
    with pytest.raises(typer.BadParameter, match="--icon-box is required"):
        _extract_agent_template_crop(
            frame=np.zeros((1080, 1920, 3), dtype=np.uint8),
            cropper=FakeCropper(),
            template_type=AgentTemplateType.KILLFEED_ATTACK,
            player_index=0,
            killfeed_entry=0,
            killfeed_role=KillfeedRole.KILLER,
            icon_box=None,
        )


def test_parse_icon_box() -> None:
    assert _parse_icon_box("10, 2, 64, 33") == (10, 2, 64, 33)

    with pytest.raises(typer.BadParameter):
        _parse_icon_box("10,2,64")
