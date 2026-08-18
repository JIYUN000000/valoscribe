"""Extraction commands for saving crops and preprocessed templates."""

from enum import Enum
from pathlib import Path
import re
from typing import Optional

import cv2
import numpy as np
import typer

from valoscribe.detectors.cropper import Cropper
from valoscribe.detectors.template_score_detector import TemplateScoreDetector
from valoscribe.utils.logger import setup_logging
from valoscribe.video.reader import VideoReader

app = typer.Typer(help="Extraction commands for saving crops and templates")


class AgentTemplateType(str, Enum):
    """Supported agent portrait template destinations."""

    PREROUND_ATTACK = "preround-attack"
    PREROUND_DEFENSE = "preround-defense"
    ACTIVE = "active"
    KILLFEED_ATTACK = "killfeed-attack"
    KILLFEED_DEFENSE = "killfeed-defense"


class KillfeedRole(str, Enum):
    """Which side of a killfeed entry contains the requested agent."""

    KILLER = "killer"
    VICTIM = "victim"


def _parse_icon_box(value: Optional[str]) -> Optional[tuple[int, int, int, int]]:
    """Parse an x,y,width,height crop specification."""
    if value is None:
        return None

    try:
        x, y, width, height = (int(part.strip()) for part in value.split(","))
    except (TypeError, ValueError):
        raise typer.BadParameter(
            "Expected four comma-separated integers: x,y,width,height"
        ) from None

    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise typer.BadParameter("x/y must be >= 0 and width/height must be > 0")

    return x, y, width, height


def _normalize_agent_name(agent_name: str) -> str:
    """Normalize an agent name to the filename convention used by detectors."""
    normalized = re.sub(r"[^a-z0-9]+", "_", agent_name.strip().lower()).strip("_")
    if not normalized:
        raise typer.BadParameter("Agent name must contain a letter or number")
    return normalized


def _read_video_frame(video_path: Path, frame_number: int) -> np.ndarray:
    """Read one exact zero-based frame from a video."""
    if frame_number < 0:
        raise typer.BadParameter("--frame must be >= 0")

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count > 0 and frame_number >= frame_count:
            raise typer.BadParameter(
                f"--frame {frame_number} is outside the video "
                f"(last frame: {frame_count - 1})"
            )

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Could not read frame {frame_number}")
        return frame
    finally:
        cap.release()


def _preprocess_timer_crop(crop: np.ndarray) -> np.ndarray:
    """Preprocess a timer crop exactly as TemplateTimerDetector does."""
    if len(crop.shape) == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop.copy()

    height, width = gray.shape
    gray = cv2.resize(
        gray,
        (width * 3, height * 3),
        interpolation=cv2.INTER_CUBIC,
    )
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    return binary


def _preprocess_score_crop(crop: np.ndarray) -> np.ndarray:
    """Preprocess a score crop exactly as TemplateScoreDetector does."""
    if len(crop.shape) == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop.copy()

    height, width = gray.shape
    gray = cv2.resize(
        gray,
        (width * 3, height * 3),
        interpolation=cv2.INTER_CUBIC,
    )
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    return binary


def _parse_timer_value(value: str) -> list[str]:
    """Parse m:ss or ss.cc into the digit labels visible on the HUD."""
    value = value.strip()
    if re.fullmatch(r"\d:\d{2}", value):
        return list(value.replace(":", ""))
    if re.fullmatch(r"\d{2}\.\d{2}", value):
        return list(value.replace(".", ""))
    raise typer.BadParameter(
        "--value must use m:ss (for example 1:04) or ss.cc "
        "(for example 09.67)"
    )


def _segment_timer_digit_boxes(
    binary: np.ndarray,
    expected_count: int,
) -> list[tuple[int, int, int, int]]:
    """Find digit bounding boxes while excluding the colon/period and noise."""
    if binary.ndim != 2:
        raise typer.BadParameter("Preprocessed timer image must be grayscale")

    foreground = (binary > 0).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        foreground,
        connectivity=8,
    )

    components = []
    for component_index in range(1, count):
        x, y, width, height, area = (
            int(value) for value in stats[component_index]
        )
        if area > 0:
            components.append((x, y, width, height, area))

    if not components:
        raise typer.BadParameter("No foreground components found in timer crop")

    max_height = max(component[3] for component in components)
    max_area = max(component[4] for component in components)
    digit_components = [
        component
        for component in components
        if component[3] >= max_height * 0.65
        and component[4] >= max_area * 0.12
    ]
    digit_components.sort(key=lambda component: component[0])

    if len(digit_components) != expected_count:
        summary = [
            {
                "x": x,
                "y": y,
                "width": width,
                "height": height,
                "area": area,
            }
            for x, y, width, height, area in digit_components
        ]
        raise typer.BadParameter(
            f"Detected {len(digit_components)} digit components but "
            f"--value contains {expected_count}: {summary}"
        )

    return [
        (x, y, width, height)
        for x, y, width, height, _ in digit_components
    ]


def _segment_score_digit_boxes(
    binary: np.ndarray,
    expected_count: int,
) -> list[tuple[int, int, int, int]]:
    """Find score digit boxes while rejecting full-height panel borders."""
    foreground = (binary > 0).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        foreground,
        connectivity=8,
    )

    components = []
    for component_index in range(1, count):
        x, y, width, height, area = (
            int(value) for value in stats[component_index]
        )
        if (
            height >= binary.shape[0] * 0.45
            and height < binary.shape[0] * 0.95
            and area >= 100
        ):
            components.append((x, y, width, height, area))

    components.sort(key=lambda component: component[0])
    if len(components) != expected_count:
        raise typer.BadParameter(
            f"Detected {len(components)} score digit components but expected "
            f"{expected_count}: {components}"
        )

    return [(x, y, width, height) for x, y, width, height, _ in components]


def _crop_with_padding(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    padding: int,
) -> np.ndarray:
    """Crop a box with bounded black-background padding."""
    if padding < 0:
        raise typer.BadParameter("--padding must be >= 0")

    x, y, width, height = box
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(image.shape[1], x + width + padding)
    y2 = min(image.shape[0], y + height + padding)
    return image[y1:y2, x1:x2].copy()


def _crop_box(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop a validated x,y,width,height box from an image."""
    x, y, width, height = box
    if x + width > image.shape[1] or y + height > image.shape[0]:
        raise typer.BadParameter(
            f"Icon box {box} exceeds crop size "
            f"{image.shape[1]}x{image.shape[0]}"
        )
    return image[y : y + height, x : x + width].copy()


def _extract_agent_template_crop(
    frame: np.ndarray,
    cropper: Cropper,
    template_type: AgentTemplateType,
    player_index: int,
    killfeed_entry: int,
    killfeed_role: KillfeedRole,
    icon_box: Optional[tuple[int, int, int, int]],
) -> np.ndarray:
    """Extract one detector-ready agent template from a decoded frame."""
    if template_type in {
        AgentTemplateType.PREROUND_ATTACK,
        AgentTemplateType.PREROUND_DEFENSE,
    }:
        if not 0 <= player_index <= 9:
            raise typer.BadParameter("--player-index must be between 0 and 9")
        crop = cropper.crop_player_info_preround(frame)[player_index]["agent_icon"]

        # Existing pre-round templates are 75x50, cut from the 78x52 HUD crop.
        default_box = (3, 1, 75, 50)
        return _crop_box(crop, icon_box or default_box)

    if template_type == AgentTemplateType.ACTIVE:
        if not 0 <= player_index <= 9:
            raise typer.BadParameter("--player-index must be between 0 and 9")
        crop = cropper.crop_player_info(frame)[player_index]["agent_icon"]
        return _crop_box(crop, icon_box) if icon_box else crop.copy()

    if not 0 <= killfeed_entry <= 9:
        raise typer.BadParameter("--killfeed-entry must be between 0 and 9")

    entries = cropper.crop_killfeed(frame)
    if killfeed_entry >= len(entries):
        raise typer.BadParameter(
            f"--killfeed-entry {killfeed_entry} is unavailable "
            f"(only {len(entries)} entries were cropped)"
        )
    entry_crop = entries[killfeed_entry]

    if icon_box is None:
        if killfeed_role == KillfeedRole.KILLER:
            raise typer.BadParameter(
                "--icon-box is required for a killer icon because its horizontal "
                "position changes with the player name"
            )

        # The victim portrait is right-aligned in the 625x35 Champions 2025
        # killfeed. Use the same 66x34 footprint as the existing templates.
        icon_box = (entry_crop.shape[1] - 66, 1, 66, 34)

    crop = _crop_box(entry_crop, icon_box)

    # Killfeed templates are stored facing right (killer orientation). Victim
    # portraits face left, so normalize them before saving.
    if killfeed_role == KillfeedRole.VICTIM:
        crop = cv2.flip(crop, 1)
    return crop


def _agent_template_output_path(
    template_root: Path,
    template_type: AgentTemplateType,
    agent_name: str,
) -> Path:
    """Return the detector path and filename for an agent template."""
    if template_type == AgentTemplateType.PREROUND_ATTACK:
        return template_root / "preround_agents" / "attack" / f"{agent_name}_atk.jpg"
    if template_type == AgentTemplateType.PREROUND_DEFENSE:
        return template_root / "preround_agents" / "defense" / f"{agent_name}_def.jpg"
    if template_type == AgentTemplateType.ACTIVE:
        return template_root / "active_round_agents" / f"{agent_name}.jpg"
    if template_type == AgentTemplateType.KILLFEED_ATTACK:
        return template_root / "killfeed_agents" / "attack" / f"{agent_name}.png"
    return template_root / "killfeed_agents" / "defense" / f"{agent_name}.png"


@app.command(name="agent-icon")
def extract_agent_icon(
    video_path: Path = typer.Option(
        ...,
        "--video",
        help="Path to the 1080p VOD",
    ),
    frame_number: int = typer.Option(
        ...,
        "--frame",
        help="Zero-based video frame containing a clear agent portrait",
    ),
    player_index: int = typer.Option(
        0,
        "--player-index",
        help="HUD player index (0-9); used for pre-round and active templates",
    ),
    agent_name: str = typer.Option(
        ...,
        "--agent",
        help="Agent name used for the output filename, for example phoenix",
    ),
    template_type: AgentTemplateType = typer.Option(
        AgentTemplateType.ACTIVE,
        "--type",
        help=(
            "Template type: preround-attack, preround-defense, active, "
            "killfeed-attack, or killfeed-defense"
        ),
    ),
    killfeed_entry: int = typer.Option(
        0,
        "--killfeed-entry",
        "--entry",
        help="Killfeed row index (0-9); used only for killfeed templates",
    ),
    killfeed_role: KillfeedRole = typer.Option(
        KillfeedRole.VICTIM,
        "--killfeed-role",
        "--role",
        help="Whether the agent is the killer or victim in the selected entry",
    ),
    icon_box: Optional[str] = typer.Option(
        None,
        "--icon-box",
        help=(
            "Optional x,y,width,height inside the selected HUD crop. Required "
            "for killfeed killer portraits; victim portraits are auto-cropped."
        ),
    ),
    output_root: Optional[Path] = typer.Option(
        None,
        "--output-root",
        help="Template root (default: the installed valoscribe templates directory)",
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to HUD config file (default: champs2025.json)",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Replace an existing template",
    ),
) -> None:
    """Extract one of the five detector-ready agent portrait template types."""
    setup_logging()

    if not video_path.exists():
        typer.secho(
            f"Error: Video file not found: {video_path}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    normalized_name = _normalize_agent_name(agent_name)
    parsed_box = _parse_icon_box(icon_box)
    template_root = output_root or Path(__file__).parent.parent / "templates"
    output_path = _agent_template_output_path(
        template_root,
        template_type,
        normalized_name,
    )

    if output_path.exists() and not overwrite:
        typer.secho(
            f"Error: Template already exists: {output_path}\n"
            "Pass --overwrite to replace it.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        frame = _read_video_frame(video_path, frame_number)
        cropper = Cropper(config_path=config_path) if config_path else Cropper()
        template = _extract_agent_template_crop(
            frame=frame,
            cropper=cropper,
            template_type=template_type,
            player_index=player_index,
            killfeed_entry=killfeed_entry,
            killfeed_role=killfeed_role,
            icon_box=parsed_box,
        )

        if template.size == 0:
            raise RuntimeError("The selected HUD crop is empty")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_options = (
            [cv2.IMWRITE_JPEG_QUALITY, 95]
            if output_path.suffix.lower() in {".jpg", ".jpeg"}
            else []
        )
        if not cv2.imwrite(str(output_path), template, write_options):
            raise RuntimeError(f"Could not save template: {output_path}")

        typer.secho("Agent template saved", fg=typer.colors.GREEN)
        typer.echo(f"  type:   {template_type.value}")
        typer.echo(f"  agent:  {normalized_name}")
        typer.echo(f"  frame:  {frame_number}")
        typer.echo(f"  size:   {template.shape[1]}x{template.shape[0]}")
        typer.echo(f"  output: {output_path}")
    except typer.BadParameter:
        raise
    except Exception as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="score-crops")
def extract_score_crops(
    video_path: Path = typer.Argument(..., help="Path to the video file to process"),
    output_dir: Path = typer.Option(
        Path("./score_crops"),
        "--output",
        "-o",
        help="Output directory for crop images",
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to HUD config file (default: champs2025.json)",
    ),
    start_time: Optional[float] = typer.Option(
        None,
        "--start",
        help="Start time in seconds",
    ),
    end_time: Optional[float] = typer.Option(
        None,
        "--end",
        help="End time in seconds",
    ),
    interval: float = typer.Option(
        10.0,
        "--interval",
        "-i",
        help="Time interval between samples in seconds (default: 10s)",
    ),
) -> None:
    """Extract preprocessed score crops from a VOD for template creation."""
    setup_logging()

    if not video_path.exists():
        typer.secho(f"Error: Video file not found: {video_path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    try:
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize cropper
        if config_path:
            cropper = Cropper(config_path=config_path)
        else:
            cropper = Cropper()

        typer.echo(f"Using HUD config: {cropper.config['name']}")

        # Define preprocessing function for template extraction
        def preprocess_crop(crop: np.ndarray) -> np.ndarray:
            """Preprocess score crop for template extraction (white text on black)."""
            # Convert to grayscale
            if len(crop.shape) == 3:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            else:
                gray = crop.copy()

            # Upscale 3x
            h, w = gray.shape
            gray = cv2.resize(gray, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)

            # Use fixed threshold - results in white text on black background
            _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

            # No inversion - keep white text on black background for template matching

            return binary

        # Calculate FPS from interval
        fps = 1.0 / interval

        # Initialize video reader
        with VideoReader(
            video_path,
            fps_filter=fps,
            start_time_sec=start_time,
            end_time_sec=end_time,
        ) as reader:
            typer.echo(f"Reading video: {video_path}")
            typer.echo(f"Resolution: {reader.width}x{reader.height}")
            typer.echo(f"FPS: {reader.fps:.2f}")
            typer.echo(f"Duration: {reader.duration_sec:.2f}s")
            typer.echo(f"Sampling interval: {interval}s")
            typer.echo(f"Output directory: {output_dir}")

            typer.echo("\n" + "=" * 60)
            typer.echo("EXTRACTING SCORE CROPS")
            typer.echo("=" * 60 + "\n")

            frame_count = 0
            saved_count = 0

            for frame_info in reader:
                # Get crops
                team1_crop = cropper.crop_simple_region(frame_info.frame, "team1_score")
                team2_crop = cropper.crop_simple_region(frame_info.frame, "team2_score")

                # Save crops if they exist
                if team1_crop.size > 0 and team2_crop.size > 0:
                    # Preprocess crops (same as score detector)
                    team1_preprocessed = preprocess_crop(team1_crop)
                    team2_preprocessed = preprocess_crop(team2_crop)

                    # Create filenames with timestamp
                    timestamp_str = f"t{int(frame_info.timestamp_sec):05d}"
                    frame_str = f"f{frame_info.frame_number:07d}"
                    base_name = f"{timestamp_str}_{frame_str}"

                    # Save original crops
                    cv2.imwrite(str(output_dir / f"{base_name}_team1_original.png"), team1_crop)
                    cv2.imwrite(str(output_dir / f"{base_name}_team2_original.png"), team2_crop)

                    # Save preprocessed crops
                    cv2.imwrite(str(output_dir / f"{base_name}_team1_preprocessed.png"), team1_preprocessed)
                    cv2.imwrite(str(output_dir / f"{base_name}_team2_preprocessed.png"), team2_preprocessed)

                    saved_count += 1

                    # Display progress
                    typer.secho(
                        f"[{frame_info.timestamp_sec:7.2f}s] Saved crops #{saved_count}",
                        fg=typer.colors.GREEN,
                    )

                frame_count += 1

            # Summary
            typer.echo("\n" + "=" * 60)
            typer.echo("SUMMARY")
            typer.echo("=" * 60)
            typer.echo(f"Frames processed: {frame_count}")
            typer.echo(f"Crop sets saved: {saved_count}")
            typer.echo(f"Output directory: {output_dir}")
            typer.echo(f"\nPreprocessed images can be used to create digit templates (0.png - 9.png)")

    except Exception as e:
        typer.secho(f"\nError: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)


@app.command(name="preround-credit-icon")
def extract_preround_credit_icon(
    video_path: Path = typer.Argument(..., help="Path to the 1080p VOD"),
    frame_number: int = typer.Option(
        ...,
        "--frame",
        help="Zero-based frame containing the pre-round player table",
    ),
    player_index: int = typer.Option(
        0,
        "--player-index",
        help="HUD player row containing a clearly visible credits symbol",
    ),
    output_path: Path = typer.Option(
        Path("./credits_icon_preround.png"),
        "--output",
        "-o",
        help="Output PNG path",
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to HUD config file",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Replace an existing template",
    ),
) -> None:
    """Extract the leftmost credits currency symbol from a pre-round row."""
    setup_logging()

    if output_path.exists() and not overwrite:
        typer.secho(
            f"Error: Template already exists: {output_path}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        frame = _read_video_frame(video_path, frame_number)
        cropper = Cropper(config_path=config_path) if config_path else Cropper()
        players = cropper.crop_player_info_preround(frame)
        if not 0 <= player_index < len(players):
            raise typer.BadParameter(
                f"--player-index must be between 0 and {len(players) - 1}"
            )
        crop = players[player_index]["credits"]
        binary = _preprocess_timer_crop(crop)
        foreground = (binary > 0).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(
            foreground,
            connectivity=8,
        )
        candidates = []
        for component_index in range(1, count):
            x, y, width, height, area = (
                int(value) for value in stats[component_index]
            )
            if area >= 250 and height >= 20:
                candidates.append((x, y, width, height, area))
        if not candidates:
            raise RuntimeError("Could not find a credits symbol component")

        # Currency symbols precede the numeric amount. Ignore tiny sign/dash
        # components and take the leftmost substantial glyph.
        x, y, width, height, _ = min(candidates, key=lambda item: item[0])
        template = _crop_with_padding(binary, (x, y, width, height), padding=5)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), template):
            raise RuntimeError(f"Could not save template: {output_path}")

        typer.secho("Pre-round credits template saved", fg=typer.colors.GREEN)
        typer.echo(f"  frame:  {frame_number}")
        typer.echo(f"  player: {player_index}")
        typer.echo(f"  box:    {(x, y, width, height)}")
        typer.echo(f"  output: {output_path}")
    except typer.BadParameter:
        raise
    except Exception as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="score-digits")
def extract_score_digits(
    video_path: Path = typer.Argument(..., help="Path to the 1080p VOD"),
    frame_number: int = typer.Option(
        ...,
        "--frame",
        help="Zero-based frame containing clearly visible scores",
    ),
    team1_score: int = typer.Option(
        ...,
        "--team1",
        help="Score displayed for the left team",
    ),
    team2_score: int = typer.Option(
        ...,
        "--team2",
        help="Score displayed for the right team",
    ),
    output_dir: Path = typer.Option(
        Path("./score_digits"),
        "--output",
        "-o",
        help="Directory where 0.png through 9.png are accumulated",
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to HUD config file",
    ),
    padding: int = typer.Option(
        5,
        "--padding",
        help="Black margin around each digit in preprocessed pixels",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Replace digit templates that already exist",
    ),
    save_debug: bool = typer.Option(
        False,
        "--save-debug",
        help="Save binary score crops and annotated segmentation",
    ),
) -> None:
    """Split labeled left/right scores into detector-ready digit templates."""
    setup_logging()

    if not video_path.exists():
        typer.secho(
            f"Error: Video file not found: {video_path}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
    if not 0 <= team1_score <= 99 or not 0 <= team2_score <= 99:
        raise typer.BadParameter("--team1 and --team2 must be between 0 and 99")

    try:
        frame = _read_video_frame(video_path, frame_number)
        cropper = Cropper(config_path=config_path) if config_path else Cropper()
        score_values = {
            "team1": str(team1_score),
            "team2": str(team2_score),
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        saved: list[str] = []
        skipped: list[str] = []

        for region_name, labels in score_values.items():
            crop = cropper.crop_simple_region(frame, f"{region_name}_score")
            binary = _preprocess_score_crop(crop)
            boxes = _segment_score_digit_boxes(binary, len(labels))

            for label, box in zip(labels, boxes):
                output_path = output_dir / f"{label}.png"
                if output_path.exists() and not overwrite:
                    skipped.append(label)
                    continue
                digit_crop = _crop_with_padding(binary, box, padding)
                if not cv2.imwrite(str(output_path), digit_crop):
                    raise RuntimeError(f"Could not save template: {output_path}")
                saved.append(label)

            if save_debug:
                debug_dir = output_dir / "debug"
                debug_dir.mkdir(parents=True, exist_ok=True)
                annotated = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
                for label, (x, y, width, height) in zip(labels, boxes):
                    cv2.rectangle(
                        annotated,
                        (x, y),
                        (x + width, y + height),
                        (0, 0, 255),
                        2,
                    )
                    cv2.putText(
                        annotated,
                        label,
                        (x, max(12, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )
                cv2.imwrite(
                    str(debug_dir / f"frame_{frame_number}_{region_name}.png"),
                    annotated,
                )

        present = sorted(path.stem for path in output_dir.glob("[0-9].png"))
        missing = [str(digit) for digit in range(10) if str(digit) not in present]
        typer.secho("Score digit extraction complete", fg=typer.colors.GREEN)
        typer.echo(f"  frame:   {frame_number}")
        typer.echo(f"  score:   {team1_score}-{team2_score}")
        typer.echo(f"  saved:   {saved or 'none'}")
        typer.echo(f"  skipped: {skipped or 'none'}")
        typer.echo(f"  present: {present or 'none'}")
        typer.echo(f"  missing: {missing or 'none (set complete)'}")
        typer.echo(f"  output:  {output_dir}")
    except typer.BadParameter:
        raise
    except Exception as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="score-digits-scan")
def extract_score_digits_scan(
    video_path: Path = typer.Argument(..., help="Path to the 1080p VOD"),
    output_dir: Path = typer.Option(
        ...,
        "--output",
        "-o",
        help="Directory containing at least initial 0.png and 1.png templates",
    ),
    config_path: Path = typer.Option(
        ...,
        "--config",
        "-c",
        help="HUD config matching the broadcast",
    ),
    interval: float = typer.Option(
        1.0,
        "--interval",
        help="Seconds between sampled frames",
    ),
) -> None:
    """Learn missing score digits from monotonic round-score changes."""
    setup_logging()

    if interval <= 0:
        raise typer.BadParameter("--interval must be greater than zero")
    for required_digit in ("0", "1"):
        if not (output_dir / f"{required_digit}.png").is_file():
            raise typer.BadParameter(
                f"{output_dir}/{required_digit}.png is required before scanning"
            )

    cropper = Cropper(config_path=config_path)
    detector = TemplateScoreDetector(cropper, template_dir=output_dir)
    last_scores = [0, 0]
    learned: list[str] = []

    def save_candidate(
        binary: np.ndarray,
        value: int,
    ) -> bool:
        labels = list(str(value))
        try:
            boxes = _segment_score_digit_boxes(binary, len(labels))
        except typer.BadParameter:
            return False
        wrote = False
        for label, box in zip(labels, boxes):
            output_path = output_dir / f"{label}.png"
            if output_path.exists():
                continue
            digit_crop = _crop_with_padding(binary, box, padding=5)
            if not cv2.imwrite(str(output_path), digit_crop):
                raise RuntimeError(f"Could not save template: {output_path}")
            learned.append(label)
            wrote = True
        return wrote

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps
        timestamp = 0.0
        while timestamp < duration:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(timestamp * fps))
            ok, frame = cap.read()
            if not ok:
                timestamp += interval
                continue
            binaries = [
                _preprocess_score_crop(
                    cropper.crop_simple_region(
                        frame,
                        f"team{team_index + 1}_score",
                    )
                )
                for team_index in range(2)
            ]
            results = [
                detector._match_score_region(
                    cropper.crop_simple_region(
                        frame,
                        f"team{team_index + 1}_score",
                    )
                )
                for team_index in range(2)
            ]
            values = [result[0] if result else None for result in results]
            for team_index, value in enumerate(values):
                if value not in {
                    last_scores[team_index],
                    last_scores[team_index] + 1,
                }:
                    values[team_index] = None

            for team_index in range(2):
                other_index = 1 - team_index
                expected = last_scores[team_index] + 1
                other_value = values[other_index]
                if (
                    values[team_index] is None
                    and other_value == last_scores[other_index]
                    and save_candidate(binaries[team_index], expected)
                ):
                    typer.echo(
                        f"[{timestamp:7.2f}s] "
                        f"learned score {expected} for team {team_index + 1}"
                    )
                    detector = TemplateScoreDetector(
                        cropper,
                        template_dir=output_dir,
                    )
                    values[team_index] = expected

            if all(value is not None for value in values):
                for team_index, value in enumerate(values):
                    if last_scores[team_index] <= value <= last_scores[team_index] + 1:
                        last_scores[team_index] = value

            if all((output_dir / f"{digit}.png").is_file() for digit in range(10)):
                break
            timestamp += interval
    finally:
        cap.release()

    present = sorted(path.stem for path in output_dir.glob("[0-9].png"))
    missing = [str(digit) for digit in range(10) if str(digit) not in present]
    typer.secho("Score digit scan complete", fg=typer.colors.GREEN)
    typer.echo(f"  learned: {learned or 'none'}")
    typer.echo(f"  present: {present}")
    typer.echo(f"  missing: {missing or 'none (set complete)'}")
    typer.echo(f"  final observed score: {last_scores[0]}-{last_scores[1]}")


@app.command(name="credits-crops")
def extract_credits_crops(
    video_path: Path = typer.Argument(..., help="Path to the video file to process"),
    output_dir: Path = typer.Option(
        Path("./credits_crops"),
        "--output",
        "-o",
        help="Output directory for crop images",
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to HUD config file (default: champs2025.json)",
    ),
    player_index: int = typer.Option(
        0,
        "--player",
        "-p",
        help="Player index to extract (0-9, or -1 for all players)",
    ),
    start_time: Optional[float] = typer.Option(
        None,
        "--start",
        help="Start time in seconds",
    ),
    end_time: Optional[float] = typer.Option(
        None,
        "--end",
        help="End time in seconds",
    ),
    interval: float = typer.Option(
        10.0,
        "--interval",
        "-i",
        help="Time interval between samples in seconds (default: 10s)",
    ),
) -> None:
    """Extract preprocessed credits crops from a VOD for template creation."""
    setup_logging()

    if not video_path.exists():
        typer.secho(f"Error: Video file not found: {video_path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    try:
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize cropper
        if config_path:
            cropper = Cropper(config_path=config_path)
        else:
            cropper = Cropper()

        typer.echo(f"Using HUD config: {cropper.config['name']}")

        # Define preprocessing function for template extraction
        def preprocess_crop(crop: np.ndarray) -> np.ndarray:
            """Preprocess credits crop for template extraction (white icon on black)."""
            # Convert to grayscale
            if len(crop.shape) == 3:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            else:
                gray = crop.copy()

            # Upscale 3x
            h, w = gray.shape
            gray = cv2.resize(gray, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)

            # Use Otsu's thresholding
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            return binary

        # Calculate FPS from interval
        fps = 1.0 / interval

        # Determine which players to extract
        if player_index == -1:
            player_indices = range(10)
            typer.echo("Extracting credits for all players")
        else:
            player_indices = [player_index]
            typer.echo(f"Extracting credits for player {player_index}")

        # Initialize video reader
        with VideoReader(
            video_path,
            fps_filter=fps,
            start_time_sec=start_time,
            end_time_sec=end_time,
        ) as reader:
            typer.echo(f"Reading video: {video_path}")
            typer.echo(f"Resolution: {reader.width}x{reader.height}")
            typer.echo(f"FPS: {reader.fps:.2f}")
            typer.echo(f"Duration: {reader.duration_sec:.2f}s")
            typer.echo(f"Sampling interval: {interval}s")
            typer.echo(f"Output directory: {output_dir}")

            typer.echo("\n" + "=" * 60)
            typer.echo("EXTRACTING CREDITS CROPS")
            typer.echo("=" * 60 + "\n")

            frame_count = 0
            saved_count = 0

            for frame_info in reader:
                # Get player info crops
                player_crops = cropper.crop_player_info(frame_info.frame)

                # Extract credits for each player
                for p_idx in player_indices:
                    if p_idx >= len(player_crops):
                        continue

                    player_crop_data = player_crops[p_idx]
                    side = player_crop_data.get("side", "unknown")

                    # Get credits crop
                    if "credits" not in player_crop_data:
                        continue

                    credits_crop = player_crop_data["credits"]

                    # Save crop if it exists
                    if credits_crop.size > 0:
                        # Preprocess crop
                        credits_preprocessed = preprocess_crop(credits_crop)

                        # Create filename with timestamp and player info
                        timestamp_str = f"t{int(frame_info.timestamp_sec):05d}"
                        frame_str = f"f{frame_info.frame_number:07d}"
                        player_str = f"p{p_idx}_{side}"
                        base_name = f"{timestamp_str}_{frame_str}_{player_str}"

                        # Save original crop
                        cv2.imwrite(
                            str(output_dir / f"{base_name}_credits_original.png"),
                            credits_crop
                        )

                        # Save preprocessed crop
                        cv2.imwrite(
                            str(output_dir / f"{base_name}_credits_preprocessed.png"),
                            credits_preprocessed
                        )

                        saved_count += 1

                        # Display progress
                        typer.secho(
                            f"[{frame_info.timestamp_sec:7.2f}s] Player {p_idx} ({side}): Saved crop #{saved_count}",
                            fg=typer.colors.GREEN,
                        )

                frame_count += 1

            # Summary
            typer.echo("\n" + "=" * 60)
            typer.echo("SUMMARY")
            typer.echo("=" * 60)
            typer.echo(f"Frames processed: {frame_count}")
            typer.echo(f"Crops saved: {saved_count}")
            typer.echo(f"Output directory: {output_dir}")
            typer.echo(f"\nPreprocessed images can be used to create credits icon template")

    except Exception as e:
        typer.secho(f"\nError: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)


@app.command(name="preround-credits-crops")
def extract_preround_credits_crops(
    video_path: Path = typer.Argument(..., help="Path to the video file to process"),
    output_dir: Path = typer.Option(
        Path("./preround_credits_crops"),
        "--output",
        "-o",
        help="Output directory for crop images",
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to HUD config file (default: champs2025.json)",
    ),
    player_index: int = typer.Option(
        0,
        "--player",
        "-p",
        help="Player index to extract (0-9, or -1 for all players)",
    ),
    start_time: Optional[float] = typer.Option(
        None,
        "--start",
        help="Start time in seconds",
    ),
    end_time: Optional[float] = typer.Option(
        None,
        "--end",
        help="End time in seconds",
    ),
    interval: float = typer.Option(
        10.0,
        "--interval",
        "-i",
        help="Time interval between samples in seconds (default: 10s)",
    ),
) -> None:
    """Extract preprocessed pre-round credits crops from a VOD for template creation."""
    setup_logging()

    if not video_path.exists():
        typer.secho(f"Error: Video file not found: {video_path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    try:
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize cropper
        if config_path:
            cropper = Cropper(config_path=config_path)
        else:
            cropper = Cropper()

        typer.echo(f"Using HUD config: {cropper.config['name']}")

        # Define preprocessing function for template extraction
        def preprocess_crop(crop: np.ndarray) -> np.ndarray:
            """Preprocess pre-round credits crop for template extraction (white icon on black)."""
            # Convert to grayscale
            if len(crop.shape) == 3:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            else:
                gray = crop.copy()

            # Upscale 3x
            h, w = gray.shape
            gray = cv2.resize(gray, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)

            # Use Otsu's thresholding
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            return binary

        # Calculate FPS from interval
        fps = 1.0 / interval

        # Determine which players to extract
        if player_index == -1:
            player_indices = range(10)
            typer.echo("Extracting pre-round credits for all players")
        else:
            player_indices = [player_index]
            typer.echo(f"Extracting pre-round credits for player {player_index}")

        # Initialize video reader
        with VideoReader(
            video_path,
            fps_filter=fps,
            start_time_sec=start_time,
            end_time_sec=end_time,
        ) as reader:
            typer.echo(f"Reading video: {video_path}")
            typer.echo(f"Resolution: {reader.width}x{reader.height}")
            typer.echo(f"FPS: {reader.fps:.2f}")
            typer.echo(f"Duration: {reader.duration_sec:.2f}s")
            typer.echo(f"Sampling interval: {interval}s")
            typer.echo(f"Output directory: {output_dir}")

            typer.echo("\n" + "=" * 60)
            typer.echo("EXTRACTING PRE-ROUND CREDITS CROPS")
            typer.echo("=" * 60 + "\n")

            frame_count = 0
            saved_count = 0

            for frame_info in reader:
                # Get pre-round player info crops
                player_crops = cropper.crop_player_info_preround(frame_info.frame)

                # Extract credits for each player
                for p_idx in player_indices:
                    if p_idx >= len(player_crops):
                        continue

                    player_crop_data = player_crops[p_idx]
                    side = player_crop_data.get("side", "unknown")

                    # Get credits crop
                    if "credits" not in player_crop_data:
                        continue

                    credits_crop = player_crop_data["credits"]

                    # Save crop if it exists
                    if credits_crop.size > 0:
                        # Preprocess crop
                        credits_preprocessed = preprocess_crop(credits_crop)

                        # Create filename with timestamp and player info
                        timestamp_str = f"t{int(frame_info.timestamp_sec):05d}"
                        frame_str = f"f{frame_info.frame_number:07d}"
                        player_str = f"p{p_idx}_{side}"
                        base_name = f"{timestamp_str}_{frame_str}_{player_str}"

                        # Save original crop
                        cv2.imwrite(
                            str(output_dir / f"{base_name}_preround_credits_original.png"),
                            credits_crop
                        )

                        # Save preprocessed crop
                        cv2.imwrite(
                            str(output_dir / f"{base_name}_preround_credits_preprocessed.png"),
                            credits_preprocessed
                        )

                        saved_count += 1

                        # Display progress
                        typer.secho(
                            f"[{frame_info.timestamp_sec:7.2f}s] Player {p_idx} ({side}): Saved crop #{saved_count}",
                            fg=typer.colors.GREEN,
                        )

                frame_count += 1

            # Summary
            typer.echo("\n" + "=" * 60)
            typer.echo("SUMMARY")
            typer.echo("=" * 60)
            typer.echo(f"Frames processed: {frame_count}")
            typer.echo(f"Crops saved: {saved_count}")
            typer.echo(f"Output directory: {output_dir}")
            typer.echo(f"\nPreprocessed images can be used to create pre-round credits icon template")

    except Exception as e:
        typer.secho(f"\nError: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)


@app.command(name="timer-digits")
def extract_timer_digits(
    video_path: Path = typer.Argument(
        ...,
        help="Path to the 1080p VOD",
    ),
    frame_number: int = typer.Option(
        ...,
        "--frame",
        help="Zero-based frame containing a clear timer",
    ),
    timer_value: str = typer.Option(
        ...,
        "--value",
        help="Visible timer value in m:ss or ss.cc format",
    ),
    output_dir: Path = typer.Option(
        Path("./timer_digits"),
        "--output",
        "-o",
        help="Directory where 0.png through 9.png are accumulated",
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to HUD config file (default: champs2025.json)",
    ),
    padding: int = typer.Option(
        5,
        "--padding",
        help="Black margin around each segmented digit in preprocessed pixels",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Replace digit templates that already exist",
    ),
    save_debug: bool = typer.Option(
        False,
        "--save-debug",
        help="Save the source timer crop, binary image, and annotated boxes",
    ),
) -> None:
    """Split a labeled timer frame into detector-ready digit templates."""
    setup_logging()

    if not video_path.exists():
        typer.secho(
            f"Error: Video file not found: {video_path}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        labels = _parse_timer_value(timer_value)
        frame = _read_video_frame(video_path, frame_number)
        cropper = Cropper(config_path=config_path) if config_path else Cropper()
        timer_crop = cropper.crop_simple_region(frame, "round_timer")
        if timer_crop.size == 0:
            raise RuntimeError("Configured round_timer crop is empty")

        binary = _preprocess_timer_crop(timer_crop)
        boxes = _segment_timer_digit_boxes(binary, len(labels))
        output_dir.mkdir(parents=True, exist_ok=True)

        saved = []
        skipped = []
        for label, box in zip(labels, boxes):
            output_path = output_dir / f"{label}.png"
            if output_path.exists() and not overwrite:
                skipped.append(label)
                continue

            digit_crop = _crop_with_padding(binary, box, padding)
            if not cv2.imwrite(str(output_path), digit_crop):
                raise RuntimeError(f"Could not save template: {output_path}")
            saved.append(label)

        if save_debug:
            debug_dir = output_dir / "debug"
            debug_dir.mkdir(parents=True, exist_ok=True)
            base_name = f"frame_{frame_number}_{timer_value.replace(':', '-').replace('.', '-')}"
            cv2.imwrite(str(debug_dir / f"{base_name}_original.png"), timer_crop)
            cv2.imwrite(str(debug_dir / f"{base_name}_binary.png"), binary)

            annotated = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
            for label, (x, y, width, height) in zip(labels, boxes):
                cv2.rectangle(
                    annotated,
                    (x, y),
                    (x + width, y + height),
                    (0, 0, 255),
                    2,
                )
                cv2.putText(
                    annotated,
                    label,
                    (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
            cv2.imwrite(
                str(debug_dir / f"{base_name}_annotated.png"),
                annotated,
            )

        present = sorted(
            path.stem
            for path in output_dir.glob("[0-9].png")
            if path.stem.isdigit()
        )
        missing = [str(digit) for digit in range(10) if str(digit) not in present]

        typer.secho("Timer digit extraction complete", fg=typer.colors.GREEN)
        typer.echo(f"  frame:   {frame_number}")
        typer.echo(f"  value:   {timer_value}")
        typer.echo(f"  boxes:   {boxes}")
        typer.echo(f"  saved:   {saved or 'none'}")
        typer.echo(f"  skipped: {skipped or 'none'}")
        typer.echo(f"  output:  {output_dir}")
        typer.echo(f"  present: {present or 'none'}")
        typer.echo(f"  missing: {missing or 'none (set complete)'}")
    except typer.BadParameter:
        raise
    except Exception as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command(name="timer-crops")
def extract_timer_crops(
    video_path: Path = typer.Argument(..., help="Path to the video file to process"),
    output_dir: Path = typer.Option(
        Path("./timer_crops"),
        "--output",
        "-o",
        help="Output directory for crop images",
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to HUD config file (default: champs2025.json)",
    ),
    start_time: Optional[float] = typer.Option(
        None,
        "--start",
        help="Start time in seconds",
    ),
    end_time: Optional[float] = typer.Option(
        None,
        "--end",
        help="End time in seconds",
    ),
    interval: float = typer.Option(
        10.0,
        "--interval",
        "-i",
        help="Time interval between samples in seconds (default: 10s)",
    ),
) -> None:
    """Extract preprocessed timer crops from a VOD for template creation."""
    setup_logging()

    if not video_path.exists():
        typer.secho(f"Error: Video file not found: {video_path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    try:
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize cropper
        if config_path:
            cropper = Cropper(config_path=config_path)
        else:
            cropper = Cropper()

        typer.echo(f"Using HUD config: {cropper.config['name']}")

        # Calculate FPS from interval
        fps = 1.0 / interval

        # Initialize video reader
        with VideoReader(
            video_path,
            fps_filter=fps,
            start_time_sec=start_time,
            end_time_sec=end_time,
        ) as reader:
            typer.echo(f"Reading video: {video_path}")
            typer.echo(f"Resolution: {reader.width}x{reader.height}")
            typer.echo(f"FPS: {reader.fps:.2f}")
            typer.echo(f"Duration: {reader.duration_sec:.2f}s")
            typer.echo(f"Sampling interval: {interval}s")
            typer.echo(f"Output directory: {output_dir}")

            typer.echo("\n" + "=" * 60)
            typer.echo("EXTRACTING TIMER CROPS")
            typer.echo("=" * 60 + "\n")

            frame_count = 0
            saved_count = 0

            for frame_info in reader:
                # Get timer crop
                timer_crop = cropper.crop_simple_region(frame_info.frame, "round_timer")

                # Save crop if it exists
                if timer_crop.size > 0:
                    # Preprocess crop (same as score detector)
                    timer_preprocessed = _preprocess_timer_crop(timer_crop)

                    # Create filename with timestamp
                    timestamp_str = f"t{int(frame_info.timestamp_sec):05d}"
                    frame_str = f"f{frame_info.frame_number:07d}"
                    base_name = f"{timestamp_str}_{frame_str}"

                    # Save original crop
                    cv2.imwrite(str(output_dir / f"{base_name}_timer_original.png"), timer_crop)

                    # Save preprocessed crop
                    cv2.imwrite(str(output_dir / f"{base_name}_timer_preprocessed.png"), timer_preprocessed)

                    saved_count += 1

                    # Display progress
                    typer.secho(
                        f"[{frame_info.timestamp_sec:7.2f}s] Saved crop #{saved_count}",
                        fg=typer.colors.GREEN,
                    )

                frame_count += 1

            # Summary
            typer.echo("\n" + "=" * 60)
            typer.echo("SUMMARY")
            typer.echo("=" * 60)
            typer.echo(f"Frames processed: {frame_count}")
            typer.echo(f"Crops saved: {saved_count}")
            typer.echo(f"Output directory: {output_dir}")
            typer.echo(
                "\nPreprocessed images can be passed to timer-digits; "
                "the detector does not require colon.png"
            )

    except Exception as e:
        typer.secho(f"\nError: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)




@app.command(name="dead-credits-crops")
def extract_dead_credits_crops(
    video_path: Path = typer.Argument(..., help="Path to the video file to process"),
    output_dir: Path = typer.Option(
        Path("./dead_credits_crops"),
        "--output",
        "-o",
        help="Output directory for crop images",
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to HUD config file (default: champs2025.json)",
    ),
    player_index: int = typer.Option(
        0,
        "--player",
        "-p",
        help="Player index to extract (0-9, or -1 for all players)",
    ),
    start_time: Optional[float] = typer.Option(
        None,
        "--start",
        help="Start time in seconds",
    ),
    end_time: Optional[float] = typer.Option(
        None,
        "--end",
        help="End time in seconds",
    ),
    interval: float = typer.Option(
        10.0,
        "--interval",
        "-i",
        help="Time interval between samples in seconds (default: 10s)",
    ),
) -> None:
    """Extract preprocessed dead_credits crops from a VOD for template creation."""
    setup_logging()

    if not video_path.exists():
        typer.secho(f"Error: Video file not found: {video_path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    try:
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize cropper
        if config_path:
            cropper = Cropper(config_path=config_path)
        else:
            cropper = Cropper()

        typer.echo(f"Using HUD config: {cropper.config['name']}")

        # Define preprocessing function for template extraction
        def preprocess_crop(crop: np.ndarray) -> np.ndarray:
            """Preprocess dead_credits crop for template extraction (white icon on black)."""
            # Convert to grayscale
            if len(crop.shape) == 3:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            else:
                gray = crop.copy()

            # Upscale 3x
            h, w = gray.shape
            gray = cv2.resize(gray, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)

            # Use Otsu's thresholding
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            return binary

        # Calculate FPS from interval
        fps = 1.0 / interval

        # Determine which players to extract
        if player_index == -1:
            player_indices = range(10)
            typer.echo("Extracting dead_credits for all players")
        else:
            player_indices = [player_index]
            typer.echo(f"Extracting dead_credits for player {player_index}")

        # Initialize video reader
        with VideoReader(
            video_path,
            fps_filter=fps,
            start_time_sec=start_time,
            end_time_sec=end_time,
        ) as reader:
            typer.echo(f"Reading video: {video_path}")
            typer.echo(f"Resolution: {reader.width}x{reader.height}")
            typer.echo(f"FPS: {reader.fps:.2f}")
            typer.echo(f"Duration: {reader.duration_sec:.2f}s")
            typer.echo(f"Sampling interval: {interval}s")
            typer.echo(f"Output directory: {output_dir}")

            typer.echo("\n" + "=" * 60)
            typer.echo("EXTRACTING DEAD_CREDITS CROPS")
            typer.echo("=" * 60 + "\n")

            frame_count = 0
            saved_count = 0

            for frame_info in reader:
                # Get player info crops
                player_crops = cropper.crop_player_info(frame_info.frame)

                # Extract dead_credits for each player
                for p_idx in player_indices:
                    if p_idx >= len(player_crops):
                        continue

                    player_crop_data = player_crops[p_idx]
                    side = player_crop_data.get("side", "unknown")

                    # Get dead_credits crop
                    if "dead_credits" not in player_crop_data:
                        continue

                    dead_credits_crop = player_crop_data["dead_credits"]

                    # Save crop if it exists
                    if dead_credits_crop.size > 0:
                        # Preprocess crop
                        dead_credits_preprocessed = preprocess_crop(dead_credits_crop)

                        # Create filename with timestamp and player info
                        timestamp_str = f"t{int(frame_info.timestamp_sec):05d}"
                        frame_str = f"f{frame_info.frame_number:07d}"
                        player_str = f"p{p_idx}_{side}"
                        base_name = f"{timestamp_str}_{frame_str}_{player_str}"

                        # Save original crop
                        cv2.imwrite(
                            str(output_dir / f"{base_name}_dead_credits_original.png"),
                            dead_credits_crop
                        )

                        # Save preprocessed crop
                        cv2.imwrite(
                            str(output_dir / f"{base_name}_dead_credits_preprocessed.png"),
                            dead_credits_preprocessed
                        )

                        saved_count += 1

                        # Display progress
                        typer.secho(
                            f"[{frame_info.timestamp_sec:7.2f}s] Player {p_idx} ({side}): Saved crop #{saved_count}",
                            fg=typer.colors.GREEN,
                        )

                frame_count += 1

            # Summary
            typer.echo("\n" + "=" * 60)
            typer.echo("SUMMARY")
            typer.echo("=" * 60)
            typer.echo(f"Frames processed: {frame_count}")
            typer.echo(f"Crops saved: {saved_count}")
            typer.echo(f"Output directory: {output_dir}")
            typer.echo(f"\nPreprocessed images can be used to create dead_credits icon template")

    except Exception as e:
        typer.secho(f"\nError: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)


@app.command(name="health-crops")
def extract_health_crops(
    video_path: Path = typer.Argument(..., help="Path to the video file to process"),
    output_dir: Path = typer.Option(
        Path("./health_crops"),
        "--output",
        "-o",
        help="Output directory for crop images",
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to HUD config file (default: champs2025.json)",
    ),
    player_index: int = typer.Option(
        0,
        "--player",
        "-p",
        help="Player index to extract (0-9, or -1 for all players)",
    ),
    start_time: Optional[float] = typer.Option(
        None,
        "--start",
        help="Start time in seconds",
    ),
    end_time: Optional[float] = typer.Option(
        None,
        "--end",
        help="End time in seconds",
    ),
    interval: float = typer.Option(
        10.0,
        "--interval",
        "-i",
        help="Time interval between samples in seconds (default: 10s)",
    ),
) -> None:
    """Extract preprocessed health crops from a VOD for template creation."""
    setup_logging()

    if not video_path.exists():
        typer.secho(f"Error: Video file not found: {video_path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    try:
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize cropper
        if config_path:
            cropper = Cropper(config_path=config_path)
        else:
            cropper = Cropper()

        typer.echo(f"Using HUD config: {cropper.config['name']}")

        # Define preprocessing function for template extraction
        def preprocess_crop(crop: np.ndarray) -> np.ndarray:
            """Preprocess health crop for template extraction (white text on black)."""
            # Convert to grayscale
            if len(crop.shape) == 3:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            else:
                gray = crop.copy()

            # Upscale 3x
            h, w = gray.shape
            gray = cv2.resize(gray, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)

            # Use Otsu's thresholding
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            return binary

        # Calculate FPS from interval
        fps = 1.0 / interval

        # Determine which players to extract
        if player_index == -1:
            player_indices = range(10)
            typer.echo("Extracting health for all players")
        else:
            player_indices = [player_index]
            typer.echo(f"Extracting health for player {player_index}")

        # Initialize video reader
        with VideoReader(
            video_path,
            fps_filter=fps,
            start_time_sec=start_time,
            end_time_sec=end_time,
        ) as reader:
            typer.echo(f"Reading video: {video_path}")
            typer.echo(f"Resolution: {reader.width}x{reader.height}")
            typer.echo(f"FPS: {reader.fps:.2f}")
            typer.echo(f"Duration: {reader.duration_sec:.2f}s")
            typer.echo(f"Sampling interval: {interval}s")
            typer.echo(f"Output directory: {output_dir}")

            typer.echo("\n" + "=" * 60)
            typer.echo("EXTRACTING HEALTH CROPS")
            typer.echo("=" * 60 + "\n")

            frame_count = 0
            saved_count = 0

            for frame_info in reader:
                # Get player info crops
                player_crops = cropper.crop_player_info(frame_info.frame)

                # Extract health for each player
                for p_idx in player_indices:
                    if p_idx >= len(player_crops):
                        continue

                    player_crop_data = player_crops[p_idx]
                    side = player_crop_data.get("side", "unknown")

                    # Get health crop
                    if "health" not in player_crop_data:
                        continue

                    health_crop = player_crop_data["health"]

                    # Save crop if it exists
                    if health_crop.size > 0:
                        # Preprocess crop
                        health_preprocessed = preprocess_crop(health_crop)

                        # Create filename with timestamp and player info
                        timestamp_str = f"t{int(frame_info.timestamp_sec):05d}"
                        frame_str = f"f{frame_info.frame_number:07d}"
                        player_str = f"p{p_idx}_{side}"
                        base_name = f"{timestamp_str}_{frame_str}_{player_str}"

                        # Save original crop
                        cv2.imwrite(
                            str(output_dir / f"{base_name}_health_original.png"),
                            health_crop
                        )

                        # Save preprocessed crop
                        cv2.imwrite(
                            str(output_dir / f"{base_name}_health_preprocessed.png"),
                            health_preprocessed
                        )

                        saved_count += 1

                        # Display progress
                        typer.secho(
                            f"[{frame_info.timestamp_sec:7.2f}s] Player {p_idx} ({side}): Saved crop #{saved_count}",
                            fg=typer.colors.GREEN,
                        )

                frame_count += 1

            # Summary
            typer.echo("\n" + "=" * 60)
            typer.echo("SUMMARY")
            typer.echo("=" * 60)
            typer.echo(f"Frames processed: {frame_count}")
            typer.echo(f"Crops saved: {saved_count}")
            typer.echo(f"Output directory: {output_dir}")
            typer.echo(f"\nPreprocessed images can be used to create health digit templates")

    except Exception as e:
        typer.secho(f"\nError: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)


@app.command(name="armor-crops")
def extract_armor_crops(
    video_path: Path = typer.Argument(..., help="Path to the video file to process"),
    output_dir: Path = typer.Option(
        Path("./armor_crops"),
        "--output",
        "-o",
        help="Output directory for crop images",
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to HUD config file (default: champs2025.json)",
    ),
    player_index: int = typer.Option(
        0,
        "--player",
        "-p",
        help="Player index to extract (0-9, or -1 for all players)",
    ),
    start_time: Optional[float] = typer.Option(
        None,
        "--start",
        help="Start time in seconds",
    ),
    end_time: Optional[float] = typer.Option(
        None,
        "--end",
        help="End time in seconds",
    ),
    interval: float = typer.Option(
        10.0,
        "--interval",
        "-i",
        help="Time interval between samples in seconds (default: 10s)",
    ),
) -> None:
    """Extract preprocessed armor crops from a VOD for template creation."""
    setup_logging()

    if not video_path.exists():
        typer.secho(f"Error: Video file not found: {video_path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    try:
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize cropper
        if config_path:
            cropper = Cropper(config_path=config_path)
        else:
            cropper = Cropper()

        typer.echo(f"Using HUD config: {cropper.config['name']}")

        # Define preprocessing function for template extraction
        def preprocess_crop(crop: np.ndarray) -> np.ndarray:
            """Preprocess armor crop for template extraction."""
            # Convert to grayscale
            if len(crop.shape) == 3:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            else:
                gray = crop.copy()

            # Upscale 2x for better detail
            h, w = gray.shape
            gray = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

            # Use Otsu's thresholding
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            return binary

        # Calculate FPS from interval
        fps = 1.0 / interval

        # Determine which players to extract
        if player_index == -1:
            player_indices = range(10)
            typer.echo("Extracting armor for all players")
        else:
            player_indices = [player_index]
            typer.echo(f"Extracting armor for player {player_index}")

        # Initialize video reader
        with VideoReader(
            video_path,
            fps_filter=fps,
            start_time_sec=start_time,
            end_time_sec=end_time,
        ) as reader:
            typer.echo(f"Reading video: {video_path}")
            typer.echo(f"Resolution: {reader.width}x{reader.height}")
            typer.echo(f"FPS: {reader.fps:.2f}")
            typer.echo(f"Duration: {reader.duration_sec:.2f}s")
            typer.echo(f"Sampling interval: {interval}s")
            typer.echo(f"Output directory: {output_dir}")

            typer.echo("\n" + "=" * 60)
            typer.echo("EXTRACTING ARMOR CROPS")
            typer.echo("=" * 60 + "\n")

            frame_count = 0
            saved_count = 0

            for frame_info in reader:
                # Get player info crops
                player_crops = cropper.crop_player_info(frame_info.frame)

                # Extract armor for each player
                for p_idx in player_indices:
                    if p_idx >= len(player_crops):
                        continue

                    player_crop_data = player_crops[p_idx]
                    side = player_crop_data.get("side", "unknown")

                    # Get armor crop
                    if "armor" not in player_crop_data:
                        continue

                    armor_crop = player_crop_data["armor"]

                    # Save crop if it exists
                    if armor_crop.size > 0:
                        # Preprocess crop
                        armor_preprocessed = preprocess_crop(armor_crop)

                        # Create filename with timestamp and player info
                        timestamp_str = f"t{int(frame_info.timestamp_sec):05d}"
                        frame_str = f"f{frame_info.frame_number:07d}"
                        player_str = f"p{p_idx}_{side}"
                        base_name = f"{timestamp_str}_{frame_str}_{player_str}"

                        # Save original crop
                        cv2.imwrite(
                            str(output_dir / f"{base_name}_armor_original.png"),
                            armor_crop
                        )

                        # Save preprocessed crop
                        cv2.imwrite(
                            str(output_dir / f"{base_name}_armor_preprocessed.png"),
                            armor_preprocessed
                        )

                        saved_count += 1

                        # Display progress
                        typer.secho(
                            f"[{frame_info.timestamp_sec:7.2f}s] Player {p_idx} ({side}): Saved crop #{saved_count}",
                            fg=typer.colors.GREEN,
                        )

                frame_count += 1

            # Summary
            typer.echo("\n" + "=" * 60)
            typer.echo("SUMMARY")
            typer.echo("=" * 60)
            typer.echo(f"Frames processed: {frame_count}")
            typer.echo(f"Crops saved: {saved_count}")
            typer.echo(f"Output directory: {output_dir}")
            typer.echo(f"\nPreprocessed images can be used to create armor templates")

    except Exception as e:
        typer.secho(f"\nError: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)


@app.command(name="killfeed-crops")
def extract_killfeed_crops(
    video_path: Path = typer.Argument(..., help="Path to the video file to process"),
    output_dir: Path = typer.Option(
        Path("./killfeed_crops"),
        "--output",
        "-o",
        help="Output directory for crop images",
    ),
    config_path: Optional[Path] = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to HUD config file (default: champs2025.json)",
    ),
    entry_index: int = typer.Option(
        0,
        "--entry",
        "-e",
        help="Killfeed entry index to extract (0-9, or -1 for all entries)",
    ),
    start_time: Optional[float] = typer.Option(
        None,
        "--start",
        help="Start time in seconds",
    ),
    end_time: Optional[float] = typer.Option(
        None,
        "--end",
        help="End time in seconds",
    ),
    interval: float = typer.Option(
        10.0,
        "--interval",
        "-i",
        help="Time interval between samples in seconds (default: 10s)",
    ),
) -> None:
    """Extract preprocessed killfeed crops from a VOD for template creation."""
    setup_logging()

    if not video_path.exists():
        typer.secho(f"Error: Video file not found: {video_path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    try:
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize cropper
        if config_path:
            cropper = Cropper(config_path=config_path)
        else:
            cropper = Cropper()

        typer.echo(f"Using HUD config: {cropper.config['name']}")

        # Define preprocessing function for template extraction
        def preprocess_crop(crop: np.ndarray) -> np.ndarray:
            """Preprocess killfeed crop for OCR (white text on black background)."""
            # Convert to grayscale
            if len(crop.shape) == 3:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            else:
                gray = crop.copy()

            # Upscale 2x for better OCR
            h, w = gray.shape
            gray = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

            # Use Otsu's thresholding
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            return binary

        # Calculate FPS from interval
        fps = 1.0 / interval

        # Determine which entries to extract
        if entry_index == -1:
            entry_indices = range(10)
            typer.echo("Extracting all killfeed entries (0-9)")
        else:
            entry_indices = [entry_index]
            typer.echo(f"Extracting killfeed entry {entry_index}")

        # Initialize video reader
        with VideoReader(
            video_path,
            fps_filter=fps,
            start_time_sec=start_time,
            end_time_sec=end_time,
        ) as reader:
            typer.echo(f"Reading video: {video_path}")
            typer.echo(f"Resolution: {reader.width}x{reader.height}")
            typer.echo(f"FPS: {reader.fps:.2f}")
            typer.echo(f"Duration: {reader.duration_sec:.2f}s")
            typer.echo(f"Sampling interval: {interval}s")
            typer.echo(f"Output directory: {output_dir}")

            typer.echo("\n" + "=" * 60)
            typer.echo("EXTRACTING KILLFEED CROPS")
            typer.echo("=" * 60 + "\n")

            frame_count = 0
            saved_count = 0

            for frame_info in reader:
                # Get killfeed entry crops
                killfeed_entries = cropper.crop_killfeed(frame_info.frame)

                # Extract each killfeed entry
                for e_idx in entry_indices:
                    if e_idx >= len(killfeed_entries):
                        continue

                    killfeed_crop = killfeed_entries[e_idx]

                    # Save crop if it exists
                    if killfeed_crop.size > 0:
                        # Preprocess crop
                        killfeed_preprocessed = preprocess_crop(killfeed_crop)

                        # Create filename with timestamp and entry info
                        timestamp_str = f"t{int(frame_info.timestamp_sec):05d}"
                        frame_str = f"f{frame_info.frame_number:07d}"
                        entry_str = f"entry{e_idx}"
                        base_name = f"{timestamp_str}_{frame_str}_{entry_str}"

                        # Save original crop
                        cv2.imwrite(
                            str(output_dir / f"{base_name}_killfeed_original.png"),
                            killfeed_crop
                        )

                        # Save preprocessed crop
                        cv2.imwrite(
                            str(output_dir / f"{base_name}_killfeed_preprocessed.png"),
                            killfeed_preprocessed
                        )

                        saved_count += 1

                        # Display progress
                        typer.secho(
                            f"[{frame_info.timestamp_sec:7.2f}s] Entry {e_idx}: Saved crop #{saved_count}",
                            fg=typer.colors.GREEN,
                        )

                frame_count += 1

            # Summary
            typer.echo("\n" + "=" * 60)
            typer.echo("SUMMARY")
            typer.echo("=" * 60)
            typer.echo(f"Frames processed: {frame_count}")
            typer.echo(f"Crops saved: {saved_count}")
            typer.echo(f"Output directory: {output_dir}")
            typer.echo(f"\nPreprocessed images can be used for killfeed OCR analysis")

    except Exception as e:
        typer.secho(f"\nError: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
