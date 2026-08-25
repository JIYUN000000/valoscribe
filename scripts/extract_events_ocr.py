#!/usr/bin/env python3
"""Produce a Valoscribe event log from a map video using OCR instead of template matching.

Only the three event types highlight extraction consumes are emitted: ``kill``,
``round_start`` and ``round_end``. No match metadata is required -- player labels come
from the killfeed text itself and teams come from the killfeed row colour, so the output
feeds ``extract_round_clips.py`` and ``extract_highlights_hybrid.py`` unchanged.

Pipeline:
  1. sample frames, read the killfeed block with EasyOCR, classify each row's team
     colours, and read the scoreboard digits;
  2. fold OCR spelling variants together -- a map has a fixed roster, so the most
     frequent labels are the real players and rarer variants snap onto them;
  3. turn score changes into round boundaries and killfeed rows into deduplicated kills.

Example:
    uv run python scripts/extract_events_ocr.py \
      --video vods/map1.mp4 \
      --output output/event_log.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from valoscribe.detectors.cropper import Cropper

# EasyOCR reads this HUD's condensed font far better than Tesseract does, and needs no
# thresholding to do it. Imported lazily so --help works without the dependency.
_READER = None

# Glyph pairs EasyOCR swaps consistently on this font. Applied only to the matching key,
# never to the label that gets written out.
GLYPH_FOLD = str.maketrans({"0": "O", "1": "I", "5": "S", "6": "G", "8": "B", "2": "Z"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract kill / round events from a Valorant VOD using OCR."
    )
    parser.add_argument("--video", required=True, type=Path, help="Map video path")
    parser.add_argument("--output", required=True, type=Path, help="event_log.jsonl path")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="HUD config JSON (default: bundled champs2025.json)",
    )
    parser.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    parser.add_argument(
        "--end", type=float, default=None, help="End time in seconds (default: whole video)"
    )
    parser.add_argument(
        "--step",
        type=float,
        default=2.0,
        help=(
            "Sampling interval while waiting for a round to start, or the only interval "
            "when --no-timer disables gating (default: 2.0)"
        ),
    )
    parser.add_argument(
        "--round-step",
        type=float,
        default=1.0,
        help=(
            "Sampling interval while a round is in progress. Fast multi-kills can push a "
            "killfeed row off before a coarser interval ever samples it, so this defaults "
            "tighter than --step; ignored with --no-timer (default: 1.0)"
        ),
    )
    parser.add_argument(
        "--block-height",
        type=int,
        default=180,
        help="Killfeed rows occupy only the top of the configured region (default: 180)",
    )
    parser.add_argument(
        "--upscale", type=float, default=2.0, help="Killfeed upscale before OCR (default: 2.0)"
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.30,
        help="Discard OCR boxes below this confidence (default: 0.30)",
    )
    parser.add_argument(
        "--snap-ratio",
        type=float,
        default=0.72,
        help="Similarity needed to fold a spelling variant into a roster entry",
    )
    parser.add_argument(
        "--roster-size", type=int, default=10, help="Players on a map (default: 10)"
    )
    parser.add_argument(
        "--no-timer",
        action="store_true",
        help=(
            "Disable state-machine gating: read killfeed+score on every frame instead of "
            "only while a round is in progress, and skip clock OCR entirely"
        ),
    )
    parser.add_argument(
        "--max-wait",
        type=float,
        default=300.0,
        help=(
            "Seconds to wait for a clock reset before forcing a round start anyway "
            "(default: 300; observed halftime breaks run up to ~190s)"
        ),
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=3.0,
        help=(
            "Seconds after round_end to keep reading killfeed (not score) for stray "
            "aftermath kills, before switching to clock-only waiting. Longer catches more "
            "trailing kills but spends more time exposed to post-round replay overlays "
            "(default: 3.0)"
        ),
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open a live window showing each sampled frame with OCR boxes and readouts",
    )
    parser.add_argument(
        "--step-through",
        action="store_true",
        help="With --show, pause on every frame (press any key to advance, q to quit)",
    )
    parser.add_argument(
        "--raw-dump",
        type=Path,
        default=None,
        help="Optional path to write raw per-frame OCR for debugging",
    )
    return parser.parse_args()


def get_reader():
    global _READER
    if _READER is None:
        try:
            import easyocr
        except ImportError as exc:  # pragma: no cover - dependency guidance
            raise SystemExit(
                "easyocr is required. Install it with: uv pip install easyocr"
            ) from exc
        # gpu=True lets easyocr pick CUDA, then Apple Silicon's MPS, then CPU as it finds
        # them -- there was no reason this was pinned to CPU-only before.
        _READER = easyocr.Reader(["en"], gpu=True, verbose=False)
    return _READER


# --------------------------------------------------------------------------- reading


def classify_patch(patch: np.ndarray) -> tuple[str, float]:
    """Classify a killfeed background patch as the green team or the red team."""
    if patch.size == 0:
        return "none", 0.0

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    strong = (sat > 60) & (val > 40)
    if int(strong.sum()) < 20:
        return "none", 0.0

    hues = hue[strong]
    green = int(((hues >= 35) & (hues <= 95)).sum())
    red = int(((hues < 12) | (hues > 168)).sum())
    total = green + red
    if total < 20:
        return "none", 0.0
    return ("green", green / total) if green >= red else ("red", red / total)


def row_team_colors(row: np.ndarray) -> tuple[tuple[str, float], tuple[str, float]]:
    """Sample background either side of the weapon icon to get killer and victim teams."""
    height, width = row.shape[:2]
    band = row[height // 4 : 3 * height // 4, :]
    left = band[:, int(width * 0.30) : int(width * 0.45)]
    right = band[:, int(width * 0.78) : int(width * 0.93)]
    return classify_patch(left), classify_patch(right)


def read_killfeed(frame: np.ndarray, cropper: Cropper, args: argparse.Namespace) -> list[dict]:
    """Read one frame's killfeed block and return one record per usable row.

    A row is kept only when it has text on both sides and the backgrounds resolve to two
    different team colours -- which is also what rejects the HALFTIME and map-name banners
    that share this screen region.
    """
    region = cropper.regions["killfeed"]
    x, y, width = region["x"], region["y"], region["width"]
    height = min(args.block_height, frame.shape[0] - y)
    block = frame[y : y + height, x : x + width]
    if block.size == 0:
        return []

    scale = args.upscale
    upscaled = cv2.resize(block, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    boxes = []
    for box, text, conf in get_reader().readtext(upscaled, detail=1):
        if float(conf) < args.min_confidence or not text.strip():
            continue
        boxes.append(
            {
                "text": text.strip(),
                "cx": sum(p[0] for p in box) / 4,
                "cy": sum(p[1] for p in box) / 4,
                "conf": float(conf),
            }
        )
    if not boxes:
        return []

    row_height = region.get("individual_height", 35) + region.get("offset", 5)
    tolerance = row_height * scale * 0.45

    boxes.sort(key=lambda b: b["cy"])
    groups: list[list[dict]] = []
    for box in boxes:
        if groups and abs(box["cy"] - groups[-1][0]["cy"]) <= tolerance:
            groups[-1].append(box)
        else:
            groups.append([box])

    rows = []
    for group in groups:
        if len(group) < 2:
            continue  # a banner or a stray fragment, not a kill line
        group.sort(key=lambda b: b["cx"])
        killer_box, victim_box = group[0], group[-1]

        row_top = int(min(b["cy"] for b in group) / scale) - row_height // 2
        row_top = max(0, min(row_top, block.shape[0] - 1))
        row_img = block[row_top : row_top + row_height, :]
        (killer_color, kconf), (victim_color, vconf) = row_team_colors(row_img)

        if killer_color == "none" or victim_color == "none" or killer_color == victim_color:
            continue

        rows.append(
            {
                "killer_label": killer_box["text"],
                "victim_label": victim_box["text"],
                "killer_team": killer_color,
                "victim_team": victim_color,
                "confidence": round(min(killer_box["conf"], victim_box["conf"]), 3),
                "color_confidence": round(min(kconf, vconf), 3),
                # block-local pixel box, for --show overlays only
                "_debug_box": (0, row_top, block.shape[1], row_top + row_height),
            }
        )
    return rows


def draw_debug_frame(
    frame: np.ndarray,
    cropper: Cropper,
    args: argparse.Namespace,
    rows: list[dict],
    score: tuple[int, int] | None,
    timer_seconds: float | None,
    timestamp: float,
) -> np.ndarray:
    """Draw what the extractor just read directly on the frame, for --show."""
    display = frame.copy()
    kf = cropper.regions["killfeed"]
    kx, ky = kf["x"], kf["y"]

    # killfeed block outline
    block_h = min(args.block_height, frame.shape[0] - ky)
    cv2.rectangle(display, (kx, ky), (kx + kf["width"], ky + block_h), (255, 255, 0), 2)

    # each recognized row: box + killer/victim labels + team colours
    for row in rows:
        x0, y0, x1, y1 = row["_debug_box"]
        top_left = (kx + x0, ky + y0)
        bottom_right = (kx + x1, ky + y1)
        cv2.rectangle(display, top_left, bottom_right, (0, 255, 255), 2)
        label = (
            f"{row['killer_label']} ({row['killer_team']}) -> "
            f"{row['victim_label']} ({row['victim_team']})  {row['confidence']:.2f}"
        )
        cv2.putText(
            display,
            label,
            (top_left[0], top_left[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

    # score readout
    for name in ("team1_score", "team2_score"):
        region = cropper.regions[name]
        cv2.rectangle(
            display,
            (region["x"], region["y"]),
            (region["x"] + region["width"], region["y"] + region["height"]),
            (0, 200, 0),
            2,
        )
    score_text = f"score: {score[0]}-{score[1]}" if score else "score: -"

    # timer readout
    tregion = cropper.regions.get("round_timer")
    if tregion:
        cv2.rectangle(
            display,
            (tregion["x"], tregion["y"]),
            (tregion["x"] + tregion["width"], tregion["y"] + tregion["height"]),
            (255, 0, 255),
            2,
        )
    timer_text = f"timer: {timer_seconds:.0f}s" if timer_seconds is not None else "timer: -"

    # status bar
    cv2.rectangle(display, (10, 10), (520, 90), (0, 0, 0), -1)
    cv2.putText(
        display,
        f"t = {timestamp:.1f}s",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        display,
        f"{score_text}   {timer_text}",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    return display


def show_debug(
    frame: np.ndarray,
    cropper: Cropper,
    args: argparse.Namespace,
    timestamp: float,
    rows: list[dict],
    score: tuple[int, int] | None,
    seconds: float | None,
    state: str | None = None,
) -> bool:
    """Print + draw one sampled frame for --show. Returns False if the user pressed q."""
    tag = f" [{state}]" if state else ""
    status = f"score={score[0]}-{score[1]}" if score else "score=-"
    status += f"  timer={seconds:.0f}s" if seconds is not None else "  timer=-"
    print(f"[{timestamp:7.1f}s]{tag} {status}")
    for row in rows:
        print(
            f"           kill  {row['killer_label']!r}({row['killer_team']}) -> "
            f"{row['victim_label']!r}({row['victim_team']})  conf={row['confidence']:.2f}"
        )

    display = draw_debug_frame(frame, cropper, args, rows, score, seconds, timestamp)
    cv2.imshow("extract_events_ocr", display)
    key = cv2.waitKey(0 if args.step_through else 1) & 0xFF
    if key == ord("q"):
        print("[INFO] --show window closed by user")
        return False
    return True


def read_score(frame: np.ndarray, cropper: Cropper) -> tuple[int, int] | None:
    """Read both scoreboard digits; returns None unless both sides are legible."""
    values = []
    for region in ("team1_score", "team2_score"):
        crop = cropper.crop_simple_region(frame, region)
        if crop.size == 0:
            return None
        upscaled = cv2.resize(crop, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
        results = get_reader().readtext(upscaled, detail=1, allowlist="0123456789")
        best = max(results, key=lambda r: r[2], default=None)
        if best is None or not best[1].isdigit():
            return None
        value = int(best[1])
        if not 0 <= value <= 24:
            return None
        values.append(value)
    return values[0], values[1]


def read_score_colors(frame: np.ndarray, cropper: Cropper) -> dict[str, str]:
    """Sample each scoreboard column's background colour.

    This tracks the same attack/defense colour convention as the killfeed -- confirmed
    empirically, both flip together at halftime -- which is exactly what makes it useful.
    Cross-referencing a round's *winning* column's colour against that same round's own
    colour-tagged kills gives the winner's persistent team directly, with no aggregation
    across rounds and no assumption about how the round was decided (unlike inferring a
    winner from death counts, which breaks on spike-plant rounds).
    """
    colors: dict[str, str] = {}
    for side, region in (("team1", "team1_score"), ("team2", "team2_score")):
        crop = cropper.crop_simple_region(frame, region)
        color, _conf = classify_patch(crop)
        if color != "none":
            colors[side] = color
    return colors


def parse_timer(text: str) -> float | None:
    """Parse a round clock into seconds.

    EasyOCR reads this HUD's colon as a ``3`` about as often as not, so ``1331`` has to be
    understood as ``1:31``. A Valorant round clock never exceeds 1:40, which is what makes
    the ambiguous readings safe to resolve.
    """
    cleaned = re.sub(r"[^0-9:]", "", text)
    if not cleaned:
        return None

    if ":" in cleaned:
        parts = cleaned.split(":")
        if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
            return None
        minutes, seconds = int(parts[0]), int(parts[1])
    elif len(cleaned) == 4:
        minutes, seconds = int(cleaned[0]), int(cleaned[2:4])  # middle digit is the colon
    elif len(cleaned) == 3:
        minutes, seconds = int(cleaned[0]), int(cleaned[1:3])
    else:
        return None

    if not (0 <= minutes <= 1 and 0 <= seconds <= 59):
        return None
    total = minutes * 60 + seconds
    return float(total) if total <= 105 else None


def read_timer(frame: np.ndarray, cropper: Cropper) -> float | None:
    crop = cropper.crop_simple_region(frame, "round_timer")
    if crop.size == 0:
        return None
    upscaled = cv2.resize(crop, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    results = get_reader().readtext(upscaled, detail=1, allowlist="0123456789:")
    for _, text, _conf in sorted(results, key=lambda r: -r[2]):
        seconds = parse_timer(text)
        if seconds is not None:
            return seconds
    return None


# A round start is where the clock reads near its 1:40 maximum.
ROUND_START_FLOOR = 85.0
# A single misread frame can spike to an implausibly high value -- require the reading to
# hold for this many consecutive samples before trusting it as a real round start.
ROUND_START_CONFIRM_FRAMES = 3


def scan_gated(
    capture: cv2.VideoCapture, cropper: Cropper, args: argparse.Namespace, end: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter[str], int]:
    """Single-pass extraction gated by an explicit WAITING / IN_ROUND state machine.

    WAITING (buy phase, no round in progress): only the clock is read, watching for a
    near-maximum reading that *holds* for several samples in a row before it's trusted as
    a real round start rather than a single misread frame spiking to an implausible value.
    There's no "jump from a low value" requirement -- every round here decays under the
    floor within ~15s of ending, well inside the shortest round on record, so a bare
    hold-for-N-samples check is reliable on its own, and unlike a jump check it doesn't
    need a reading from before COOLDOWN (which doesn't track the clock) to compare against.
    IN_ROUND:
    killfeed and scoreboard are read, watching for the score change that ends the round.
    COOLDOWN: the round's outcome is decided but stray "aftermath" kills keep landing in
    the killfeed for a few more seconds in this broadcast -- keep reading killfeed (not
    score, which already settled) through that tail instead of cutting it off the instant
    the scoreboard ticks. None of the three states pays for OCR calls only another state
    needs, which is most of the savings over scanning everything on every frame.
    """
    raw_frames: list[dict[str, Any]] = []
    labels: Counter[str] = Counter()
    round_events: list[dict[str, Any]] = []

    state = "waiting"
    pending_start_ts: float | None = None
    pending_confirmations = 0
    prev_score = (0, 0)  # a map always starts 0-0
    round_number = 1
    round_start_ts = args.start
    start_source = "video_start"
    waiting_since = args.start
    cooldown_until = 0.0
    round_color_votes: dict[str, Counter[str]] = {"team1": Counter(), "team2": Counter()}

    began = time.perf_counter()
    timestamp = args.start
    sampled = 0

    while timestamp < end:
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
        ok, frame = capture.read()
        if not ok:
            break
        sampled += 1

        rows: list[dict] = []
        score: tuple[int, int] | None = None
        seconds: float | None = None

        if state == "waiting":
            seconds = read_timer(frame, cropper)
            if seconds is not None:
                if seconds >= ROUND_START_FLOOR:
                    if pending_start_ts is None:
                        pending_start_ts = timestamp
                    pending_confirmations += 1
                    if pending_confirmations >= ROUND_START_CONFIRM_FRAMES:
                        round_start_ts, start_source = pending_start_ts, "timer"
                        state = "in_round"
                        pending_start_ts, pending_confirmations = None, 0
                else:
                    # below the floor -- not a round-start reading; drop any candidate.
                    # No "jump from a low value" requirement: every round observed here
                    # decays under the floor within ~15s of ending (round timer counts
                    # down from ~100), well inside the shortest round on record (~34s),
                    # so a bare 3-in-a-row high reading is already a reliable signal on
                    # its own -- and unlike a jump check, it doesn't need a "before"
                    # reading, which cooldown (killfeed-only) doesn't produce. A reset
                    # landing inside or right after a short cooldown was invisible to the
                    # jump check for exactly that reason.
                    pending_start_ts, pending_confirmations = None, 0
            elif timestamp - waiting_since >= args.max_wait:
                # clock never resolved (occluded, replay, dead air) -- don't stall forever
                round_start_ts, start_source = timestamp, "timeout"
                state = "in_round"

        elif state == "cooldown":
            rows = read_killfeed(frame, cropper, args)
            if rows:
                for row in rows:
                    labels[row["killer_label"]] += 1
                    labels[row["victim_label"]] += 1
                raw_frames.append({"timestamp": timestamp, "rows": rows})

            if timestamp >= cooldown_until:
                state = "waiting"
                pending_start_ts, pending_confirmations = None, 0
                waiting_since = timestamp

        else:  # in_round
            rows = read_killfeed(frame, cropper, args)

            score = read_score(frame, cropper)
            for side, color in read_score_colors(frame, cropper).items():
                round_color_votes[side][color] += 1

            round_ended_this_frame = False
            if score is not None and score != prev_score:
                delta = (score[0] - prev_score[0], score[1] - prev_score[1])
                if delta in ((1, 0), (0, 1)):
                    round_ended_this_frame = True
                    winning_side = "team1" if delta == (1, 0) else "team2"
                    votes = round_color_votes[winning_side]
                    winner_color = votes.most_common(1)[0][0] if votes else None
                    round_events.append(
                        {
                            "type": "round_start",
                            "timestamp": round_start_ts,
                            "round_number": round_number,
                            "score_team1": prev_score[0],
                            "score_team2": prev_score[1],
                            "start_source": start_source,
                        }
                    )
                    round_events.append(
                        {
                            "type": "round_end",
                            "timestamp": timestamp,
                            "round_number": round_number,
                            "winner_color": winner_color,
                            "score_team1": score[0],
                            "score_team2": score[1],
                        }
                    )
                    prev_score = score
                    round_number += 1
                    state = "cooldown"
                    cooldown_until = timestamp + args.cooldown
                    round_color_votes = {"team1": Counter(), "team2": Counter()}
                # else: implausible jump, almost certainly a misread -- ignore it and
                # keep prev_score anchored so the next good reading is compared correctly

            # The frame where the score actually ticks over is a UI transition (score
            # animation, round-end banner) -- the killfeed crop on that exact frame tends
            # to mix text from adjacent rows into bogus killer/victim pairs (observed at
            # every round boundary in testing). Read it for the score check above, but
            # don't let it feed the roster vote or the kill list.
            if rows and not round_ended_this_frame:
                for row in rows:
                    labels[row["killer_label"]] += 1
                    labels[row["victim_label"]] += 1
                raw_frames.append({"timestamp": timestamp, "rows": rows})

        if args.show and not show_debug(frame, cropper, args, timestamp, rows, score, seconds, state):
            break

        if sampled % 100 == 0:
            done = timestamp - args.start
            span = max(end - args.start, 1e-9)
            rate = (time.perf_counter() - began) / max(done, 1e-9)
            print(
                f"[INFO] {timestamp:.0f}s ({done / span * 100:.0f}%) "
                f"{rate:.2f}x realtime  state={state}"
            )

        # sample tighter while a round is live or its aftermath is still playing out --
        # fast multi-kills can cycle a killfeed row in under --step, and gating already
        # made the waiting phase cheap regardless of its interval, so there's no cost
        # pressure to keep this uniform.
        timestamp += args.round_step if state in ("in_round", "cooldown") else args.step

    return round_events, raw_frames, labels, sampled


def scan_full(
    capture: cv2.VideoCapture, cropper: Cropper, args: argparse.Namespace, end: float
) -> tuple[
    list[dict[str, Any]],
    Counter[str],
    list[tuple[float, tuple[int, int]]],
    list[tuple[float, dict[str, str]]],
    int,
]:
    """Legacy always-on scan used with --no-timer.

    Without a clock there is no signal to gate on, so killfeed and scoreboard are read on
    every sampled frame regardless of round state, exactly as before gating existed.
    """
    raw_frames: list[dict[str, Any]] = []
    labels: Counter[str] = Counter()
    score_samples: list[tuple[float, tuple[int, int]]] = []
    color_samples: list[tuple[float, dict[str, str]]] = []

    began = time.perf_counter()
    timestamp = args.start
    sampled = 0

    while timestamp < end:
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
        ok, frame = capture.read()
        if not ok:
            break
        sampled += 1

        rows = read_killfeed(frame, cropper, args)
        for row in rows:
            labels[row["killer_label"]] += 1
            labels[row["victim_label"]] += 1
        if rows:
            raw_frames.append({"timestamp": timestamp, "rows": rows})

        score = read_score(frame, cropper)
        if score is not None:
            score_samples.append((timestamp, score))
        color_samples.append((timestamp, read_score_colors(frame, cropper)))

        if args.show and not show_debug(frame, cropper, args, timestamp, rows, score, None):
            break

        if sampled % 100 == 0:
            done = timestamp - args.start
            span = max(end - args.start, 1e-9)
            rate = (time.perf_counter() - began) / max(done, 1e-9)
            print(f"[INFO] {timestamp:.0f}s ({done / span * 100:.0f}%) {rate:.2f}x realtime")

        timestamp += args.step

    return raw_frames, labels, score_samples, color_samples, sampled


# ----------------------------------------------------------------------- normalising


def match_key(label: str) -> str:
    """Spelling-insensitive key used only to decide whether two labels are the same player."""
    return re.sub(r"[^A-Za-z0-9]", "", label).upper().translate(GLYPH_FOLD)


def build_roster(labels: Counter[str], size: int, snap_ratio: float) -> list[tuple[str, str]]:
    """Fold label variants together and keep the most frequent spellings.

    A map has a fixed roster, so frequency separates real players from OCR noise without
    any external player list.
    """
    folded: list[list] = []  # [key, display, count]
    for label, count in labels.most_common():
        key = match_key(label)
        if not key:
            continue
        for entry in folded:
            if SequenceMatcher(None, key, entry[0]).ratio() >= snap_ratio:
                entry[2] += count
                break
        else:
            folded.append([key, label, count])

    folded.sort(key=lambda entry: -entry[2])
    return [(entry[0], entry[1]) for entry in folded[:size]]


def snap_label(label: str, roster: list[tuple[str, str]], snap_ratio: float) -> str | None:
    key = match_key(label)
    if not key:
        return None
    best, best_ratio = None, 0.0
    for roster_key, display in roster:
        ratio = SequenceMatcher(None, key, roster_key).ratio()
        if ratio > best_ratio:
            best, best_ratio = display, ratio
    return best if best_ratio >= snap_ratio else None


def split_team_tag(display: str) -> tuple[str, str]:
    """Best-effort split of a roster display string into (team_tag, player_name)."""
    parts = display.split(None, 1)
    return (parts[0], parts[1]) if len(parts) == 2 else ("", display)


def derive_team_labels(roster: list[tuple[str, str]], snap_ratio: float) -> dict[str, str]:
    """Cluster the roster's own team-tag prefixes into two persistent team labels.

    Killfeed background colour marks attack/defense side, which swaps at halftime --
    these tags (``T1``, or a misread ``62`` for ``G2``) don't, because they're printed
    text tied to the team, not a HUD colour tied to whoever is currently attacking. A map
    has exactly two teams, so clustering the roster's own ten tag prefixes the same way
    player names get clustered gives a persistent per-player team label without ever
    reading match metadata.
    """
    tagged = []
    for _, display in roster:
        tag, _ = split_team_tag(display)
        if tag:
            tagged.append((match_key(tag), tag, display))

    clusters: list[list[tuple[str, str, str]]] = []
    for key, tag, display in tagged:
        for cluster in clusters:
            if SequenceMatcher(None, key, cluster[0][0]).ratio() >= snap_ratio:
                cluster.append((key, tag, display))
                break
        else:
            clusters.append([(key, tag, display)])

    # A map has exactly two teams; if noise fragmented the tags into more than two
    # clusters, keep only the two biggest and drop the stray outliers.
    clusters.sort(key=len, reverse=True)

    labels: dict[str, str] = {}
    for cluster in clusters[:2]:
        team_label = Counter(tag for _, tag, _ in cluster).most_common(1)[0][0]
        for _, _, display in cluster:
            labels[display] = team_label
    return labels


def resolve_round_winners(
    round_events: list[dict[str, Any]],
    raw_frames: list[dict[str, Any]],
    rounds: list[tuple[int, float, float]],
    roster: list[tuple[str, str]],
    team_labels: dict[str, str],
    snap_ratio: float,
    cooldown: float,
) -> None:
    """Resolve each round_end's winning scoreboard colour into a persistent team label.

    The scoreboard column comparison made during scanning is completely reliable about
    *which side just won* -- it's plain digits going up, nothing to misread into
    ambiguity -- and ``winner_color`` (see ``read_score_colors``) carries that column's
    background colour, sampled with the same green/red vocabulary the killfeed uses.
    Killfeed colour tracks attack/defense side and flips at halftime, but it flips *with*
    the scoreboard column's colour, not independently of it -- both reflect the same
    on-screen attack/defense state at any given moment. So cross-referencing the winning
    column's colour against that SAME round's own killfeed rows finds exactly which
    persistent player (and therefore which persistent team) wore that colour in that
    round: a direct, per-round lookup, not an inference. This is what makes it reliable
    where inferring the winner from death counts wasn't -- that assumed every round ends
    in a full wipe, which breaks on any round decided by a spike plant or the clock
    instead, backwards on a real, double-digit-percent fraction of rounds.
    """
    # round_number -> colour -> Counter of persistent display names seen wearing it
    color_names: dict[int, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    for record in raw_frames:
        round_number = round_number_at(record["timestamp"], rounds, cooldown=cooldown)
        if round_number is None:
            continue
        for row in record["rows"]:
            killer = snap_label(row["killer_label"], roster, snap_ratio)
            if killer:
                color_names[round_number][row["killer_team"]][killer] += 1
            victim = snap_label(row["victim_label"], roster, snap_ratio)
            if victim:
                color_names[round_number][row["victim_team"]][victim] += 1

    for event in round_events:
        if event["type"] != "round_end":
            continue
        winner_color = event.pop("winner_color", None)
        if not winner_color:
            continue
        names = color_names.get(event["round_number"], {}).get(winner_color)
        if not names:
            continue
        winning_player = names.most_common(1)[0][0]
        team = team_labels.get(winning_player)
        if team:
            event["winner"] = team


# --------------------------------------------------------------------------- events


def build_round_events(
    score_samples: list[tuple[float, tuple[int, int]]],
    timer_starts: list[float] | None = None,
    color_samples: list[tuple[float, dict[str, str]]] | None = None,
) -> list[dict[str, Any]]:
    """Turn score changes into round boundaries.

    A score change marks the end of a round. The matching start is the clock reset that
    precedes it; without a usable reset the previous round's end is used instead, which
    makes the clip carry the preceding buy phase rather than lose the round.
    """
    if not score_samples:
        return []

    timer_starts = sorted(timer_starts or [])
    color_samples = color_samples or []
    events: list[dict[str, Any]] = []
    round_number = 1
    fallback_start = score_samples[0][0]
    previous = score_samples[0][1]

    for timestamp, score in score_samples[1:]:
        if score == previous:
            continue
        # only accept a single-point increase by one side; anything else is a misread
        delta1, delta2 = score[0] - previous[0], score[1] - previous[1]
        if not ((delta1, delta2) == (1, 0) or (delta1, delta2) == (0, 1)):
            previous = score
            continue

        # latest clock reset that still belongs to the round being closed
        candidates = [t for t in timer_starts if fallback_start <= t < timestamp]
        round_start = candidates[-1] if candidates else fallback_start

        winning_side = "team1" if delta1 == 1 else "team2"
        votes: Counter[str] = Counter(
            colors[winning_side]
            for sample_ts, colors in color_samples
            if fallback_start <= sample_ts <= timestamp and winning_side in colors
        )
        winner_color = votes.most_common(1)[0][0] if votes else None

        events.append(
            {
                "type": "round_start",
                "timestamp": round_start,
                "round_number": round_number,
                "score_team1": previous[0],
                "score_team2": previous[1],
                "start_source": "timer" if candidates else "previous_round_end",
            }
        )
        events.append(
            {
                "type": "round_end",
                "timestamp": timestamp,
                "round_number": round_number,
                "winner_color": winner_color,
                "score_team1": score[0],
                "score_team2": score[1],
            }
        )
        round_number += 1
        fallback_start = timestamp
        previous = score

    return events


def round_number_at(
    timestamp: float, rounds: list[tuple[int, float, float]], cooldown: float = 0.0
) -> int | None:
    """Attribute a timestamp to the round it falls in.

    A kill read during the post-round_end cooldown window sits just past the round's own
    [start, end] bounds by construction -- it's still that round's kill (the outcome was
    already decided, this is just the aftermath), so a timestamp up to `cooldown` seconds
    past a round's end is attributed to that round too.
    """
    for number, start, end in rounds:
        if start <= timestamp <= end:
            return number
    if cooldown > 0:
        for number, start, end in rounds:
            if end < timestamp <= end + cooldown:
                return number
    return None


def main() -> int:
    args = parse_args()

    if not args.video.exists():
        print(f"[ERROR] Video not found: {args.video}", file=sys.stderr)
        return 1

    cropper = Cropper(config_path=args.config) if args.config else Cropper()

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        print(f"[ERROR] Cannot open video: {args.video}", file=sys.stderr)
        return 1

    fps = capture.get(cv2.CAP_PROP_FPS) or 60.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps else 0.0
    end = args.end if args.end is not None else duration

    print(f"[INFO] {args.video.name}: {duration:.0f}s @ {fps:.2f}fps")
    if args.no_timer:
        print(f"[INFO] scanning {args.start:.0f}-{end:.0f}s every {args.step:g}s")
    else:
        print(
            f"[INFO] scanning {args.start:.0f}-{end:.0f}s: "
            f"waiting every {args.step:g}s, in-round every {args.round_step:g}s"
        )

    if args.show:
        cv2.namedWindow("extract_events_ocr", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("extract_events_ocr", 1280, 720)
        print("[INFO] --show enabled: any key advances one frame, q quits the window")
        if not args.step_through:
            print("[INFO] add --step-through to pause on every frame")

    began = time.perf_counter()

    if args.no_timer:
        print("[INFO] --no-timer: scanning killfeed+score on every frame (no gating)")
        raw_frames, labels, score_samples, color_samples, sampled = scan_full(
            capture, cropper, args, end
        )
        round_events = build_round_events(score_samples, color_samples=color_samples)
    else:
        print("[INFO] gated scan: killfeed+score only while a round is in progress")
        round_events, raw_frames, labels, sampled = scan_gated(capture, cropper, args, end)

    capture.release()
    if args.show:
        cv2.destroyAllWindows()

    if args.raw_dump:
        args.raw_dump.parent.mkdir(parents=True, exist_ok=True)
        args.raw_dump.write_text(
            json.dumps({"frames": raw_frames, "round_events": round_events}, ensure_ascii=False)
        )

    roster = build_roster(labels, args.roster_size, args.snap_ratio)
    print(f"\n[INFO] roster derived from {len(labels)} distinct labels:")
    for _, display in roster:
        print(f"         {display}")

    team_labels = derive_team_labels(roster, args.snap_ratio)
    print(f"[INFO] team labels (from roster tags, not killfeed colour -- stable across halftime):")
    for team in sorted(set(team_labels.values())):
        members = [display for display, label in team_labels.items() if label == team]
        print(f"         {team}: {', '.join(members)}")

    rounds: list[tuple[int, float, float]] = []
    starts: dict[int, float] = {}
    for event in round_events:
        if event["type"] == "round_start":
            starts[event["round_number"]] = event["timestamp"]
        elif event["round_number"] in starts:
            rounds.append(
                (event["round_number"], starts[event["round_number"]], event["timestamp"])
            )

    resolve_round_winners(
        round_events, raw_frames, rounds, roster, team_labels, args.snap_ratio, args.cooldown
    )

    # A (killer, victim) pair can only legitimately happen once per round -- once a player
    # is dead they can't be killed again that round. That makes round-scoped dedup exact,
    # unlike a fixed time window: post-round replays can re-show the same killfeed entry
    # well past any window we'd pick (observed up to ~40s here), but they can't fake a
    # second round. The one edge case this over-collapses is a Sage revive followed by the
    # same killer finishing the same victim again -- rare enough, and already undercounted
    # by every other detector in this pipeline, to accept.
    seen_kills: set[tuple[int | None, str, str]] = set()
    kill_events: list[dict[str, Any]] = []
    for record in raw_frames:
        timestamp = record["timestamp"]
        round_number = round_number_at(timestamp, rounds, cooldown=args.cooldown)
        for row in record["rows"]:
            killer = snap_label(row["killer_label"], roster, args.snap_ratio)
            victim = snap_label(row["victim_label"], roster, args.snap_ratio)
            if not killer or not victim or killer == victim:
                continue

            key = (round_number, killer, victim)
            if key in seen_kills:
                continue
            seen_kills.add(key)

            kill_events.append(
                {
                    "type": "kill",
                    "timestamp": timestamp,
                    "round_number": round_number,
                    "killer_name": killer,
                    "killer_team": team_labels.get(killer, row["killer_team"]),
                    "victim_name": victim,
                    "victim_team": team_labels.get(victim, row["victim_team"]),
                    "confidence": row["confidence"],
                }
            )

    events = sorted(round_events + kill_events, key=lambda e: (e["timestamp"], e["type"] != "round_start"))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    elapsed = time.perf_counter() - began
    print(f"\n[INFO] frames sampled : {sampled}")
    source_counts = Counter(
        e["start_source"] for e in round_events if e["type"] == "round_start"
    )
    sources = ", ".join(f"{k}={v}" for k, v in source_counts.items())
    print(f"[INFO] rounds          : {len(rounds)}  ({sources})")
    print(f"[INFO] kills           : {len(kill_events)}")
    print(f"[INFO] elapsed         : {elapsed / 60:.1f} min")
    print(f"[SUCCESS] wrote {len(events)} events to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
