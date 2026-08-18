#!/usr/bin/env bash

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL="large-v3"
LANGUAGE="ko"
DEVICE="auto"
COMPUTE_TYPE="default"
BEAM_SIZE=5
PRE_PADDING=0
POST_PADDING=0
OVERWRITE=false
SPLIT_ONLY=false
CONDITION_ON_PREVIOUS_TEXT=false
STOP_ON_ERROR=false
CREATE_ROUND_VIDEOS=true
MAP_SCOPE="original"

usage() {
    cat <<'EOF'
Usage:
  scripts/transcribe_selected_maps_from_full.sh [options]

Transcribes selected full-map videos, then derives
matching roundXX.jsonl transcripts and roundXX.mp4 clips using the same
event_log.jsonl boundaries and padding.

Options:
  --overwrite                    Re-run Whisper even when map.jsonl exists.
  --split-only                   Skip Whisper and re-split existing map.jsonl files.
  --additional-only              Process maps outside the original 21-map selection.
  --stop-on-error                Stop immediately when one map fails.
  --no-round-videos              Do not create matching round MP4 files.
  --condition-on-previous-text   Enable Whisper previous-text conditioning.
  --model MODEL                  Whisper model (default: large-v3).
  --language LANGUAGE            Whisper language (default: ko).
  --device DEVICE                Whisper device (default: auto).
  --compute-type TYPE            Whisper compute type (default: default).
  --beam-size N                  Beam size (default: 5).
  --pre-padding SECONDS          Include time before round_start (default: 0).
  --post-padding SECONDS         Include time after round_end (default: 0).
  -h, --help                     Show this help.

Output for each map:
  output/transcripts_from_map/map.jsonl
  output/transcripts_from_map/rounds/manifest.json
  output/transcripts_from_map/rounds/roundXX.jsonl
  video/rounds_from_map/PADDING/roundXX.mp4
  output/rounds_from_map/PADDING/roundXX.log
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --overwrite)
            OVERWRITE=true
            ;;
        --split-only)
            SPLIT_ONLY=true
            ;;
        --additional-only)
            MAP_SCOPE="additional"
            ;;
        --stop-on-error)
            STOP_ON_ERROR=true
            ;;
        --no-round-videos)
            CREATE_ROUND_VIDEOS=false
            ;;
        --condition-on-previous-text)
            CONDITION_ON_PREVIOUS_TEXT=true
            ;;
        --model)
            MODEL="${2:?--model requires a value}"
            shift
            ;;
        --language)
            LANGUAGE="${2:?--language requires a value}"
            shift
            ;;
        --device)
            DEVICE="${2:?--device requires a value}"
            shift
            ;;
        --compute-type)
            COMPUTE_TYPE="${2:?--compute-type requires a value}"
            shift
            ;;
        --beam-size)
            BEAM_SIZE="${2:?--beam-size requires a value}"
            shift
            ;;
        --pre-padding)
            PRE_PADDING="${2:?--pre-padding requires a value}"
            shift
            ;;
        --post-padding)
            POST_PADDING="${2:?--post-padding requires a value}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

if [ -x "$PROJECT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
else
    echo "[ERROR] Python not found. Expected .venv/bin/python or python3." >&2
    exit 1
fi

if ! "$PYTHON_BIN" -c \
    'import sys; values=[float(sys.argv[1]),float(sys.argv[2])]; assert all(v >= 0 for v in values)' \
    "$PRE_PADDING" "$POST_PADDING" 2>/dev/null; then
    echo "[ERROR] --pre-padding and --post-padding must be numbers >= 0." >&2
    exit 2
fi
if ! [[ "$BEAM_SIZE" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] --beam-size must be an integer >= 1." >&2
    exit 2
fi

PADDING_LABEL="$(
    "$PYTHON_BIN" -c '
import sys
values = [float(sys.argv[1]), float(sys.argv[2])]
parts = [format(value, "g").replace(".", "p") for value in values]
print(f"pre{parts[0]}_post{parts[1]}")
' "$PRE_PADDING" "$POST_PADDING"
)"

if [ "$CREATE_ROUND_VIDEOS" = true ]; then
    PYTHON_REAL_DIR="$(dirname "$(readlink -f "$PYTHON_BIN")")"
    if ! command -v ffmpeg >/dev/null 2>&1 && [ -x "$PYTHON_REAL_DIR/ffmpeg" ]; then
        export PATH="$PYTHON_REAL_DIR:$PATH"
    fi
    if ! command -v ffmpeg >/dev/null 2>&1; then
        echo "[ERROR] ffmpeg not found; use --no-round-videos to split transcripts only." >&2
        exit 1
    fi
fi

# Explicit allowlist: only the maps requested by the user are processed.
MAP_SPECS=(
    "series_output/709680_onside_gaming_vs_x-cast/map1_haven|map1_full.mp4"
    "series_output/709680_onside_gaming_vs_x-cast/map2_split|map2_full.mp4"
    "series_output/709681_dplus_esports_vs_arete/map1_fracture|map1_full.mp4"
    "series_output/709681_dplus_esports_vs_arete/map2_haven|map2_full.mp4"
    "series_output/709682_onside_gaming_vs_arete/map1_split|map1_full.mp4"
    "series_output/709682_onside_gaming_vs_arete/map2_lotus|map2_full.mp4"
    "series_output/709682_onside_gaming_vs_arete/map3_haven|map3_full.mp4"
    "series_output/709683_arete_vs_onside_gaming/map1_lotus|map1_full.mp4"
    "series_output/709683_arete_vs_onside_gaming/map2_split|map2_full.mp4"
    "series_output/709683_arete_vs_onside_gaming/map3_haven|map3_full.mp4"
    "series_output/709684_x-cast_vs_dplus_esports/map1_breeze|map1_full.mp4"
    "series_output/709684_x-cast_vs_dplus_esports/map2_lotus|map2_full.mp4"
    "series_output/709685_onside_gaming_vs_dplus_esports/map1_haven|map1_full.mp4"
    "series_output/709685_onside_gaming_vs_dplus_esports/map2_breeze|map2_full.mp4"
    "series_output/709685_onside_gaming_vs_dplus_esports/map3_ascent|map3_full.mp4"
    "series_output/709685_onside_gaming_vs_dplus_esports/map4_fracture|map4_full.mp4"
    "series_output/709712_ninetails_vs_gen.g_gc/map1_split|map1_full.mp4"
    "series_output/709712_ninetails_vs_gen.g_gc/map2_lotus|map2_full.mp4"
    "series_output/709712_ninetails_vs_gen.g_gc/map3_ascent|map3_full.mp4"
    "series_output/709714_gen.g_gc_vs_drx_academy_gc/map1_ascent|map1_full.mp4"
    "series_output/709714_gen.g_gc_vs_drx_academy_gc/map2_pearl|map2_full.mp4"
)

if [ "$MAP_SCOPE" = "additional" ]; then
    original_specs=("${MAP_SPECS[@]}")
    additional_specs=()
    while IFS= read -r discovered_map_dir; do
        series_name="$(basename "$(dirname "$discovered_map_dir")")"
        if [[ "$series_name" == .* ]]; then
            continue
        fi

        relative_discovered="${discovered_map_dir#"$PROJECT_DIR/"}"
        is_original=false
        for original_spec in "${original_specs[@]}"; do
            if [ "${original_spec%%|*}" = "$relative_discovered" ]; then
                is_original=true
                break
            fi
        done
        if [ "$is_original" = true ]; then
            continue
        fi

        mapfile -t discovered_videos < <(
            find "$discovered_map_dir/video" -maxdepth 1 -type f -name '*_full.mp4' 2>/dev/null | sort
        )
        if [ "${#discovered_videos[@]}" -eq 1 ]; then
            discovered_video_name="$(basename "${discovered_videos[0]}")"
        else
            discovered_video_name="__MISSING_OR_AMBIGUOUS_FULL_VIDEO__.mp4"
        fi
        additional_specs+=("$relative_discovered|$discovered_video_name")
    done < <(
        find "$PROJECT_DIR/series_output" -mindepth 2 -maxdepth 2 -type d -name 'map*' | sort
    )
    MAP_SPECS=("${additional_specs[@]}")
fi

successes=()
failures=()
skipped_inputs=()

cd "$PROJECT_DIR" || exit 1

for spec in "${MAP_SPECS[@]}"; do
    IFS='|' read -r relative_map_dir full_video_name <<< "$spec"
    map_dir="$PROJECT_DIR/$relative_map_dir"
    full_video="$map_dir/video/$full_video_name"
    metadata="$map_dir/metadata.json"
    if [ -f "$map_dir/output/event_log_round_fixed.jsonl" ]; then
        events="$map_dir/output/event_log_round_fixed.jsonl"
    else
        events="$map_dir/output/event_log.jsonl"
    fi
    output_dir="$map_dir/output/transcripts_from_map"
    map_output="$output_dir/map.jsonl"
    round_output_dir="$output_dir/rounds"
    round_video_dir="$map_dir/video/rounds_from_map/$PADDING_LABEL"
    round_log_dir="$map_dir/output/rounds_from_map/$PADDING_LABEL"

    missing=()
    [ -f "$full_video" ] || missing+=("$full_video")
    [ -f "$metadata" ] || missing+=("$metadata")
    [ -f "$events" ] || missing+=("$events")
    if [ "${#missing[@]}" -gt 0 ]; then
        echo
        echo "[SKIP] $relative_map_dir"
        printf '  missing: %s\n' "${missing[@]}"
        skipped_inputs+=("$relative_map_dir")
        if [ "$STOP_ON_ERROR" = true ]; then
            break
        fi
        continue
    fi

    args=(
        "$SCRIPT_DIR/transcribe_map_and_split_rounds.py"
        --video "$full_video"
        --metadata "$metadata"
        --events "$events"
        --map-output "$map_output"
        --round-output-dir "$round_output_dir"
        --round-video-dir "$round_video_dir"
        --model "$MODEL"
        --language "$LANGUAGE"
        --device "$DEVICE"
        --compute-type "$COMPUTE_TYPE"
        --beam-size "$BEAM_SIZE"
        --round-pre-padding "$PRE_PADDING"
        --round-post-padding "$POST_PADDING"
    )
    if [ "$OVERWRITE" = true ]; then
        args+=(--overwrite)
    fi
    if [ "$SPLIT_ONLY" = true ]; then
        args+=(--split-only)
    fi
    if [ "$CONDITION_ON_PREVIOUS_TEXT" = true ]; then
        args+=(--condition-on-previous-text)
    fi

    echo
    echo "================================================================"
    echo "[MAP] $relative_map_dir"
    echo "[VIDEO] $full_video_name"
    echo "[EVENTS] $(basename "$events")"
    echo "================================================================"

    if "$PYTHON_BIN" "${args[@]}"; then
        round_count="$(
            find "$round_output_dir" -maxdepth 1 -type f -name 'round*.jsonl' | wc -l
        )"

        if [ "$CREATE_ROUND_VIDEOS" = true ]; then
            video_count=0
            log_count=0
            if [ -d "$round_video_dir" ]; then
                video_count="$(
                    find "$round_video_dir" -maxdepth 1 -type f -name 'round*.mp4' | wc -l
                )"
            fi
            if [ -d "$round_log_dir" ]; then
                log_count="$(
                    find "$round_log_dir" -maxdepth 1 -type f -name 'round*.log' | wc -l
                )"
            fi

            if [ "$video_count" -ne "$round_count" ] || [ "$log_count" -ne "$round_count" ]; then
                echo "[STEP] Creating matching round videos ($PADDING_LABEL)"
                if ! "$PYTHON_BIN" "$SCRIPT_DIR/extract_round_clips.py" \
                    --video "$full_video" \
                    --events "$events" \
                    --video-output "$round_video_dir" \
                    --log-output "$round_log_dir" \
                    --pre-padding "$PRE_PADDING" \
                    --post-padding "$POST_PADDING"; then
                    echo "[FAILED] Round video extraction: $relative_map_dir" >&2
                    failures+=("$relative_map_dir (round video extraction)")
                    if [ "$STOP_ON_ERROR" = true ]; then
                        break
                    fi
                    continue
                fi
            else
                echo "[SKIP] Matching round videos already exist: $round_video_dir"
            fi
        fi

        echo "[DONE] $relative_map_dir: $round_count matching round pair(s)"
        successes+=("$relative_map_dir ($round_count rounds)")
    else
        echo "[FAILED] $relative_map_dir" >&2
        failures+=("$relative_map_dir")
        if [ "$STOP_ON_ERROR" = true ]; then
            break
        fi
    fi
done

echo
echo "============================== SUMMARY =============================="
echo "Succeeded: ${#successes[@]}"
printf '  OK   %s\n' "${successes[@]}"

if [ "${#failures[@]}" -gt 0 ]; then
    echo "Failed: ${#failures[@]}"
    printf '  FAIL %s\n' "${failures[@]}"
fi
if [ "${#skipped_inputs[@]}" -gt 0 ]; then
    echo "Skipped due to missing inputs: ${#skipped_inputs[@]}"
    printf '  SKIP %s\n' "${skipped_inputs[@]}"
fi

if [ "${#failures[@]}" -gt 0 ] || [ "${#skipped_inputs[@]}" -gt 0 ]; then
    exit 1
fi

echo "[SUCCESS] Finished all ${#MAP_SPECS[@]} requested maps."
