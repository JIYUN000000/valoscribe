#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL="large-v3"
LANGUAGE="ko"
OVERWRITE=false
SPLIT_ONLY=false
CONDITION_ON_PREVIOUS_TEXT=false

usage() {
    cat <<'EOF'
Usage:
  scripts/transcribe_valid_sample_maps_from_full.sh [options]

Options:
  --overwrite                    Re-run full-map Whisper transcription.
  --split-only                   Re-split existing map transcripts without Whisper.
  --condition-on-previous-text   Enable Whisper previous-text conditioning.
  --model MODEL                  Whisper model name (default: large-v3).
  --language LANGUAGE            Whisper language (default: ko).
  -h, --help                     Show this help.

Outputs per map:
  output/transcripts_from_map/map.jsonl
  output/transcripts_from_map/rounds/roundXX.jsonl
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

# map directory | full-map video filename | expected round count
MAP_SPECS=(
    "series_output/709680_onside_gaming_vs_x-cast/map1_haven|map1_full.mp4|26"
    "series_output/709712_ninetails_vs_gen.g_gc/map1_split|map1_full.mp4|24"
    "series_output/709712_ninetails_vs_gen.g_gc/map2_lotus|map2_full.mp4|22"
    "series_output/709712_ninetails_vs_gen.g_gc/map3_ascent|map3_full.mp4|22"
    "series_output/709714_gen.g_gc_vs_drx_academy_gc/map1_ascent|map1_full.mp4|21"
    "series_output/709714_gen.g_gc_vs_drx_academy_gc/map2_pearl|map2_full.mp4|15"
)

cd "$PROJECT_DIR"

for spec in "${MAP_SPECS[@]}"; do
    IFS='|' read -r relative_map_dir full_video_name expected_rounds <<< "$spec"
    map_dir="$PROJECT_DIR/$relative_map_dir"
    output_dir="$map_dir/output/transcripts_from_map"
    round_output_dir="$output_dir/rounds"

    args=(
        "$SCRIPT_DIR/transcribe_map_and_split_rounds.py"
        --video "$map_dir/video/$full_video_name"
        --metadata "$map_dir/metadata.json"
        --events "$map_dir/output/event_log.jsonl"
        --map-output "$output_dir/map.jsonl"
        --round-output-dir "$round_output_dir"
        --round-video-dir "$map_dir/video/rounds"
        --model "$MODEL"
        --language "$LANGUAGE"
        --round-pre-padding 0
        --round-post-padding 0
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
    echo "[MAP] $relative_map_dir ($expected_rounds rounds)"
    "$PYTHON_BIN" "${args[@]}"

    actual_rounds="$(
        find "$round_output_dir" -maxdepth 1 -type f -name 'round*.jsonl' | wc -l
    )"
    if [ "$actual_rounds" -ne "$expected_rounds" ]; then
        echo "[ERROR] Expected $expected_rounds round transcripts, got $actual_rounds" >&2
        exit 1
    fi
done

echo
echo "[SUCCESS] Finished full-map transcription and round splitting for all six maps"
