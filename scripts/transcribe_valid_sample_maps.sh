#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL="large-v3"
LANGUAGE="ko"
PARALLEL_WORKERS=2
EXTRACT_ROUNDS=false
OVERWRITE=false

usage() {
    cat <<'EOF'
Usage:
  scripts/transcribe_valid_sample_maps.sh [options]

Options:
  --extract-rounds       Extract round videos/logs when they do not exist.
  --overwrite            Overwrite existing transcript JSONL files.
  --model MODEL          Whisper model name (default: large-v3).
  --language LANGUAGE    Whisper language (default: ko).
  --parallel-workers N   Worker processes per map (default: 2).
  -h, --help             Show this help.

Examples:
  # The six maps currently have no round clips, so use this first:
  scripts/transcribe_valid_sample_maps.sh --extract-rounds

  # Re-run transcription and replace existing transcripts:
  scripts/transcribe_valid_sample_maps.sh --overwrite
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --extract-rounds)
            EXTRACT_ROUNDS=true
            ;;
        --overwrite)
            OVERWRITE=true
            ;;
        --model)
            MODEL="${2:?--model requires a value}"
            shift
            ;;
        --language)
            LANGUAGE="${2:?--language requires a value}"
            shift
            ;;
        --parallel-workers)
            PARALLEL_WORKERS="${2:?--parallel-workers requires a value}"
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

if ! [[ "$PARALLEL_WORKERS" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] --parallel-workers must be a positive integer" >&2
    exit 2
fi

if [ -x "$PROJECT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
else
    echo "[ERROR] Python not found. Expected .venv/bin/python or python3." >&2
    exit 1
fi

# map directory | full-map video name | expected number of rounds
MAP_SPECS=(
    "series_output/709680_onside_gaming_vs_x-cast/map1_haven|map1_full.mp4|26"
    "series_output/709712_ninetails_vs_gen.g_gc/map1_split|map1_full.mp4|24"
    "series_output/709712_ninetails_vs_gen.g_gc/map2_lotus|map2_full.mp4|22"
    "series_output/709712_ninetails_vs_gen.g_gc/map3_ascent|map3_full.mp4|22"
    "series_output/709714_gen.g_gc_vs_drx_academy_gc/map1_ascent|map1_full.mp4|21"
    "series_output/709714_gen.g_gc_vs_drx_academy_gc/map2_pearl|map2_full.mp4|15"
)

validate_round_outputs() {
    local map_dir="$1"
    local expected_rounds="$2"
    local round_number
    local round_name

    for round_number in $(seq 1 "$expected_rounds"); do
        round_name="$(printf 'round%02d' "$round_number")"
        if [ ! -f "$map_dir/video/rounds/$round_name.mp4" ]; then
            echo "[ERROR] Missing round video: $map_dir/video/rounds/$round_name.mp4" >&2
            return 1
        fi
        if [ ! -f "$map_dir/output/rounds/$round_name.log" ]; then
            echo "[ERROR] Missing round log: $map_dir/output/rounds/$round_name.log" >&2
            return 1
        fi
    done

    local video_count
    local log_count
    video_count="$(find "$map_dir/video/rounds" -maxdepth 1 -type f -name 'round*.mp4' | wc -l)"
    log_count="$(find "$map_dir/output/rounds" -maxdepth 1 -type f -name 'round*.log' | wc -l)"

    if [ "$video_count" -ne "$expected_rounds" ] || [ "$log_count" -ne "$expected_rounds" ]; then
        echo "[ERROR] Unexpected round output count for $map_dir" >&2
        echo "        expected=$expected_rounds videos=$video_count logs=$log_count" >&2
        return 1
    fi
}

cd "$PROJECT_DIR"

echo "[INFO] Python: $PYTHON_BIN"
echo "[INFO] Whisper model: $MODEL"
echo "[INFO] Language: $LANGUAGE"
echo "[INFO] Parallel workers per map: $PARALLEL_WORKERS"

for spec in "${MAP_SPECS[@]}"; do
    IFS='|' read -r relative_map_dir full_video_name expected_rounds <<< "$spec"
    map_dir="$PROJECT_DIR/$relative_map_dir"
    full_video="$map_dir/video/$full_video_name"
    event_log="$map_dir/output/event_log.jsonl"
    metadata="$map_dir/metadata.json"
    round_video_dir="$map_dir/video/rounds"
    round_log_dir="$map_dir/output/rounds"
    transcript_dir="$map_dir/output/transcripts"

    echo
    echo "[MAP] $relative_map_dir ($expected_rounds rounds)"

    for required_file in "$full_video" "$event_log" "$metadata"; do
        if [ ! -f "$required_file" ]; then
            echo "[ERROR] Required file not found: $required_file" >&2
            exit 1
        fi
    done

    if ! validate_round_outputs "$map_dir" "$expected_rounds" 2>/dev/null; then
        if [ "$EXTRACT_ROUNDS" != true ]; then
            echo "[ERROR] Complete round clips/logs are not available for $relative_map_dir" >&2
            echo "        Re-run with --extract-rounds." >&2
            exit 1
        fi

        echo "[STEP] Extracting $expected_rounds round clips"
        "$PYTHON_BIN" "$SCRIPT_DIR/extract_round_clips.py" \
            --video "$full_video" \
            --events "$event_log" \
            --video-output "$round_video_dir" \
            --log-output "$round_log_dir" \
            --pre-padding 0 \
            --post-padding 0

        validate_round_outputs "$map_dir" "$expected_rounds"
    else
        echo "[INFO] Existing round clips/logs passed validation"
    fi

    transcribe_args=(
        "$SCRIPT_DIR/transcribe_rounds.py"
        --round-video-dir "$round_video_dir"
        --metadata "$metadata"
        --round-log-dir "$round_log_dir"
        --output-dir "$transcript_dir"
        --model "$MODEL"
        --language "$LANGUAGE"
        --parallel-workers "$PARALLEL_WORKERS"
    )
    if [ "$OVERWRITE" = true ]; then
        transcribe_args+=(--overwrite)
    fi

    echo "[STEP] Transcribing $relative_map_dir"
    "$PYTHON_BIN" "${transcribe_args[@]}"
done

echo
echo "[SUCCESS] Finished all six validated sample maps"
