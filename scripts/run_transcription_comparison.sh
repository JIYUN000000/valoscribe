#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

MAP_DIR="$PROJECT_DIR/series_output/709712_ninetails_vs_gen.g_gc/map1_split"
FULL_VIDEO=""
MODEL="large-v3"
LANGUAGE="ko"
DEVICE="auto"
COMPUTE_TYPE="default"
BEAM_SIZE=5
PARALLEL_WORKERS=2
OVERWRITE=false
CONDITION_ON_PREVIOUS_TEXT=false

usage() {
    cat <<'EOF'
Usage:
  scripts/run_transcription_comparison.sh [options]

Runs the same map with:
  A. Full-map STT, then split at exact round boundaries
  B. Per-round STT with 5 seconds before/after each round
  C. Per-round STT using the existing exact clips

Options:
  --map-dir DIR                  Map directory. Default: 709712 map1 Split
  --full-video FILE             Full-map video; defaults to the single video/*_full.mp4
  --model MODEL                 Whisper model (default: large-v3)
  --language LANGUAGE           Language (default: ko)
  --device DEVICE               Whisper device (default: auto)
  --compute-type TYPE           Whisper compute type (default: default)
  --beam-size N                 Beam size (default: 5)
  --parallel-workers N          Workers for B/C (default: 2)
  --condition-on-previous-text  Enable previous-text conditioning for all methods
  --overwrite                   Re-run all three STT methods for fair timing
  -h, --help                    Show this help

Outputs:
  MAP_DIR/output/transcription_comparison/
    A_full_map/map.jsonl
    A_full_map/rounds/roundXX.jsonl
    B_padded_round/roundXX.jsonl
    C_exact_round/roundXX.jsonl
    timing.json
    report.json
    report.md

The padded clips/logs used by B are isolated under:
  MAP_DIR/video/transcription_comparison/rounds_padded_5s/
  MAP_DIR/output/transcription_comparison/B_padded_logs/
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --map-dir)
            MAP_DIR="${2:?--map-dir requires a value}"
            shift
            ;;
        --full-video)
            FULL_VIDEO="${2:?--full-video requires a value}"
            shift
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
        --parallel-workers)
            PARALLEL_WORKERS="${2:?--parallel-workers requires a value}"
            shift
            ;;
        --condition-on-previous-text)
            CONDITION_ON_PREVIOUS_TEXT=true
            ;;
        --overwrite)
            OVERWRITE=true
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

PYTHON_REAL_DIR="$(dirname "$(readlink -f "$PYTHON_BIN")")"
if ! command -v ffmpeg >/dev/null 2>&1 && [ -x "$PYTHON_REAL_DIR/ffmpeg" ]; then
    export PATH="$PYTHON_REAL_DIR:$PATH"
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "[ERROR] ffmpeg not found; it is required to create the padded B clips." >&2
    exit 1
fi

if [ ! -d "$MAP_DIR" ]; then
    echo "[ERROR] Map directory not found: $MAP_DIR" >&2
    exit 1
fi
MAP_DIR="$(cd "$MAP_DIR" && pwd)"

if [ -z "$FULL_VIDEO" ]; then
    mapfile -t full_video_candidates < <(
        find "$MAP_DIR/video" -maxdepth 1 -type f -name '*_full.mp4' | sort
    )
    if [ "${#full_video_candidates[@]}" -ne 1 ]; then
        echo "[ERROR] Expected one video/*_full.mp4, found ${#full_video_candidates[@]}." >&2
        echo "        Specify it with --full-video FILE." >&2
        exit 1
    fi
    FULL_VIDEO="${full_video_candidates[0]}"
elif [[ "$FULL_VIDEO" != /* ]]; then
    FULL_VIDEO="$MAP_DIR/$FULL_VIDEO"
fi

METADATA="$MAP_DIR/metadata.json"
EVENTS="$MAP_DIR/output/event_log.jsonl"
EXACT_VIDEO_DIR="$MAP_DIR/video/rounds"
EXACT_LOG_DIR="$MAP_DIR/output/rounds"
COMPARISON_DIR="$MAP_DIR/output/transcription_comparison"
A_MAP_OUTPUT="$COMPARISON_DIR/A_full_map/map.jsonl"
A_ROUND_DIR="$COMPARISON_DIR/A_full_map/rounds"
B_VIDEO_DIR="$MAP_DIR/video/transcription_comparison/rounds_padded_5s"
B_LOG_DIR="$COMPARISON_DIR/B_padded_logs"
B_ROUND_DIR="$COMPARISON_DIR/B_padded_round"
C_ROUND_DIR="$COMPARISON_DIR/C_exact_round"
TIMING_JSON="$COMPARISON_DIR/timing.json"

for required_path in "$FULL_VIDEO" "$METADATA" "$EVENTS" "$EXACT_VIDEO_DIR" "$EXACT_LOG_DIR"; do
    if [ ! -e "$required_path" ]; then
        echo "[ERROR] Required input not found: $required_path" >&2
        exit 1
    fi
done

EXPECTED_ROUNDS="$(
    "$PYTHON_BIN" -c '
import json, sys
from pathlib import Path
numbers = []
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if row.get("type") == "round_end" and isinstance(row.get("round_number"), int):
        numbers.append(row["round_number"])
unique = sorted(set(numbers))
if not unique or unique != list(range(1, unique[-1] + 1)):
    raise SystemExit(f"invalid/non-continuous round_end sequence: {unique}")
print(len(unique))
' "$EVENTS"
)"

count_files() {
    local directory="$1"
    local pattern="$2"
    if [ ! -d "$directory" ]; then
        echo 0
        return
    fi
    find "$directory" -maxdepth 1 -type f -name "$pattern" | wc -l
}

require_count() {
    local label="$1"
    local directory="$2"
    local pattern="$3"
    local actual
    actual="$(count_files "$directory" "$pattern")"
    if [ "$actual" -ne "$EXPECTED_ROUNDS" ]; then
        echo "[ERROR] $label: expected $EXPECTED_ROUNDS files, found $actual in $directory" >&2
        exit 1
    fi
}

if [ "$(count_files "$B_VIDEO_DIR" 'round*.mp4')" -ne "$EXPECTED_ROUNDS" ] ||
   [ "$(count_files "$B_LOG_DIR" 'round*.log')" -ne "$EXPECTED_ROUNDS" ]; then
    echo "[STEP] Extracting B clips with 5-second pre/post padding"
    "$PYTHON_BIN" "$SCRIPT_DIR/extract_round_clips.py" \
        --video "$FULL_VIDEO" \
        --events "$EVENTS" \
        --video-output "$B_VIDEO_DIR" \
        --log-output "$B_LOG_DIR" \
        --pre-padding 5 \
        --post-padding 5
fi

require_count "Exact round videos" "$EXACT_VIDEO_DIR" 'round*.mp4'
require_count "Exact round logs" "$EXACT_LOG_DIR" 'round*.log'
require_count "Padded round videos" "$B_VIDEO_DIR" 'round*.mp4'
require_count "Padded round logs" "$B_LOG_DIR" 'round*.log'

COMMON_WHISPER_ARGS=(
    --model "$MODEL"
    --language "$LANGUAGE"
    --device "$DEVICE"
    --compute-type "$COMPUTE_TYPE"
    --beam-size "$BEAM_SIZE"
)
ROUND_WHISPER_ARGS=(
    "${COMMON_WHISPER_ARGS[@]}"
    --parallel-workers "$PARALLEL_WORKERS"
)
if [ "$OVERWRITE" = true ]; then
    COMMON_WHISPER_ARGS+=(--overwrite)
    ROUND_WHISPER_ARGS+=(--overwrite)
fi
if [ "$CONDITION_ON_PREVIOUS_TEXT" = true ]; then
    COMMON_WHISPER_ARGS+=(--condition-on-previous-text)
    ROUND_WHISPER_ARGS+=(--condition-on-previous-text)
fi

if [ "$OVERWRITE" = true ] || [ ! -f "$A_MAP_OUTPUT" ]; then
    A_MODE="fresh"
else
    A_MODE="cached"
fi
if [ "$OVERWRITE" = true ] || [ "$(count_files "$B_ROUND_DIR" 'round*.jsonl')" -ne "$EXPECTED_ROUNDS" ]; then
    B_MODE="fresh_or_partial"
else
    B_MODE="cached"
fi
if [ "$OVERWRITE" = true ] || [ "$(count_files "$C_ROUND_DIR" 'round*.jsonl')" -ne "$EXPECTED_ROUNDS" ]; then
    C_MODE="fresh_or_partial"
else
    C_MODE="cached"
fi

echo "[INFO] Map: $MAP_DIR"
echo "[INFO] Rounds: $EXPECTED_ROUNDS"

echo "[STEP] A: full-map STT, then exact round split"
start_seconds="$SECONDS"
"$PYTHON_BIN" "$SCRIPT_DIR/transcribe_map_and_split_rounds.py" \
    --video "$FULL_VIDEO" \
    --metadata "$METADATA" \
    --events "$EVENTS" \
    --map-output "$A_MAP_OUTPUT" \
    --round-output-dir "$A_ROUND_DIR" \
    --round-video-dir "$EXACT_VIDEO_DIR" \
    --round-pre-padding 0 \
    --round-post-padding 0 \
    "${COMMON_WHISPER_ARGS[@]}"
A_SECONDS="$((SECONDS - start_seconds))"
require_count "A transcripts" "$A_ROUND_DIR" 'round*.jsonl'

echo "[STEP] B: per-round STT with 5-second pre/post padding"
start_seconds="$SECONDS"
"$PYTHON_BIN" "$SCRIPT_DIR/transcribe_rounds.py" \
    --round-video-dir "$B_VIDEO_DIR" \
    --metadata "$METADATA" \
    --round-log-dir "$B_LOG_DIR" \
    --output-dir "$B_ROUND_DIR" \
    "${ROUND_WHISPER_ARGS[@]}"
B_SECONDS="$((SECONDS - start_seconds))"
require_count "B transcripts" "$B_ROUND_DIR" 'round*.jsonl'

echo "[STEP] C: existing exact per-round STT"
start_seconds="$SECONDS"
"$PYTHON_BIN" "$SCRIPT_DIR/transcribe_rounds.py" \
    --round-video-dir "$EXACT_VIDEO_DIR" \
    --metadata "$METADATA" \
    --round-log-dir "$EXACT_LOG_DIR" \
    --output-dir "$C_ROUND_DIR" \
    "${ROUND_WHISPER_ARGS[@]}"
C_SECONDS="$((SECONDS - start_seconds))"
require_count "C transcripts" "$C_ROUND_DIR" 'round*.jsonl'

mkdir -p "$COMPARISON_DIR"
printf \
    '{"A_full_map":{"stt_seconds":%s,"mode":"%s"},"B_padded_round":{"stt_seconds":%s,"mode":"%s"},"C_exact_round":{"stt_seconds":%s,"mode":"%s"},"model":"%s","language":"%s","round_count":%s}\n' \
    "$A_SECONDS" "$A_MODE" "$B_SECONDS" "$B_MODE" "$C_SECONDS" "$C_MODE" \
    "$MODEL" "$LANGUAGE" "$EXPECTED_ROUNDS" > "$TIMING_JSON"

echo "[STEP] Building comparison report"
"$PYTHON_BIN" "$SCRIPT_DIR/compare_transcription_methods.py" \
    --full-map-round-dir "$A_ROUND_DIR" \
    --padded-round-dir "$B_ROUND_DIR" \
    --padded-round-log-dir "$B_LOG_DIR" \
    --exact-round-dir "$C_ROUND_DIR" \
    --timing-json "$TIMING_JSON" \
    --output-json "$COMPARISON_DIR/report.json" \
    --output-markdown "$COMPARISON_DIR/report.md"

echo "[SUCCESS] Comparison complete: $COMPARISON_DIR/report.md"
