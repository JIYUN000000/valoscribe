#!/usr/bin/env bash

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SOURCE_ROOT="$PROJECT_DIR/series_output"

DRY_RUN=false
CLEAN_OUTPUT=false
OVERWRITE=false
WITH_REEL=false
STOP_ON_ERROR=false
MAP_FILTERS=()

usage() {
    cat <<'EOF'
Usage:
  scripts/extract_all_highlights_per_round.sh [options]

Creates exactly one transcript-backed highlight per round for every complete
map under series_output. Incomplete maps are reported and skipped.

Options:
  --map RELATIVE_PATH  Process one map, e.g. 709680_name/map1_haven. Repeatable.
  --dry-run            Validate and print plans without changing files.
  --clean-output       Remove old generated highlights before writing new names.
  --overwrite          Allow ffmpeg to overwrite destination files.
  --with-reel          Also regenerate the combined map highlight reel.
  --stop-on-error      Stop after the first failed map.
  -h, --help           Show this help.

To migrate existing outputs to round-based numbering:
  scripts/extract_all_highlights_per_round.sh --clean-output --overwrite
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --map)
            MAP_FILTERS+=("${2:?--map requires a value}")
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            ;;
        --clean-output)
            CLEAN_OUTPUT=true
            ;;
        --overwrite)
            OVERWRITE=true
            ;;
        --with-reel)
            WITH_REEL=true
            ;;
        --stop-on-error)
            STOP_ON_ERROR=true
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
    echo "[ERROR] Python not found." >&2
    exit 1
fi

PYTHON_REAL_DIR="$(dirname "$(readlink -f "$PYTHON_BIN")")"
if ! command -v ffmpeg >/dev/null 2>&1 && [ -x "$PYTHON_REAL_DIR/ffmpeg" ]; then
    export PATH="$PYTHON_REAL_DIR:$PATH"
fi
if [ "$DRY_RUN" != true ] && ! command -v ffmpeg >/dev/null 2>&1; then
    echo "[ERROR] ffmpeg not found." >&2
    exit 1
fi

if [ "${#MAP_FILTERS[@]}" -gt 0 ]; then
    MAP_DIRS=()
    for relative_map in "${MAP_FILTERS[@]}"; do
        MAP_DIRS+=("$SOURCE_ROOT/$relative_map")
    done
else
    mapfile -t MAP_DIRS < <(
        find "$SOURCE_ROOT" -mindepth 2 -maxdepth 2 -type d -name 'map*' | sort
    )
fi

successes=()
failures=()
skipped=()

for map_dir in "${MAP_DIRS[@]}"; do
    relative_map="${map_dir#"$SOURCE_ROOT/"}"
    series_name="$(basename "$(dirname "$map_dir")")"
    if [[ "$series_name" == .* ]]; then
        continue
    fi

    round_video_dir="$map_dir/video/rounds_from_map/pre0_post5"
    round_log_dir="$map_dir/output/rounds_from_map/pre0_post5"
    round_transcript_dir="$map_dir/output/transcripts_from_map/rounds"
    video_output="$map_dir/video/highlights_hybrid"
    output_dir="$map_dir/output/highlights_hybrid"
    manifest_output="$output_dir/manifest.json"
    transcript_output_dir="$output_dir/transcripts"

    missing=()
    [ -d "$round_video_dir" ] || missing+=("$round_video_dir")
    [ -d "$round_log_dir" ] || missing+=("$round_log_dir")
    [ -d "$round_transcript_dir" ] || missing+=("$round_transcript_dir")
    if [ "${#missing[@]}" -gt 0 ]; then
        echo "[SKIP] $relative_map: missing one-per-round input(s)"
        skipped+=("$relative_map")
        continue
    fi

    args=(
        "$SCRIPT_DIR/extract_highlights_per_round.py"
        --round-video-dir "$round_video_dir"
        --round-log-dir "$round_log_dir"
        --round-transcript-dir "$round_transcript_dir"
        --video-output "$video_output"
        --manifest-output "$manifest_output"
        --transcript-output-dir "$transcript_output_dir"
    )
    if [ "$DRY_RUN" = true ]; then
        args+=(--dry-run)
    fi
    if [ "$CLEAN_OUTPUT" = true ]; then
        args+=(--clean-output)
    fi
    if [ "$OVERWRITE" = true ]; then
        args+=(--overwrite)
    fi
    if [ "$WITH_REEL" != true ]; then
        args+=(--no-reel)
    fi

    echo
    echo "================================================================"
    echo "[MAP] $relative_map"
    echo "================================================================"
    if "$PYTHON_BIN" "${args[@]}"; then
        successes+=("$relative_map")
    else
        failures+=("$relative_map")
        if [ "$STOP_ON_ERROR" = true ]; then
            break
        fi
    fi
done

echo
echo "============================== SUMMARY =============================="
echo "Succeeded: ${#successes[@]}"
echo "Failed: ${#failures[@]}"
echo "Skipped incomplete: ${#skipped[@]}"
if [ "${#failures[@]}" -gt 0 ]; then
    printf '  FAIL %s\n' "${failures[@]}"
    exit 1
fi
