#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SOURCE_ROOT="$PROJECT_DIR/series_output"

DRY_RUN=false
ALLOW_PARTIAL=false
OVERWRITE=false

usage() {
    cat <<'EOF'
Usage:
  scripts/package_training_dataset.sh DESTINATION [options]

Options:
  --dry-run         Show what would be copied without writing files.
  --allow-partial   Package available files and warn about missing outputs.
  --overwrite       Allow newer source files to replace destination files.
  -h, --help        Show this help.

By default the script requires every selected map to contain:
  - map full video, metadata, and event_log.jsonl
  - map transcript from output/transcripts_from_map/map.jsonl
  - round videos/logs from the rounds_from_map/pre0_post5 directories
  - round transcripts from output/transcripts_from_map/rounds
  - highlight clips/transcripts/manifests from the highlights_hybrid directories

Every map directory matching series_output/<match>/map<number>_<name> is
discovered automatically. No match or map list needs to be maintained here.

Examples:
  scripts/package_training_dataset.sh /data/valorant_dataset --dry-run --allow-partial
  scripts/package_training_dataset.sh /data/valorant_dataset
EOF
}

if [ "$#" -lt 1 ]; then
    usage >&2
    exit 2
fi

DESTINATION="$1"
shift

while [ "$#" -gt 0 ]; do
    case "$1" in
        --dry-run)
            DRY_RUN=true
            ;;
        --allow-partial)
            ALLOW_PARTIAL=true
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

if [ "$DESTINATION" = "/" ] || [ "$DESTINATION" = "$PROJECT_DIR" ]; then
    echo "[ERROR] Refusing unsafe destination: $DESTINATION" >&2
    exit 2
fi

if command -v realpath >/dev/null 2>&1; then
    DESTINATION="$(realpath -m "$DESTINATION")"
fi

# Discover every map currently present under series_output. The separator is
# safe because generated match/map directory names do not contain "|".
MAP_SPECS=()
while IFS= read -r source_map_dir; do
    match_name="$(basename "$(dirname "$source_map_dir")")"
    map_name="$(basename "$source_map_dir")"
    MAP_SPECS+=("$match_name|$map_name")
done < <(
    find "$SOURCE_ROOT" \
        -mindepth 2 -maxdepth 2 \
        -type d -name 'map[0-9]*_*' \
        -print | sort
)

if [ "${#MAP_SPECS[@]}" -eq 0 ]; then
    echo "[ERROR] No map directories found under: $SOURCE_ROOT" >&2
    exit 1
fi

echo "[INFO] Discovered ${#MAP_SPECS[@]} map directories under $SOURCE_ROOT"

# NAS shares commonly reject chown/chgrp/chmod even when file creation is allowed.
# Preserve file contents, paths, symlinks, and timestamps without attempting to
# copy local ownership, group, or permission metadata.
RSYNC_ARGS=(-a --no-owner --no-group --no-perms --omit-dir-times)
if [ "$DRY_RUN" = true ]; then
    RSYNC_ARGS+=(--dry-run --itemize-changes)
fi
if [ "$OVERWRITE" != true ]; then
    RSYNC_ARGS+=(--ignore-existing)
fi

copy_file() {
    local source_file="$1"
    local destination_file="$2"
    local destination_dir
    destination_dir="$(dirname "$destination_file")"

    if [ "$DRY_RUN" = true ]; then
        echo "[COPY] $source_file -> $destination_file"
        return
    fi
    mkdir -p "$destination_dir"
    rsync "${RSYNC_ARGS[@]}" "$source_file" "$destination_file"
}

copy_directory_contents() {
    local source_dir="$1"
    local destination_dir="$2"

    if [ "$DRY_RUN" = true ]; then
        echo "[COPY] $source_dir/ -> $destination_dir/"
        return
    fi
    mkdir -p "$destination_dir"
    rsync "${RSYNC_ARGS[@]}" "$source_dir/" "$destination_dir/"
}

write_highlight_manifest() {
    local source_file="$1"
    local destination_file="$2"
    local dataset_map_path="$3"
    local destination_dir
    local temporary_file
    destination_dir="$(dirname "$destination_file")"

    if [ "$DRY_RUN" = true ]; then
        echo "[GENERATE] $source_file -> $destination_file (rewrite dataset-relative paths)"
        return
    fi
    if [ -f "$destination_file" ] && [ "$OVERWRITE" != true ]; then
        echo "[SKIP] Existing highlight manifest: $destination_file"
        return
    fi

    mkdir -p "$destination_dir"
    temporary_file="$destination_file.tmp"
    jq --arg map_path "$dataset_map_path" '
        map(
            .output_video = (
                $map_path + "/videos/highlights/" + (.output_video | split("/") | last)
            )
            | .round_video = (
                $map_path + "/videos/rounds/" + (.round_video | split("/") | last)
            )
            | .transcript_path = (
                $map_path + "/annotations/highlight_transcripts/"
                + ((.output_video | split("/") | last) | sub("\\.mp4$"; ".jsonl"))
            )
            | del(.reel_video)
        )
    ' "$source_file" > "$temporary_file"
    mv "$temporary_file" "$destination_file"
}

find_full_video() {
    local map_dir="$1"
    if [ ! -d "$map_dir/video" ]; then
        return 0
    fi
    find "$map_dir/video" -maxdepth 1 -type f -name 'map*_full.mp4' -print -quit
}

missing=()

for spec in "${MAP_SPECS[@]}"; do
    IFS='|' read -r match_name map_name <<< "$spec"
    source_match_dir="$SOURCE_ROOT/$match_name"
    source_map_dir="$source_match_dir/$map_name"

    full_video="$(find_full_video "$source_map_dir")"
    map_transcript="$source_map_dir/output/transcripts_from_map/map.jsonl"
    round_video_dir="$source_map_dir/video/rounds_from_map/pre0_post5"
    round_log_dir="$source_map_dir/output/rounds_from_map/pre0_post5"
    transcript_dir="$source_map_dir/output/transcripts_from_map/rounds"
    highlight_video_dir="$source_map_dir/video/highlights_hybrid"
    highlight_output_dir="$source_map_dir/output/highlights_hybrid"
    highlight_manifest="$highlight_output_dir/manifest.json"
    highlight_transcript_dir="$highlight_output_dir/transcripts"

    required_paths=(
        "$source_match_dir/series_metadata.json"
        "$source_map_dir/metadata.json"
        "$source_map_dir/output/event_log.jsonl"
        "$full_video"
        "$map_transcript"
        "$round_video_dir"
        "$round_log_dir"
        "$transcript_dir"
        "$highlight_video_dir"
        "$highlight_manifest"
        "$highlight_transcript_dir"
    )

    for required_path in "${required_paths[@]}"; do
        if [ -z "$required_path" ] || [ ! -e "$required_path" ]; then
            missing+=("$match_name/$map_name: ${required_path:-required generated output not found}")
        fi
    done

    if [ -d "$round_video_dir" ] && [ -d "$round_log_dir" ] && [ -d "$transcript_dir" ]; then
        round_video_count="$(find "$round_video_dir" -maxdepth 1 -type f -name 'round*.mp4' | wc -l)"
        round_log_count="$(find "$round_log_dir" -maxdepth 1 -type f -name 'round*.log' | wc -l)"
        transcript_count="$(find "$transcript_dir" -maxdepth 1 -type f -name 'round*.jsonl' | wc -l)"
        if [ "$round_video_count" -eq 0 ] || \
            [ "$round_video_count" -ne "$round_log_count" ] || \
            [ "$round_video_count" -ne "$transcript_count" ]; then
            missing+=("$match_name/$map_name: round count mismatch (videos=$round_video_count logs=$round_log_count transcripts=$transcript_count)")
        fi
    fi

    if [ -d "$highlight_video_dir" ] && [ -f "$highlight_manifest" ] && [ -d "$highlight_transcript_dir" ]; then
        highlight_video_count="$(find "$highlight_video_dir" -maxdepth 1 -type f -name 'highlight_[0-9][0-9][0-9]*.mp4' | wc -l)"
        highlight_manifest_count="$(jq 'length' "$highlight_manifest")"
        highlight_transcript_count="$(find "$highlight_transcript_dir" -maxdepth 1 -type f -name 'highlight_[0-9][0-9][0-9]*.jsonl' | wc -l)"
        if [ "$highlight_video_count" -eq 0 ] || \
            [ "$highlight_video_count" -ne "$highlight_manifest_count" ] || \
            [ "$highlight_video_count" -ne "$highlight_transcript_count" ]; then
            missing+=("$match_name/$map_name: highlight count mismatch (videos=$highlight_video_count transcripts=$highlight_transcript_count manifest=$highlight_manifest_count)")
        fi
    fi
done

if [ "${#missing[@]}" -gt 0 ]; then
    echo "[WARN] Missing dataset inputs (${#missing[@]}):" >&2
    printf '  - %s\n' "${missing[@]}" >&2
    if [ "$ALLOW_PARTIAL" != true ]; then
        echo "[ERROR] Nothing was copied. Finish processing or use --allow-partial." >&2
        exit 1
    fi
fi

for spec in "${MAP_SPECS[@]}"; do
    IFS='|' read -r match_name map_name <<< "$spec"
    source_match_dir="$SOURCE_ROOT/$match_name"
    source_map_dir="$source_match_dir/$map_name"
    destination_match_dir="$DESTINATION/$match_name"
    destination_map_dir="$destination_match_dir/$map_name"

    echo
    echo "[MAP] $match_name/$map_name"

    if [ -f "$source_match_dir/series_metadata.json" ]; then
        copy_file "$source_match_dir/series_metadata.json" "$destination_match_dir/match_metadata.json"
    fi
    if [ -f "$source_map_dir/metadata.json" ]; then
        copy_file "$source_map_dir/metadata.json" "$destination_map_dir/annotations/metadata.json"
    fi
    if [ -f "$source_map_dir/output/event_log.jsonl" ]; then
        copy_file "$source_map_dir/output/event_log.jsonl" "$destination_map_dir/annotations/event_log.jsonl"
    fi

    full_video="$(find_full_video "$source_map_dir")"
    if [ -n "$full_video" ]; then
        copy_file "$full_video" "$destination_map_dir/source/$(basename "$full_video")"
    fi
    map_transcript="$source_map_dir/output/transcripts_from_map/map.jsonl"
    if [ -f "$map_transcript" ]; then
        copy_file "$map_transcript" "$destination_map_dir/source/map_transcript.jsonl"
    fi

    round_video_dir="$source_map_dir/video/rounds_from_map/pre0_post5"
    if [ -d "$round_video_dir" ]; then
        copy_directory_contents "$round_video_dir" "$destination_map_dir/videos/rounds"

        round_log_dir="$source_map_dir/output/rounds_from_map/pre0_post5"
        if [ -d "$round_log_dir" ]; then
            copy_directory_contents "$round_log_dir" "$destination_map_dir/annotations/round_logs"
        fi

        transcript_dir="$source_map_dir/output/transcripts_from_map/rounds"
        if [ -d "$transcript_dir" ]; then
            copy_directory_contents "$transcript_dir" "$destination_map_dir/annotations/transcripts"
        fi
    fi

    highlight_video_dir="$source_map_dir/video/highlights_hybrid"
    highlight_output_dir="$source_map_dir/output/highlights_hybrid"
    highlight_manifest="$highlight_output_dir/manifest.json"
    if [ -d "$highlight_video_dir" ]; then

        if [ "$DRY_RUN" = true ]; then
            echo "[COPY] $highlight_video_dir/highlight_NNN*.mp4 -> $destination_map_dir/videos/highlights/"
        else
            mkdir -p "$destination_map_dir/videos/highlights"
            rsync "${RSYNC_ARGS[@]}" \
                --include='highlight_[0-9][0-9][0-9]*.mp4' \
                --exclude='*' \
                "$highlight_video_dir/" "$destination_map_dir/videos/highlights/"
        fi

        if [ -f "$highlight_manifest" ]; then
            write_highlight_manifest \
                "$highlight_manifest" \
                "$destination_map_dir/annotations/highlight_manifest.json" \
                "$match_name/$map_name"
        fi
        if [ -f "$highlight_output_dir/candidate_manifest.json" ]; then
            copy_file "$highlight_output_dir/candidate_manifest.json" "$destination_map_dir/annotations/highlight_candidate_manifest.json"
        fi
        if [ -d "$highlight_output_dir/transcripts" ]; then
            copy_directory_contents "$highlight_output_dir/transcripts" "$destination_map_dir/annotations/highlight_transcripts"
        fi
    fi
done

echo
if [ "$DRY_RUN" = true ]; then
    echo "[SUCCESS] Dry run complete: $DESTINATION"
else
    echo "[SUCCESS] Dataset package updated: $DESTINATION"
fi
