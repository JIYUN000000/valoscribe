# Timer Digit Templates

This directory contains template images for digits 0-9 used in template matching timer detection.

## Required Files

Place the following template images in this directory:
- `0.png` - Template for digit 0
- `1.png` - Template for digit 1
- `2.png` - Template for digit 2
- `3.png` - Template for digit 3
- `4.png` - Template for digit 4
- `5.png` - Template for digit 5
- `6.png` - Template for digit 6
- `7.png` - Template for digit 7
- `8.png` - Template for digit 8
- `9.png` - Template for digit 9

**Note:** Colon (:) and period (.) templates are NOT needed. The timer format is inferred from the number of detected digits:
- **3 digits** = m:ss format (e.g., "1:45" → detects "145" → 1 minute 45 seconds)
- **4 digits** = ss.ms format (e.g., "09.67" → detects "0967" → 9.67 seconds)

## Template Requirements

- **Format**: PNG (grayscale preferred, but color works)
- **Content**: Clean, cropped character from Valorant HUD timer display
- **Preprocessing**: Should match the preprocessing applied during detection:
  - Upscaled 3x with INTER_CUBIC
  - Otsu's automatic binary threshold (handles both white and red text)
  - White text on black background (no inversion)
- **Size**: Should be consistent with the preprocessed timer crops (typically ~50-100px wide after 3x upscale)

## Note on Red Timer Text

When the timer runs low, the text color changes to red. The preprocessing uses Otsu's automatic thresholding to handle both white text (normal) and red text (low timer), so you should extract templates from frames with white text for consistency.

## Automatic Extraction

You do not need to crop individual digits by hand. Pick a frame where the timer
is clearly visible and provide the value shown on screen:

```bash
valoscribe extract timer-digits video.mp4 \
  --frame 3596 \
  --value 1:04 \
  --output ./timer_digits \
  --save-debug
```

The command applies the same preprocessing as `TemplateTimerDetector`, removes
the colon or period, segments the digit glyphs, and saves them under their
labels. In this example it creates `1.png`, `0.png`, and `4.png`.

Run the command again on other labeled frames, using the same output directory.
Existing digits are preserved, and the summary reports which of `0` through `9`
are still missing:

```bash
valoscribe extract timer-digits video.mp4 \
  --frame 7120 \
  --value 0:23 \
  --output ./timer_digits
```

Once all ten files exist, apply the set to full VOD processing with:

```bash
valoscribe orchestrate process-vod video.mp4 metadata.json \
  --output ./output \
  --timer-templates ./timer_digits
```

For the VLR series pipeline, pass the same directory:

```bash
./scripts/process_vlr_series.sh VLR_URL ./series_output \
  --keep-map-video \
  --timer-templates ./timer_digits
```

The processing commands reject incomplete custom sets instead of silently
running with missing digits.

Accepted values are:

- `m:ss`, such as `1:04`, during the normal round timer
- `ss.cc`, such as `09.67`, during the final ten seconds

Use `--overwrite` if a clearer frame should replace an existing digit. Use
`--config path/to/hud.json` when the timer coordinates differ from
`champs2025.json`. `--save-debug` writes the original crop, binary crop, and an
annotated segmentation image under `OUTPUT/debug/`.

For locating candidate frames, the optional sampling command is:

```bash
valoscribe extract timer-crops video.mp4 \
  --output ./timer_crops \
  --interval 10
```
