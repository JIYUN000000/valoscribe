# WDG Challengers Korea 2025 HUD profile

This profile contains WDG-specific HUD coordinates and templates. Select it
with `--hud-profile`; do not mix it with the default Champions templates.

```bash
uv run valoscribe orchestrate process-vod \
  VIDEO.mp4 \
  METADATA.json \
  --output OUTPUT_DIR \
  --hud-profile ./src/valoscribe/hud_profiles/wdg2025
```

The profile currently includes score digits 0-9, the preround credits icon,
and preround/active portraits for Cypher, Fade, Neon, Omen, Raze, Sova, Viper,
and Yoru.

To add another agent, extract its broadcast-specific portraits into this
profile's `templates` directory. `--player-index` is the on-screen row, and the
frame must show the corresponding HUD form.

```bash
uv run valoscribe extract agent-icon \
  --video VIDEO.mp4 --frame FRAME --player-index ROW --agent AGENT \
  --type preround-attack \
  --config ./src/valoscribe/config/wdg2025.json \
  --output-root ./src/valoscribe/hud_profiles/wdg2025/templates
```

Repeat for `preround-defense` when both team-color variants are available, and
extract the compact active portrait with:

```bash
uv run valoscribe extract agent-icon \
  --video VIDEO.mp4 --frame FRAME --player-index ROW --agent AGENT \
  --type active --icon-box 12,1,40,34 \
  --config ./src/valoscribe/config/wdg2025.json \
  --output-root ./src/valoscribe/hud_profiles/wdg2025/templates
```
