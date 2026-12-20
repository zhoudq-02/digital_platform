#!/usr/bin/env bash
set -eu

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TASK_HALL_DIR="$project_dir/task_hall"
export TASK_HALL_MODE="${1:-platform}"
options=()
case "$TASK_HALL_MODE" in
    platform)
        title="$(<"$TASK_HALL_DIR/platform_title.txt")"
        # Match the clean RTX view used by the Isaac Sim camera renderer.
        options=(--/exts/omni.kit.window.title/version=
                 --/persistent/app/viewport/displayOptions=3094 --/app/viewport/grid/enabled=false
                 --/app/file/ignoreUnsavedStage=true)
        ;;
    editor) title="公厕场景编辑器" ;;
    *) echo "Usage: $0 [platform|editor]" >&2; exit 2 ;;
esac
cd -- "$TASK_HALL_DIR"
exec "$project_dir/isaac-sim-6.2.0/isaac-sim.sh" \
    --/app/settings/persistent=false \
    "${options[@]}" \
    "--/app/window/title=$title" \
    --/app/window/fullscreen=false \
    --/app/window/width=1400 \
    --/app/window/height=880 \
    --/app/font/customFontPath=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc \
    "--/app/font/customRegionFiles=[$TASK_HALL_DIR/panel_characters.txt]" \
    --exec "$TASK_HALL_DIR/task_panel.py"
