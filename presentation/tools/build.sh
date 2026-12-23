#!/bin/bash
# 第3回（教師なし学習）の説明用スライドを，16:9 テンプレートから組み立てる．
#
# usage: presentation/tools/build.sh [OUT.pptx]
#   OUT.pptx  出力先（省略時 presentation/output/FY2026_kadai3_draft.pptx）
#
# 図（presentation/assets/figs）は figures.py で作っておく（README 参照）．
#
# 環境変数:
#   PYTHON      lxml, python-pptx の入った python（省略時 python3）
#   PPTX_SKILL  pptx スキルのディレクトリ（validate.py を使う．見つからなければ検証を飛ばす）
set -euo pipefail

TOOLS=$(cd "$(dirname "$0")" && pwd)
PRES=$(dirname "$TOOLS")
mkdir -p "$PRES/output"
OUT=${1:-$PRES/output/FY2026_kadai3_draft.pptx}
PY=${PYTHON:-python3}
SK=${PPTX_SKILL:-$HOME/.claude/skills/synced/45e882e8-0b08-4526-8ef9-7ccaa90bf881_7a68918e-a4b8-4c17-b999-029e92742f1b/pptx}

"$PY" "$TOOLS/content.py" "$PRES/assets/lecture_template.potx" "$PRES/assets/figs" "$OUT"

if [ -f "$SK/scripts/office/validate.py" ]; then
  "$PY" "$SK/scripts/office/validate.py" "$OUT"
else
  echo "PPTX_SKILL が見つからないので検証を飛ばします: $SK" >&2
fi
echo "wrote $OUT"
