#!/bin/bash
# 랩서버에서 1회: 고정 버전 Python 환경 생성 (<repo>/.venv). Python 3.9~3.12
#   bash server/setup_env.sh [python 실행 파일]
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
BASE=${1:-python3}
# 고정 버전(numpy 2.0.2, scipy 1.13.1)은 Python 3.9~3.12용 설치 파일만 있다. 범위 밖이면 설치 전에 멈춘다
if ! "$BASE" -c 'import sys; sys.exit(0 if (3, 9) <= sys.version_info[:2] <= (3, 12) else 1)'; then
  echo "$BASE 은 $("$BASE" -V 2>&1) 입니다. Python 3.9~3.12가 필요합니다." >&2
  echo "  예: uv python install 3.11 && bash server/setup_env.sh \"\$(uv python find 3.11)\"" >&2
  exit 1
fi
"$BASE" -m venv "$HERE/.venv"
"$HERE/.venv/bin/pip" install --upgrade pip
"$HERE/.venv/bin/pip" install -r "$HERE/requirements.txt"
"$HERE/.venv/bin/python" -c "import lightgbm, sklearn, numpy, pandas, scipy, matplotlib; print('ok', lightgbm.__version__, sklearn.__version__, numpy.__version__, pandas.__version__)"
# 한글 그림 글꼴이 없으면 그림 글자가 깨진다 (계산에는 영향 없음): sudo apt install fonts-nanum 또는 conda install -c conda-forge font-ttf-nanum
