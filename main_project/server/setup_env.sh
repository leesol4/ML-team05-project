#!/bin/bash
# 랩서버에서 1회: 고정 버전 Python 환경 생성 (<repo>/.venv). Python 3.9~3.12
#   bash server/setup_env.sh [python 실행 파일]
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
BASE=${1:-python3}
"$BASE" -m venv "$HERE/.venv"
"$HERE/.venv/bin/pip" install --upgrade pip
"$HERE/.venv/bin/pip" install -r "$HERE/requirements.txt"
"$HERE/.venv/bin/python" -c "import lightgbm, sklearn, numpy, pandas, scipy, matplotlib; print('ok', lightgbm.__version__, sklearn.__version__, numpy.__version__, pandas.__version__)"
# 한글 그림 글꼴이 없으면 그림 글자가 깨진다 (계산에는 영향 없음): sudo apt install fonts-nanum 또는 conda install -c conda-forge font-ttf-nanum
