#!/bin/bash
# 1129 재현 실행 (서버·로컬 공통). reproduce.py 옵션을 그대로 넘긴다.
#   bash run.sh                          전체: 분할 검증 → 피처 → 재학습 100개 모델 → 분석·곡선 → 대조 → 그림
#   bash run.sh --parallel 8             작업 8개를 동시에 (서버: NJOBS=16이면 16 × 8 = 128코어). 결과는 --parallel과 무관
#   bash run.sh --scope test             Test 표·곡선에 필요한 것만 (CV fold 0~2 생략)
#   bash run.sh --stage eval             학습이 끝난 뒤 분석만 다시
#   bash run.sh --stage bundle           학습한 확률 파일을 results/probabilities_bundle.zip으로 묶기 (채점용)
#   bash run.sh --bundle <zip>           묶음을 풀어 평가만 (로컬 채점, 수 분)
#   bash run.sh --dry-run                실행할 명령만 출력
# 오래 걸리므로 tmux/screen 안에서 또는 nohup으로 실행:  nohup bash run.sh > /dev/null 2>&1 &   (로그는 results/logs/)
# 환경 변수 (server/env.sh에서 설정): WF_DATA, WF_CACHE, WF_RESULTS, NJOBS, WF_PARALLEL, PY
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "$HERE/server/env.sh" ] && source "$HERE/server/env.sh"
PY=${PY:-$HERE/.venv/bin/python}
[ -x "$PY" ] || PY=python3
CORES=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
# NJOBS = 모델 하나의 LightGBM 스레드 수. 결과에 영향을 주므로 서버에서는 env.sh에 고정한다.
# 지정하지 않으면 코어 수와 16 중 작은 값 (LightGBM은 이 데이터 크기에서 16스레드를 넘으면 거의 빨라지지 않음)
export NJOBS=${NJOBS:-$(( CORES < 16 ? CORES : 16 ))}
export OMP_NUM_THREADS=$NJOBS
LOGDIR=${WF_RESULTS:-$HERE/results}/logs; mkdir -p "$LOGDIR"
LOG="$LOGDIR/run_$(date +%Y%m%d_%H%M%S).log"
echo "log: $LOG"
"$PY" -u "$HERE/reproduce.py" "$@" 2>&1 | tee "$LOG"
