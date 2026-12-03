#!/bin/bash
# Slurm을 쓰는 서버라면:  sbatch server/slurm_job.sh [run.sh 옵션]
# (Slurm이 없는 서버는 tmux 안에서 bash run.sh --parallel 8)
#SBATCH --job-name=wf1129
#SBATCH --cpus-per-task=128
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=wf1129_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export NJOBS=${NJOBS:-16}                                          # 모델 하나의 스레드 수 (결과에 영향, 고정)
export WF_PARALLEL=$(( ${SLURM_CPUS_PER_TASK:-128} / NJOBS ))      # 동시 작업 수 (결과에 영향 없음)
bash run.sh "$@"
