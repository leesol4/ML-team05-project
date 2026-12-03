"""P04 — Closed95 S1에서 동결한 10개 관점 구성을 다른 과제·분할에 그대로 옮김 (추가 선택 없음)
- 관점 목록: configs/frozen_s1_closed95_multiview.json. 과제별 LightGBM 설정·반복 횟수는 기존 값 그대로
  S1: 노트북의 동결 값(Closed95 651은 P01에서 이미 수행 → 여기서는 Open96 904, Binary 505)
  S0: N02에서 노트북 절차(S0 Validation early stopping)로 정한 값(Closed95 453, Open96 555, Binary 837)
- 관점마다 Train으로 학습해 Validation·Test 확률을 저장. 구성이 실행 전에 고정돼 있으므로 Test 예측을 함께 저장해도 선택에 쓰이지 않음
사용: python p04_multiview_transfer.py <S0|S1> <task> [view ...]  → results/P04/<S>_<task>_<view>.npz (있으면 건너뜀)"""
import sys, os, json, time
from n02_team_repro import *
from p01_s1_views import view
PD = OUT / 'P04'; PD.mkdir(exist_ok=True)
ROUNDS = {('S1', 'open96'): 904, ('S1', 'binary'): 505, ('S0', 'closed95'): 453, ('S0', 'open96'): 555, ('S0', 'binary'): 837}
if __name__ == '__main__':
    PR, task = sys.argv[1], sys.argv[2]; SP = splits[PR]; V = sys.argv[3:] or json.load(open(CONF / 'frozen_s1_closed95_multiview.json', encoding='utf-8'))['views']
    ok = MON if task == 'closed95' else np.ones(len(meta), bool); tr, va, te = (np.flatnonzero((SP == p) & ok) for p in ('train', 'validation', 'test')); c = ROUND2[task]; y = labels(task)
    for v in V:
        path = PD / f'{PR}_{task}_{v}.npz'
        if path.exists(): continue
        X = view(v); t0 = time.time(); m, _ = train(task, X, {**c['params'], 'n_estimators': ROUNDS[(PR, task)]}, tr, class_weight=c['cw'], n_jobs=int(os.environ.get('NJOBS', os.cpu_count())))
        pv, pt = predict(m, X, va), predict(m, X, te); save_npz(path, val=pv.astype(np.float16), test=pt.astype(np.float16), va=va, te=te); del m
        print(PR, task, v, {k: round(float(x), 4) for k, x in course_metrics(task, y[va], pv).items() if k in ('Accuracy', 'TPR', 'FPR', 'TPR (site)', 'Detection rate')}, f'{time.time() - t0:.0f}s', flush=True)
