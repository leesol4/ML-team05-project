"""Q06 — 10개 관점 확률의 결합 규칙 비교: 산술 평균(1122) vs 기하 평균(로그 확률 평균). 학습 없음
- S1 Closed95: P01 저장 확률 (CV fold 0~2, Validation fold 9). --test 를 주면 fold 10/11(Test)도 계산
- 그 외 과제: P04 저장 확률. Open96은 P06과 같은 절차(Validation에서 목표 FPR이 되는 기준값 → 같은 기준값을 Test에 적용)
- Binary는 기준값 0.5와, Validation에서 정한 기준값(산술 평균의 FPR에 맞춤 / F1 최대) 모두 보고
사용: python q06_geo_eval.py [--test]   → results/Q06_geo_eval.csv
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, CONF
from n02_team_repro import Y96, YB

V = json.load(open(CONF / 'frozen_s1_closed95_multiview.json', encoding='utf-8'))['views']
P1, P4 = OUT / 'P01', OUT / 'P04'
TEST = '--test' in sys.argv
# Test는 결합 규칙(v2)을 CV·Validation으로 정해 동결한 뒤에만 연다
assert not TEST or (CONF / 'frozen_s1_closed95_multiview_v2.json').exists(), 'v2 동결 전에는 Test를 열지 않음 (--test 없이 실행)'
EPS = 1e-6
rows = []


def combine(ps, rule):
    ps = np.stack(ps).astype(np.float64)
    if rule == 'arith':
        return ps.mean(0)
    if ps.ndim == 2:   # binary: 두 클래스의 로그 확률을 각각 평균한 뒤 정규화
        a, b = np.log(ps + EPS).mean(0), np.log(1 - ps + EPS).mean(0)
        return 1 / (1 + np.exp(b - a))
    g = np.exp(np.log(ps + EPS).mean(0))
    return g / g.sum(1, keepdims=True)


def add(**k): rows.append(k)


# ── S1 Closed95 ──
for rule in ('arith', 'geo'):
    for fold, part in [(0, 'cv0'), (1, 'cv1'), (2, 'cv2'), (9, 'validation')] + ([(10, 'test'), (11, 'test_trainval')] if TEST else []):
        ds = [np.load(P1 / f'{v}_f{fold}_s0.npz') for v in V]; idx = ds[0]['idx']
        pr = combine([d['p650'] for d in ds], rule).argmax(1); y = Y96[idx]
        add(protocol='S1', task='closed95', part=part, rule=rule, Accuracy=float((pr == y).mean()), MacroF1=float(f1_score(y, pr, average='macro')))

# ── S0 Closed95 ──
parts = [('validation', 'val', 'va')] + ([('test', 'test', 'te')] if TEST else [])
for rule in ('arith', 'geo'):
    ds = [np.load(P4 / f'S0_closed95_{v}.npz') for v in V]
    for part, k, ik in parts:
        pr = combine([d[k] for d in ds], rule).argmax(1); y = Y96[ds[0][ik]]
        add(protocol='S0', task='closed95', part=part, rule=rule, Accuracy=float((pr == y).mean()), MacroF1=float(f1_score(y, pr, average='macro')))


# ── Open96 (S1, S0): Validation 목표 FPR 기준값 ──
def open_metrics(p, y, th):
    mon = y != 95; conf = p[:, :95].max(1); site = p[:, :95].argmax(1); pm = conf > th; pred = np.where(pm, site, 95)
    tp = (pm & (site == y))[mon].sum(); fp = pm[~mon].sum(); wp = (pm & (site != y))[mon].sum()
    return dict(FPR=float(pm[~mon].mean()), Detection=float(pm[mon].mean()), TPR_site=float(tp / mon.sum()),
                Precision=float(tp / max(tp + wp + fp, 1)), MacroF1=float(f1_score(y, pred, average='macro', zero_division=0)))


for PR in ('S1', 'S0'):
    ds = [np.load(P4 / f'{PR}_open96_{v}.npz') for v in V]
    for rule in ('arith', 'geo'):
        pv = combine([d['val'] for d in ds], rule); yv = Y96[ds[0]['va']]; monv = yv != 95; confv = pv[:, :95].max(1)
        pt = combine([d['test'] for d in ds], rule) if TEST else None
        for target in (.01, .02, .03, .05):
            n = int(round(target * (~monv).sum())); th = float(np.sort(confv[~monv])[::-1][n])
            add(protocol=PR, task='open96', part='validation', rule=rule, target_val_fpr=target, threshold=th, **open_metrics(pv, yv, th))
            if TEST: add(protocol=PR, task='open96', part='test', rule=rule, target_val_fpr=target, threshold=th, **open_metrics(pt, Y96[ds[0]['te']], th))


# ── S1 Binary ──
def bin_metrics(s, y, th):
    pred = s >= th; tp = (pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum()
    return dict(TPR=float(tp / (y == 1).sum()), FPR=float(fp / (y == 0).sum()), Precision=float(tp / max(tp + fp, 1)),
                F1=float(2 * tp / ((y == 1).sum() + pred.sum())), AUC=float(roc_auc_score(y, s)))


ds = [np.load(P4 / f'S1_binary_{v}.npz') for v in V]; yv = YB[ds[0]['va']]
sa = combine([d['val'] for d in ds], 'arith'); base_fpr = bin_metrics(sa, yv, .5)['FPR']
for rule in ('arith', 'geo'):
    sv = combine([d['val'] for d in ds], rule); st = combine([d['test'] for d in ds], rule) if TEST else None
    neg = np.sort(sv[yv == 0])[::-1]
    cand = np.unique(np.round(sv, 4)); f1s = [bin_metrics(sv, yv, t)['F1'] for t in cand]
    ths = {'0.5': .5, 'val_fpr=arith@0.5': float(neg[int(round(base_fpr * len(neg)))]) + 1e-9,
           'val_fpr=0.20': float(neg[int(round(.20 * len(neg)))]) + 1e-9, 'val_f1_max': float(cand[int(np.argmax(f1s))])}
    for name, th in ths.items():
        add(protocol='S1', task='binary', part='validation', rule=rule, th_rule=name, threshold=th, **bin_metrics(sv, yv, th))
        if TEST: add(protocol='S1', task='binary', part='test', rule=rule, th_rule=name, threshold=th, **bin_metrics(st, YB[ds[0]['te']], th))

d = pd.DataFrame(rows); d.to_csv(OUT / ('Q06_geo_eval_test.csv' if TEST else 'Q06_geo_eval.csv'), index=False)
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 30)
for (pr, task), g in d.groupby(['protocol', 'task'], sort=False):
    print(f'\n== {pr} {task} =='); print(g.dropna(axis=1, how='all').drop(columns=['protocol', 'task']).round(4).to_string(index=False))
