"""Q09 — S1 Binary: 관점별 판별력(AUC)과 관점 묶음별 앙상블 비교 (Validation만). 학습 없음, Test 미접근
기준값 이동은 같은 ROC 곡선 위의 이동이라 모델 개선이 아님 → AUC와 '같은 FPR에서의 TPR'로 비교
사용: python q09_binary_views.py  → results/Q09_binary_views.csv
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, CONF
from n02_team_repro import YB

V = json.load(open(CONF / 'frozen_s1_closed95_multiview.json', encoding='utf-8'))['views']
D = {v: np.load(OUT / 'P04' / f'S1_binary_{v}.npz') for v in V}; y = YB[D['full']['va']]
P = {v: D[v]['val'].astype(np.float64) for v in V}


def geo(ps):
    ps = np.stack(ps); a, b = np.log(ps + 1e-6).mean(0), np.log(1 - ps + 1e-6).mean(0); return 1 / (1 + np.exp(b - a))


def row(name, s):
    neg = np.sort(s[y == 0])[::-1]; r = dict(model=name, AUC=roc_auc_score(y, s))
    for f in (.10, .15, .20, .25):
        r[f'TPR@FPR{int(f * 100)}'] = float((s[y == 1] > neg[int(round(f * len(neg)))]).mean())
    pred = s >= .5; r['TPR@0.5'] = float(pred[y == 1].mean()); r['FPR@0.5'] = float(pred[y == 0].mean())
    return r


rows = [row(v, P[v]) for v in V]
SETS = {'all10': V, 'full+nosize': ['full', 'nosize'], 'full+nosize+prefix(5)': [v for v in V if not v.startswith('sl_')],
        'slices only(5)': [v for v in V if v.startswith('sl_')], 'all but sl_W1000_3000(9)': [v for v in V if v != 'sl_W1000_3000']}
for n, vs in SETS.items():
    rows.append(row(f'arith {n}', np.mean([P[v] for v in vs], axis=0))); rows.append(row(f'geo   {n}', geo([P[v] for v in vs])))
d = pd.DataFrame(rows); d.to_csv(OUT / 'Q09_binary_views.csv', index=False)
pd.set_option('display.width', 220); print(d.round(4).to_string(index=False))
