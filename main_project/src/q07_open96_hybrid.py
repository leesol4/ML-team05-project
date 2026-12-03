"""Q07 — Open96에서 '탐지 점수'와 '사이트 판정'을 서로 다른 결합 규칙으로 계산했을 때의 Validation 비교. 학습 없음, Test 미접근
탐지 점수 후보: 산술 평균의 사이트 확률 최대값(1122) / 기하 평균의 사이트 확률 최대값 / 1 - 산술 평균의 배경(95) 확률
사이트 판정 후보: 산술 평균 argmax(1122) / 기하 평균 argmax
기준값은 P06과 같이 Validation 비감시 트래픽의 목표 FPR(1·2·3·5%)에 맞춤
사용: python q07_open96_hybrid.py  → results/Q07_open96_hybrid.csv
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, CONF
from n02_team_repro import Y96

V = json.load(open(CONF / 'frozen_s1_closed95_multiview.json', encoding='utf-8'))['views']
rows = []
for PR in ('S1', 'S0'):
    ds = [np.load(OUT / 'P04' / f'{PR}_open96_{v}.npz') for v in V]
    ps = np.stack([d['val'] for d in ds]).astype(np.float64); y = Y96[ds[0]['va']]; mon = y != 95
    ar = ps.mean(0); lg = np.log(ps + 1e-6).mean(0); geo = np.exp(lg); geo /= geo.sum(1, keepdims=True)
    sites = {'arith': ar[:, :95].argmax(1), 'geo': lg[:, :95].argmax(1)}
    confs = {'arith_max': ar[:, :95].max(1), 'geo_max': geo[:, :95].max(1), '1-arith_p95': 1 - ar[:, 95]}
    for sn, site in sites.items():
        rows.append(dict(protocol=PR, conf='(none)', site=sn, target_val_fpr=np.nan, TPR_site=float((site == y)[mon].mean())))
    for cn, conf in confs.items():
        for sn, site in sites.items():
            for t in (.01, .02, .03, .05):
                th = np.sort(conf[~mon])[::-1][int(round(t * (~mon).sum()))]; pm = conf > th; pred = np.where(pm, site, 95)
                tp = (pm & (site == y))[mon].sum(); wp = (pm & (site != y))[mon].sum(); fp = pm[~mon].sum()
                rows.append(dict(protocol=PR, conf=cn, site=sn, target_val_fpr=t, FPR=float(pm[~mon].mean()), Detection=float(pm[mon].mean()),
                                 TPR_site=float(tp / mon.sum()), Precision=float(tp / max(tp + wp + fp, 1)),
                                 MacroF1=float(f1_score(y, pred, average='macro', zero_division=0))))
d = pd.DataFrame(rows); d.to_csv(OUT / 'Q07_open96_hybrid.csv', index=False)
pd.set_option('display.width', 220)
print(d.round(4).to_string(index=False))
