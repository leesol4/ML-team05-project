"""Q10 — 동결 구성 v2(configs/frozen_s1_closed95_multiview_v2.json)를 1122 구성과 나란히 Validation·Test에서 평가. 학습 없음
v2 규칙 (모두 Test를 보기 전에 CV·Validation으로 정함):
- Closed95: 10개 관점 로그 확률 평균의 argmax (기하 평균)
- Open96 : 탐지 점수는 1122와 같음(산술 평균의 사이트 확률 최대값, Validation 목표 FPR 기준값), 사이트 판정만 기하 평균 argmax
- Binary : 점수 = 정규화한 기하 평균. 기준값은 0.5와 Validation F1 최대 기준값 두 가지 보고
사용: python q10_test_v2.py  → results/Q10_test_v2.csv
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, CONF
from n02_team_repro import Y96, YB

assert (CONF / 'frozen_s1_closed95_multiview_v2.json').exists(), 'v2 동결 전에는 Test를 열지 않음'
C = json.load(open(CONF / 'frozen_s1_closed95_multiview_v2.json', encoding='utf-8')); V = C['views']
P1, P4, EPS = OUT / 'P01', OUT / 'P04', 1e-6
rows = []


def stack(ps): return np.stack(ps).astype(np.float64)
def glog(ps): return np.log(ps + EPS).mean(0)


def closed(name, ps, y, part, protocol):
    for model, pr in (('1122 arith', ps.mean(0).argmax(1)), ('v2 geo', glog(ps).argmax(1))):
        rows.append(dict(protocol=protocol, task='closed95', part=part, model=model, Accuracy=float((pr == y).mean()), MacroF1=float(f1_score(y, pr, average='macro'))))


# S1 Closed95: fold 9 = Validation, 10 = Train→Test, 11 = Train+Validation→Test
for fold, part in ((9, 'validation'), (10, 'test'), (11, 'test (train+val)')):
    ds = [np.load(P1 / f'{v}_f{fold}_s0.npz') for v in V]
    closed('S1', stack([d['p650'] for d in ds]), Y96[ds[0]['idx']], part, 'S1')
ds = [np.load(P4 / f'S0_closed95_{v}.npz') for v in V]
for part, k, ik in (('validation', 'val', 'va'), ('test', 'test', 'te')):
    closed('S0', stack([d[k] for d in ds]), Y96[ds[0][ik]], part, 'S0')


def open_m(conf, site, y, th):
    mon = y != 95; pm = conf > th; pred = np.where(pm, site, 95)
    tp = (pm & (site == y))[mon].sum(); wp = (pm & (site != y))[mon].sum(); fp = pm[~mon].sum()
    return dict(FPR=float(pm[~mon].mean()), Detection=float(pm[mon].mean()), TPR_site=float(tp / mon.sum()), Precision=float(tp / max(tp + wp + fp, 1)),
                MacroF1=float(f1_score(y, pred, average='macro', zero_division=0)))


for PR in ('S1', 'S0'):
    ds = [np.load(P4 / f'{PR}_open96_{v}.npz') for v in V]
    pv, pt = stack([d['val'] for d in ds]), stack([d['test'] for d in ds]); yv, yt = Y96[ds[0]['va']], Y96[ds[0]['te']]
    cv_, ct_ = pv.mean(0)[:, :95].max(1), pt.mean(0)[:, :95].max(1)
    for target in (.01, .02, .03, .05):
        th = float(np.sort(cv_[yv == 95])[::-1][int(round(target * (yv == 95).sum()))])
        for model, sv, st in (('1122 arith', pv.mean(0)[:, :95].argmax(1), pt.mean(0)[:, :95].argmax(1)), ('v2 geo site', glog(pv)[:, :95].argmax(1), glog(pt)[:, :95].argmax(1))):
            rows.append(dict(protocol=PR, task='open96', part='validation', model=model, target_val_fpr=target, threshold=th, **open_m(cv_, sv, yv, th)))
            rows.append(dict(protocol=PR, task='open96', part='test', model=model, target_val_fpr=target, threshold=th, **open_m(ct_, st, yt, th)))


def bgeo(ps): a, b = np.log(ps + EPS).mean(0), np.log(1 - ps + EPS).mean(0); return 1 / (1 + np.exp(b - a))
def bin_m(s, y, th):
    pred = s >= th; tp = (pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum()
    return dict(TPR=float(tp / (y == 1).sum()), FPR=float(fp / (y == 0).sum()), Precision=float(tp / max(tp + fp, 1)), F1=float(2 * tp / ((y == 1).sum() + pred.sum())), AUC=float(roc_auc_score(y, s)))


ds = [np.load(P4 / f'S1_binary_{v}.npz') for v in V]; pv, pt = stack([d['val'] for d in ds]), stack([d['test'] for d in ds]); yv, yt = YB[ds[0]['va']], YB[ds[0]['te']]
for model, sv, st in (('1122 arith', pv.mean(0), pt.mean(0)), ('v2 geo', bgeo(pv), bgeo(pt))):
    cand = np.unique(np.round(sv, 4)); thf = float(cand[int(np.argmax([bin_m(sv, yv, t)['F1'] for t in cand]))])
    for th_rule, th in (('0.5', .5), ('val F1 max', thf)):
        rows.append(dict(protocol='S1', task='binary', part='validation', model=model, th_rule=th_rule, threshold=th, **bin_m(sv, yv, th)))
        rows.append(dict(protocol='S1', task='binary', part='test', model=model, th_rule=th_rule, threshold=th, **bin_m(st, yt, th)))

d = pd.DataFrame(rows); d.to_csv(OUT / 'Q10_test_v2.csv', index=False)
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 30)
for (pr, task), g in d.groupby(['protocol', 'task'], sort=False):
    print(f'\n== {pr} {task} =='); print(g.dropna(axis=1, how='all').drop(columns=['protocol', 'task']).sort_values(['part', 'model'], kind='stable').round(4).to_string(index=False))
