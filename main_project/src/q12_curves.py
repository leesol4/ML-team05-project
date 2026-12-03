"""Q12 — Open-world 과제의 ROC 곡선과 Precision-Recall 곡선 (학습 없음, 저장 확률만 읽음)

대상: S1·S0 Open96, S1 Binary. Validation과 Test 각각. 비교: full 단일 관점 / 1122(산술 평균) / v2(1129 규칙)
  * Closed95는 비감시(negative) 표본이 없어 ROC·PR이 정의되지 않으므로 Accuracy·Macro-F1만 보고한다 (q06, q10).

점수 정의 (q10과 같음)
  Open96  탐지 점수 conf = 사이트 95개 확률 중 최대값. 1122·v2 모두 산술 평균의 최대값 (v2는 사이트 판정만 기하 평균 argmax)
          (a) 탐지 곡선  : 감시(1) vs 비감시(0)를 conf로 가르는 일반 ROC / PR (sklearn)
          (b) 사이트 곡선: 기준값을 내리며 conf > 기준값인 표본을 '감시로 판정'.
                TPR(site) = 감시 중 탐지되고 사이트까지 맞은 비율, FPR = 비감시 중 탐지된 비율,
                Precision = 사이트까지 맞은 탐지 / 전체 탐지 (q10의 Precision과 같은 식)
              → 성능표의 'TPR(site) @ FPR' 운영 지점은 이 곡선 위의 점이다
  Binary  점수 = 관점 평균 P(감시). 1122 = 산술 평균, v2 = 정규화한 기하 평균. 일반 ROC / PR
그림의 점: Test 그림에는 Validation에서 정한 운영 지점(Open96: Val FPR 3%(S1)·2%(S0) 기준값, Binary: 0.5)을 표시

사용: python q12_curves.py   → results/Q12_curves.csv (AUC, AP, 곡선 요약), results/curves/*.png
"""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from common import OUT, CONF, korean_font
from n02_team_repro import Y96, YB

V = json.load(open(CONF / 'frozen_s1_closed95_multiview_v2.json', encoding='utf-8'))['views']
P4, EPS = OUT / 'P04', 1e-6
DST = OUT / 'curves'; DST.mkdir(parents=True, exist_ok=True)
OP_FPR = {'S1': .03, 'S0': .02}          # 성능표 운영 지점 (Validation 목표 FPR)
STYLE = {'full 단일': dict(color='#9c9c9c', ls=':'), '1122 산술': dict(color='#555555', ls='--'), 'v2 (1129)': dict(color='#257de0', ls='-')}
plt.rcParams.update({'font.family': korean_font(), 'axes.unicode_minus': False, 'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e7e7e7', 'figure.dpi': 130, 'savefig.bbox': 'tight'})
rows = []


def site_curve(conf, site, y):
    """사이트 곡선: conf 내림차순으로 기준값을 내릴 때의 (FPR, TPR(site), Precision). 동점은 한 번에 처리"""
    mon = y != 95; o = np.argsort(-conf, kind='stable'); c = conf[o]
    hit = np.cumsum((mon & (site == y))[o]); fp = np.cumsum(~mon[o]); k = np.arange(1, len(c) + 1)
    last = np.r_[np.flatnonzero(np.diff(c) != 0), len(c) - 1]          # 같은 점수의 마지막 위치 = 기준값 하나
    fpr = np.r_[0, fp[last] / (~mon).sum()]; tpr = np.r_[0, hit[last] / mon.sum()]; prec = np.r_[1, hit[last] / k[last]]
    return fpr, tpr, prec


def op_point(conf, site, y, th):
    mon = y != 95; pm = conf > th; tp = (pm & (site == y))[mon].sum()
    return float(pm[~mon].mean()), float(tp / mon.sum()), float(tp / max(pm.sum(), 1))


def panel(ax_roc, ax_pr, curves, title, ops=None):
    for name, (fpr, tpr, rec, prec, auc, ap) in curves.items():
        ax_roc.plot(fpr, tpr, lw=1.4, label=f'{name}  AUC {auc:.4f}', **STYLE[name])
        ax_pr.plot(rec, prec, lw=1.4, label=f'{name}  AP {ap:.4f}', **STYLE[name])
    for name, (fx, ty, pr) in (ops or {}).items():
        ax_roc.plot(fx, ty, 'o', ms=5, color=STYLE[name]['color']); ax_pr.plot(ty, pr, 'o', ms=5, color=STYLE[name]['color'])
    ax_roc.plot([0, 1], [0, 1], color='#cfcfcf', lw=.8)
    ax_roc.set(xlim=(0, 1), ylim=(0, 1.01), xlabel='FPR', title=f'{title} — ROC'); ax_pr.set(xlim=(0, 1), ylim=(0, 1.01), xlabel='Recall', ylabel='Precision', title=f'{title} — PR')
    ax_roc.legend(loc='lower right', fontsize=7.5, frameon=False); ax_pr.legend(loc='lower left', fontsize=7.5, frameon=False)


def have(prefix):
    miss = [v for v in V if not (P4 / f'{prefix}_{v}.npz').exists()]
    if miss: print(f'건너뜀 {prefix}: 확률 파일 {len(miss)}개 없음 (예: {prefix}_{miss[0]}.npz)')
    return not miss


def stack(key, ds): return np.stack([d[key] for d in ds]).astype(np.float64)


# ---------------------------------------------------------------- Open96
for PR in [p for p in ('S1', 'S0') if have(f'{p}_open96')]:
    ds = [np.load(P4 / f'{PR}_open96_{v}.npz') for v in V]
    figs = {kind: plt.subplots(2, 2, figsize=(10, 8.4)) for kind in ('site', 'detection')}
    th = None
    for r, (part, key, ik) in enumerate((('validation', 'val', 'va'), ('test', 'test', 'te'))):
        ps = stack(key, ds); y = Y96[ds[0][ik]]; mon = y != 95; ar = ps.mean(0)
        conf_ar = ar[:, :95].max(1)
        models = {'full 단일': (ps[0][:, :95].max(1), ps[0][:, :95].argmax(1)),
                  '1122 산술': (conf_ar, ar[:, :95].argmax(1)),
                  'v2 (1129)': (conf_ar, np.log(ps + EPS).mean(0)[:, :95].argmax(1))}
        if part == 'validation':   # 운영 지점 기준값: Validation 비감시에서 목표 FPR (q10과 같은 식)
            th = {n: float(np.sort(c[~mon])[::-1][int(round(OP_FPR[PR] * (~mon).sum()))]) for n, (c, _) in models.items()}
        site_c, det_c, ops = {}, {}, {}
        for name, (conf, site) in models.items():
            fpr, tpr, prec = site_curve(conf, site, y)
            auc_site = float(np.trapz(tpr, fpr)); ap_site = float(np.sum(np.diff(np.r_[0, tpr]) * prec))
            site_c[name] = (fpr, tpr, tpr, prec, auc_site, ap_site)
            f2, t2, _ = roc_curve(mon, conf); p2, r2, _ = precision_recall_curve(mon, conf)
            auc_det, ap_det = roc_auc_score(mon, conf), average_precision_score(mon, conf)
            det_c[name] = (f2, t2, r2, p2, auc_det, ap_det)
            ops[name] = op_point(conf, site, y, th[name])
            rows.append(dict(protocol=PR, task='open96', part=part, model=name, ROC_AUC_detection=auc_det, AP_detection=ap_det,
                             ROC_AUC_site=auc_site, AP_site=ap_site, max_TPR_site=float(tpr[-1]),
                             op_rule=f'Val FPR {OP_FPR[PR]:.0%} 기준값', op_threshold=th[name], op_FPR=ops[name][0], op_TPR_site=ops[name][1], op_Precision=ops[name][2]))
        (fs, axs), (fd, axd) = figs['site'], figs['detection']
        panel(axs[r, 0], axs[r, 1], site_c, f'{PR} Open96 {part} 사이트', ops)
        axs[r, 0].set_ylabel('TPR (site)'); axs[r, 1].set_xlabel('Recall = TPR (site)')
        panel(axd[r, 0], axd[r, 1], det_c, f'{PR} Open96 {part} 탐지')
        axd[r, 0].set_ylabel('TPR (감시 탐지)')
    for kind, (fig, _) in figs.items():
        fig.suptitle(f'{PR} Open96 — {"사이트까지 맞아야 정답 (성능표 TPR(site)·Precision 기준)" if kind == "site" else "감시/비감시 탐지만"}  ·  점 = Validation FPR {OP_FPR[PR]:.0%} 기준값', fontsize=10)
        fig.tight_layout(); fig.savefig(DST / f'{PR}_open96_{kind}_roc_pr.png', facecolor='white'); plt.close(fig)

# ---------------------------------------------------------------- S1 Binary
for _ in [0] if have('S1_binary') else []:
  ds = [np.load(P4 / f'S1_binary_{v}.npz') for v in V]
  fig, ax = plt.subplots(2, 2, figsize=(10, 8.4))
  for r, (part, key, ik) in enumerate((('validation', 'val', 'va'), ('test', 'test', 'te'))):
      ps = stack(key, ds); y = YB[ds[0][ik]]
      a, b = np.log(ps + EPS).mean(0), np.log(1 - ps + EPS).mean(0)
      models = {'full 단일': ps[0], '1122 산술': ps.mean(0), 'v2 (1129)': 1 / (1 + np.exp(b - a))}
      cur, ops = {}, {}
      for name, s in models.items():
          f, t, _ = roc_curve(y, s); p, rc, _ = precision_recall_curve(y, s); auc, ap = roc_auc_score(y, s), average_precision_score(y, s)
          cur[name] = (f, t, rc, p, auc, ap); pred = s >= .5; tp = (pred & (y == 1)).sum()
          ops[name] = (float(pred[y == 0].mean()), float(tp / (y == 1).sum()), float(tp / max(pred.sum(), 1)))
          rows.append(dict(protocol='S1', task='binary', part=part, model=name, ROC_AUC_detection=auc, AP_detection=ap,
                           op_rule='기준값 0.5', op_threshold=.5, op_FPR=ops[name][0], op_TPR=ops[name][1], op_Precision=ops[name][2]))
      panel(ax[r, 0], ax[r, 1], cur, f'S1 Binary {part}', ops); ax[r, 0].set_ylabel('TPR')
  fig.suptitle('S1 Binary — 감시(1) vs 비감시(0)  ·  점 = 기준값 0.5', fontsize=10)
  fig.tight_layout(); fig.savefig(DST / 'S1_binary_roc_pr.png', facecolor='white'); plt.close(fig)

d = pd.DataFrame(rows); d.to_csv(OUT / 'Q12_curves.csv', index=False)
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 30)
print(d.round(4).to_string(index=False)); print('\n그림:', *sorted(p.name for p in DST.glob('*.png')), sep='\n  ')
