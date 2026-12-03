"""Q08 — 기하 평균이 산술 평균보다 나은 이유 진단 (S1 Closed95, CV fold 0~2 합산). 학습 없음, Test 미접근
1) 관점별 확신도: 예측 확률 최대값의 평균, 정답일 때/오답일 때
2) 두 규칙의 판정이 갈리는 표본: 산술 평균이 고른 클래스를 '거의 0'(< 0.01)으로 본 관점 수, 그 클래스를 1등으로 민 관점 수
3) 산술 평균 1등 클래스에 대한 관점별 기여 집중도(최대 기여 관점의 비중)
사용: python q08_why_geo.py  → results/Q08_why_geo.json
"""
import sys, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, CONF
from n02_team_repro import Y96

V = json.load(open(CONF / 'frozen_s1_closed95_multiview.json', encoding='utf-8'))['views']
PS, Y = [], []
for f in (0, 1, 2):
    ds = [np.load(OUT / 'P01' / f'{v}_f{f}_s0.npz') for v in V]
    PS.append(np.stack([d['p650'] for d in ds]).astype(np.float64)); Y.append(Y96[ds[0]['idx']])
ps = np.concatenate(PS, axis=1); y = np.concatenate(Y); n = len(y); r = np.arange(n)
ar = ps.mean(0); lg = np.log(ps + 1e-6).mean(0); a = ar.argmax(1); g = lg.argmax(1)
out = {'n': int(n), 'acc_arith': float((a == y).mean()), 'acc_geo': float((g == y).mean())}

print('── 1) 관점별 확신도 ──')
out['views'] = {}
for i, v in enumerate(V):
    top = ps[i].argmax(1); conf = ps[i].max(1); ok = top == y
    out['views'][v] = dict(acc=float(ok.mean()), conf_right=float(conf[ok].mean()), conf_wrong=float(conf[~ok].mean()),
                           wrong_conf_ge_0_5=float((conf[~ok] >= .5).mean()))
    print(f'{v:15s} acc={ok.mean():.3f}  확신도(정답)={conf[ok].mean():.3f}  확신도(오답)={conf[~ok].mean():.3f}  오답 중 확신 0.5 이상={(conf[~ok] >= .5).mean():.3f}')

print('\n── 2) 두 규칙의 판정이 갈리는 표본 ──')
diff = a != g; gw = diff & (g == y); aw = diff & (a == y)
out.update(n_diff=int(diff.sum()), geo_only_right=int(gw.sum()), arith_only_right=int(aw.sum()), both_wrong=int((diff & (g != y) & (a != y)).sum()))
print(f'판정이 다른 표본 {diff.sum()}개: 기하만 정답 {gw.sum()}, 산술만 정답 {aw.sum()}, 둘 다 오답 {out["both_wrong"]}')


def veto(mask, cls):   # cls를 0.01 미만으로 본 관점 수 / 1등으로 민 관점 수 / 최대 기여 관점 비중
    pc = ps[:, r[mask], cls[mask]]
    return float((pc < .01).sum(0).mean()), float((ps[:, mask].argmax(2) == cls[mask]).sum(0).mean()), float((pc.max(0) / pc.sum(0)).mean())


for name, mask, cls in (('기하만 정답: 산술이 고른 (오답) 클래스', gw, a), ('기하만 정답: 기하가 고른 (정답) 클래스', gw, g),
                        ('산술만 정답: 산술이 고른 (정답) 클래스', aw, a), ('산술만 정답: 기하가 고른 (오답) 클래스', aw, g)):
    z, t, c = veto(mask, cls); out[name] = dict(views_below_0_01=z, views_top1=t, max_view_share=c)
    print(f'{name}:  0.01 미만으로 본 관점 {z:.2f}개 / 1등으로 민 관점 {t:.2f}개 / 최대 기여 관점 비중 {c:.2f}')

print('\n── 3) 산술 평균 1등 클래스의 기여 집중도 (전체) ──')
pc = ps[:, r, a]; share = pc.max(0) / pc.sum(0)
for name, m in (('산술 정답', a == y), ('산술 오답', a != y)):
    out[f'share_{name}'] = float(share[m].mean()); print(f'{name}: 최대 기여 관점 비중 평균 {share[m].mean():.3f}  (10개가 고르면 0.10)')
json.dump(out, open(OUT / 'Q08_why_geo.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
