"""Q11 — docs/01_결합규칙_기하평균.md의 1절(관점 하나씩 빼기)·5절(결합 규칙 비교, 하한값 민감도) 표를 다시 계산. 학습 없음, Test 미접근
원래 1129 작업에서는 이 표들을 대화형으로 계산해 스크립트가 남지 않았다. 문서에 적힌 정의대로 다시 작성한 코드다.
  - 관점 빼기, 제곱근 평균, 제곱 평균, 기하 평균 하한값: 정의가 문서에 명확 → 문서 수치와 같아야 한다
  - 확신도 가중 평균(관점별 확률 최대값을 가중치로), 순위 평균(관점별 클래스 순위의 평균): 정의를 재구성 → 문서 수치와 조금 다를 수 있다
  - LR 메타-러너는 q03_meta_learner.py
입력: results/P01/<view>_f{0,1,2,9}_s0.npz (p650)
사용: python q11_rules_ablation.py   → results/Q11_rules_ablation.csv"""
import json
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import f1_score
from common import OUT, CONF
from n02_team_repro import Y96

V = json.load(open(CONF / 'frozen_s1_closed95_multiview.json', encoding='utf-8'))['views']
FOLDS = (0, 1, 2, 9)
P = {}
for f in FOLDS:
    ds = [np.load(OUT / 'P01' / f'{v}_f{f}_s0.npz') for v in V]
    assert all(np.array_equal(d['idx'], ds[0]['idx']) for d in ds)
    P[f] = (np.stack([d['p650'] for d in ds]).astype(np.float64), Y96[ds[0]['idx']])


def geo(eps): return lambda ps: np.log(ps + eps).mean(0)


RULES = {'산술 평균 (1122)': lambda ps: ps.mean(0),
         '기하 평균 (v2, 1e-6)': geo(1e-6),
         '제곱근 평균': lambda ps: np.sqrt(ps).mean(0),
         '제곱 평균': lambda ps: (ps ** 2).mean(0),
         '확신도 가중 평균 (재구성)': lambda ps: (ps * ps.max(2, keepdims=True)).sum(0) / ps.max(2, keepdims=True).sum(0),
         '순위 평균 (재구성)': lambda ps: np.stack([rankdata(p, axis=1) for p in ps]).mean(0)}
for e in (1e-8, 1e-4, 1e-2): RULES[f'기하 평균 하한 {e:g}'] = geo(e)
ARITH = RULES['산술 평균 (1122)']
SETS = {f'{v} 제외 (산술)': [i for i, w in enumerate(V) if w != v] for v in V}
SETS['full, nosize 제외 (산술)'] = [i for i, w in enumerate(V) if w not in ('full', 'nosize')]

# 문서(docs/01_결합규칙_기하평균.md) 값: (CV, Validation)
DOC = {'산술 평균 (1122)': (.6433, .7137), '기하 평균 (v2, 1e-6)': (.6541, .7166), '제곱근 평균': (.6518, .7195), '제곱 평균': (.6360, .7076),
       '확신도 가중 평균 (재구성)': (.6438, .7124), '순위 평균 (재구성)': (.5814, .6605), '기하 평균 하한 1e-08': (.6547, .7166),
       '기하 평균 하한 0.0001': (.6493, .7155), '기하 평균 하한 0.01': (.6441, .7158),
       'full 제외 (산술)': (.6504, .7126), 'nosize 제외 (산술)': (.6471, .7113), 'prefix300 제외 (산술)': (.6362, .7071),
       'prefix1000 제외 (산술)': (.6364, .7053), 'prefix3000 제외 (산술)': (.6391, .7068), 'sl_S1000 제외 (산술)': (.6374, .7082),
       'sl_W1000_3000 제외 (산술)': (.6396, .7121), 'sl_S3000 제외 (산술)': (.6448, .7134), 'sl_S300 제외 (산술)': (.6351, .7063),
       'sl_S100 제외 (산술)': (.6339, .7071), 'full, nosize 제외 (산술)': (.6439, .7053)}

rows = []
items = [(n, r, list(range(len(V)))) for n, r in RULES.items()] + [(n, ARITH, s) for n, s in SETS.items()]
for name, rule, sel in items:
    r = {'name': name}
    for f in FOLDS:
        ps, y = P[f]; pr = rule(ps[sel]).argmax(1)
        r[f'fold{f}' if f < 9 else 'val_acc'] = float((pr == y).mean())
        if f == 9: r['val_macro_f1'] = float(f1_score(y, pr, average='macro'))
    r['cv_acc'] = float(np.mean([r[f'fold{f}'] for f in (0, 1, 2)]))
    if name in DOC: r['doc_cv'], r['doc_val'] = DOC[name]; r['diff_cv_pp'] = 100 * (r['cv_acc'] - r['doc_cv']); r['diff_val_pp'] = 100 * (r['val_acc'] - r['doc_val'])
    rows.append(r)
d = pd.DataFrame(rows)[['name', 'cv_acc', 'fold0', 'fold1', 'fold2', 'val_acc', 'val_macro_f1', 'doc_cv', 'doc_val', 'diff_cv_pp', 'diff_val_pp']]
d.to_csv(OUT / 'Q11_rules_ablation.csv', index=False)
pd.set_option('display.width', 220); print(d.round(4).to_string(index=False))
