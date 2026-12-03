"""Q00 — Train / Validation / Test 분할 검증 (학습 없음, 데이터만 읽음)

확인 항목
 1. 프로토콜(S0, S1)별 분할 크기: 감시(mon) / 비감시(unmon) 개수가 설계값과 같은가
 2. 분할 간 trace 중복이 없는가, 모든 trace가 정확히 한 분할에 속하는가
 3. S1: 같은 URL이 두 분할에 걸치지 않는가 (URL 단위 분할 → 처음 보는 URL 평가)
    S0: 반대로 URL이 분할에 걸쳐 있는가 (같은 URL의 반복 측정을 나눈 분할)
 4. 각 분할에 95개 사이트가 모두 있는가, 사이트별 개수가 균등한가
 5. CV(fold 0~2, S1 Train 내부): 모든 Train 행이 fold 하나에 속하고, fold 간 URL이 겹치지 않으며,
    Validation·Test 행이 fold에 섞이지 않는가
 6. 저장된 확률 파일(P01, P04)이 있으면, 그 파일의 평가 행 인덱스가 의도한 분할과 정확히 같은가
    (fold 9 = Validation, 10·11 = Test, P04 va/te)
사용: python q00_split_check.py   → results/Q00_split_check.json (실패 항목이 있으면 종료 코드 1)"""
import json, sys
import numpy as np, pandas as pd
from common import OUT, CONF, load_data, cv_folds, save_json

XF, meta, splits = load_data()          # load_data 자체도 개수·URL 누수를 assert로 검사한다
src = meta.source.to_numpy(); MON = src == 'mon'; url = meta.url_id.to_numpy(); y96 = meta.label96.to_numpy(int)
R = {'checks': [], 'tables': {}}


def check(name, ok, detail=''):
    R['checks'].append({'check': name, 'ok': bool(ok), 'detail': detail})
    print(f"[{'OK ' if ok else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''), flush=True)


PARTS = ('train', 'validation', 'test')
EXP = {'S0': {'train': (13300, 7000), 'validation': (2850, 1500), 'test': (2850, 1500)},
       'S1': {'train': (11400, 6000), 'validation': (3800, 2000), 'test': (3800, 2000)}}
for PR in ('S0', 'S1'):
    sp = splits[PR]; tab = {}
    for p in PARTS:
        m = sp == p; tab[p] = {'mon': int((m & MON).sum()), 'unmon': int((m & ~MON).sum()), 'urls': int(len(np.unique(url[m & MON]))),
                               'sites': int(len(np.unique(y96[m & MON]))), 'per_site_min': int(np.bincount(y96[m & MON], minlength=95).min()),
                               'per_site_max': int(np.bincount(y96[m & MON], minlength=95).max())}
        check(f'{PR} {p} 크기 mon/unmon = {EXP[PR][p]}', (tab[p]['mon'], tab[p]['unmon']) == EXP[PR][p], f"{tab[p]['mon']}/{tab[p]['unmon']}")
        check(f'{PR} {p} 95개 사이트 모두 포함, 사이트별 개수 균등', tab[p]['sites'] == 95 and tab[p]['per_site_min'] == tab[p]['per_site_max'],
              f"사이트 {tab[p]['sites']}, 사이트별 {tab[p]['per_site_min']}~{tab[p]['per_site_max']}")
    R['tables'][PR] = tab
    check(f'{PR} 모든 trace가 정확히 한 분할에 속함', set(np.unique(sp)) == set(PARTS) and len(sp) == 29000, f'{dict(zip(*np.unique(sp, return_counts=True)))}')
    tid = meta.trace_id.to_numpy()
    for a in PARTS:
        for b in PARTS:
            if a < b: check(f'{PR} {a}∩{b} trace 중복 없음', not (set(tid[sp == a]) & set(tid[sp == b])))
    # URL 단위 겹침
    ov = {f'{a}∩{b}': len(set(url[(sp == a) & MON]) & set(url[(sp == b) & MON])) for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test'))}
    if PR == 'S1':
        check('S1 분할 간 URL 겹침 없음 (URL 단위 분할)', all(v == 0 for v in ov.values()), str(ov))
    else:
        check('S0는 URL이 분할에 걸침 (반복 측정 단위 분할, 설계대로)', all(v > 0 for v in ov.values()), str(ov))

# ---- CV fold (S1 Train 내부)
S1 = splits['S1']; F = cv_folds(meta, S1)
check('CV: S1 Train 행은 모두 fold 0~2 중 하나', set(np.unique(F[S1 == 'train'])) == {0, 1, 2})
check('CV: Validation·Test 행은 fold에 없음', (F[S1 != 'train'] == -1).all())
fu = {f: set(url[(F == f) & MON]) for f in (0, 1, 2)}
check('CV: fold 간 URL 겹침 없음', not (fu[0] & fu[1] or fu[0] & fu[2] or fu[1] & fu[2]), f'fold별 URL 수 {[len(fu[f]) for f in (0, 1, 2)]}')
check('CV: fold별 사이트 95개 모두 포함', all(len(np.unique(y96[(F == f) & MON])) == 95 for f in (0, 1, 2)))
R['tables']['cv_folds'] = {int(f): {'mon': int(((F == f) & MON).sum()), 'unmon': int(((F == f) & ~MON).sum())} for f in (0, 1, 2)}

# ---- 학습 코드가 실제로 쓰는 학습/평가 행 (p01.rows, p04와 같은 식)
from p01_s1_views import rows as p01_rows
TR_OK = {0: 'train', 1: 'train', 2: 'train', 9: 'train', 10: 'train', 11: 'train+validation'}
for fold in (0, 1, 2, 9, 10, 11):
    tr, va = p01_rows(fold); tr_parts = set(np.unique(S1[tr])); va_parts = set(np.unique(S1[va]))
    want_va = {9: {'validation'}, 10: {'test'}, 11: {'test'}}.get(fold, {'train'})
    check(f'P01 fold {fold}: 학습={TR_OK[fold]}, 평가={"/".join(sorted(want_va))}, 학습∩평가 없음, 감시 trace만',
          not (set(tr) & set(va)) and va_parts == want_va and tr_parts == set(TR_OK[fold].split('+')) and MON[tr].all() and MON[va].all(),
          f'학습 {len(tr)}행 {sorted(tr_parts)}, 평가 {len(va)}행 {sorted(va_parts)}')
for PR in ('S0', 'S1'):
    sp = splits[PR]
    for task in ('closed95', 'open96', 'binary'):   # p04_multiview_transfer.py와 같은 식
        ok = MON if task == 'closed95' else np.ones(len(meta), bool); tr, va, te = (np.flatnonzero((sp == p) & ok) for p in PARTS)
        check(f'P04 {PR} {task}: 학습 Train만, Validation·Test와 겹침 없음' + (' (Open/Binary는 비감시 포함)' if task != 'closed95' else ' (감시만)'),
              not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te)) and ((~MON[te]).any() != (task == 'closed95')),
              f'{len(tr)}/{len(va)}/{len(te)}')

# ---- 저장된 확률 파일의 평가 행
exp_rows = {9: np.flatnonzero((S1 == 'validation') & MON), 10: np.flatnonzero((S1 == 'test') & MON), 11: np.flatnonzero((S1 == 'test') & MON)}
exp_rows.update({f: np.flatnonzero((S1 == 'train') & (F == f) & MON) for f in (0, 1, 2)})
n_files = 0
for f in sorted((OUT / 'P01').glob('*_f*_s0.npz')) if (OUT / 'P01').exists() else []:
    fold = int(f.stem.split('_f')[-1].split('_')[0])
    if fold in exp_rows:
        n_files += 1; idx = np.load(f)['idx']
        if not np.array_equal(idx, exp_rows[fold]): check(f'P01 {f.name} 평가 행 = fold {fold} 분할', False)
for f in sorted((OUT / 'P04').glob('*.npz')) if (OUT / 'P04').exists() else []:
    PR, task = f.stem.split('_')[:2]; sp = splits[PR]; ok = MON if task == 'closed95' else np.ones(len(meta), bool); z = np.load(f); n_files += 1
    if not (np.array_equal(z['va'], np.flatnonzero((sp == 'validation') & ok)) and np.array_equal(z['te'], np.flatnonzero((sp == 'test') & ok))):
        check(f'P04 {f.name} va/te = {PR} Validation/Test', False)
check(f'저장된 확률 파일 {n_files}개의 평가 행이 의도한 분할과 일치', not any(not c['ok'] and c['check'].startswith(('P01', 'P04')) for c in R['checks']))

R['all_ok'] = all(c['ok'] for c in R['checks'])
print('\n분할 표:'); print(pd.concat({k: pd.DataFrame(v).T for k, v in R['tables'].items() if k != 'cv_folds'}).to_string())
print('CV fold:', R['tables']['cv_folds'])
save_json(R, OUT / 'Q00_split_check.json'); print('\nALL OK' if R['all_ok'] else '\n실패 항목 있음', '→', OUT / 'Q00_split_check.json')
sys.exit(0 if R['all_ok'] else 1)
