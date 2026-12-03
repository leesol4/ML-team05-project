"""P01 — S1 Closed95 개선 실험(H20~H22): 관점(view)별 LightGBM을 학습해 fold별 확률 저장. Test 미접근
- 설정은 노트북 C08_seq 그대로(lr .05, leaves 31, min_child 30, extra_trees), 반복 650 고정 학습 후 200/400/650 지점의 확률 저장
- view: full(347) / nosize(절대 크기 106개 제외) / prefix1000(정제 trace 앞 1,000패킷으로 같은 347개 계산)
- fold 0~2: Train 내부 URL 그룹 CV. fold 9: Train → Validation
사용: python p01_s1_views.py <view> <fold> <seed번호(0=기본 SEED)>   → results/P01/<view>_f<fold>_s<k>.npz (있으면 건너뜀)
      python p01_s1_views.py extract <P>  → cache/team_prefix_K50_P<P>.npz"""
import sys, os, time
from n02_team_repro import *
from n01_team_features import BLOCK_NAMES, clean, base20, seq_blocks, TMAX, RELMAX
PD = OUT / 'P01'; PD.mkdir(exist_ok=True); GRID = (200, 400, 650); S1 = splits['S1']; FOLD = cv_folds(meta, S1)
PARAMS = dict(n_estimators=650, learning_rate=.05, num_leaves=31, min_child_samples=30, extra_trees=True)
SIZE_COLS = ['N', 'Npos', 'Nneg', 'pos_run_count', 'neg_run_count', 'duration'] + [f'cumul_{i}' for i in range(100)]


def frame(z):
    b = pd.DataFrame(z['base'], columns=XF0.columns); return pd.concat([b, ratios11(b)] + [pd.DataFrame(z[k], columns=BLOCK_NAMES[k]) for k in ('cumul', 'burst', 'segment', 'kfp')], axis=1)


def view(name):
    if name in ('full', 'nosize'):
        X = frame(np.load(CACHE / 'clean_features.npz', allow_pickle=True)); return X.drop(columns=SIZE_COLS) if name == 'nosize' else X
    if name.startswith('prefix'): return frame(np.load(CACHE / f'team_prefix_K50_P{name[6:]}.npz'))
    if name.startswith('sl_'): return frame(np.load(CACHE / f'team_slice_K50_{name[3:]}.npz'))
    if name.startswith('cat_'): return pd.concat([view(v).add_prefix(v + '__') for v in name[4:].split('-')], axis=1)
    raise ValueError(name)


def rows(fold):
    if fold in (10, 11):   # Test 평가: 동결 파일이 있어야만 실행. 10 = Train → Test, 11 = Train+Validation → Test
        assert (CONF / 'frozen_s1_closed95_multiview.json').exists(), '구성 동결 전에는 Test를 열지 않음'
        return np.flatnonzero(((S1 == 'train') | ((S1 == 'validation') & (fold == 11))) & MON), np.flatnonzero((S1 == 'test') & MON)
    if fold == 9: return np.flatnonzero((S1 == 'train') & MON), np.flatnonzero((S1 == 'validation') & MON)
    return np.flatnonzero((S1 == 'train') & (FOLD != fold) & MON), np.flatnonzero((S1 == 'train') & (FOLD == fold) & MON)


if __name__ == '__main__':
    if sys.argv[1] == 'extract':
        from c01_verify_b3 import iter_traces
        P = int(sys.argv[2]); base, blocks = [], {k: [] for k in BLOCK_NAMES}
        for tid, s in iter_traces(meta):
            d, t = clean(np.where(s > 0, 1, -1).astype(np.int8), np.abs(s), 50, TMAX, RELMAX); d, t = d[:P], t[:P]
            base.append(base20(d, t))
            for k, v in seq_blocks(d, t).items(): blocks[k].append(v)
        save_npz(CACHE / f'team_prefix_K50_P{P}.npz', base=np.array(base, float), **{k: np.vstack(v) for k, v in blocks.items()}); print('extract done', P); sys.exit()
    if sys.argv[1] == 'slice':   # S<n>=끝 n패킷, T<s>=처음 s초, W<a>_<b>=a~b번째 패킷
        from c01_verify_b3 import iter_traces
        for spec in sys.argv[2:]:
            base, blocks = [], {k: [] for k in BLOCK_NAMES}
            for tid, s in iter_traces(meta):
                d, t = clean(np.where(s > 0, 1, -1).astype(np.int8), np.abs(s), 50, TMAX, RELMAX)
                if spec[0] == 'S': d, t = d[-int(spec[1:]):], t[-int(spec[1:]):]
                elif spec[0] == 'T': j = np.searchsorted(t, float(spec[1:]), side='right'); d, t = d[:j], t[:j]
                elif spec[0] == 'W': a, b_ = map(int, spec[1:].split('_')); d, t = d[a:b_], t[a:b_]
                if len(t): t = t - t[0]
                base.append(base20(d, t))
                for k, v in seq_blocks(d, t).items(): blocks[k].append(v)
            save_npz(CACHE / f'team_slice_K50_{spec}.npz', base=np.array(base, float), **{k: np.vstack(v) for k, v in blocks.items()}); print('slice done', spec, flush=True)
        sys.exit()
    name, fold, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); path = PD / f'{name}_f{fold}_s{k}.npz'
    if path.exists(): print('skip', path.name); sys.exit()
    X = view(name); tr, va = rows(fold); t0 = time.time()
    m = lgb.LGBMClassifier(**PARAMS, random_state=SEED + 1000 * k, n_jobs=int(os.environ.get('NJOBS', os.cpu_count())), verbosity=-1).fit(X.iloc[tr], Y96[tr])
    out = {f'p{g}': normalize(m.booster_.predict(X.iloc[va], num_iteration=g)).astype(np.float16) for g in GRID}
    save_npz(path, idx=va, **out)
    print(name, fold, k, {g: round(float((out[f'p{g}'].argmax(1) == Y96[va]).mean()), 4) for g in GRID}, f'{time.time() - t0:.0f}s', flush=True)
