"""공통 모듈 — 데이터 로드/검증, 피처 변환, 저FPR 지표, URL-group CV, LightGBM 학습 도구

원칙
- 원본 파일은 읽기만 함. split/label은 split_manifest.csv 그대로 사용
- Test 인덱스는 test_* 함수에서만 접근. 개발 단계 함수는 S1 train/validation만 사용
- threshold는 validation 점수로만 결정
"""
from __future__ import annotations
import hashlib, json, os, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

# ---------------------------------------------------------------- paths
# 1129_repro: 경로는 이 블록에서만 정한다. 원래 1122 코드는 claude_wf_research/와 02_Data_and_Features/가
# 나란히 있는 구조를 가정했지만, 여기서는 저장소 루트 기준 + 환경 변수로 바꿀 수 있게 했다 (계산 내용은 그대로).
#   WF_DATA    입력 데이터 폴더. 기본 <repo>/data
#              필수: feature_matrix.npz, trace_metadata.csv, split_manifest.csv
#              원본 trace: mon_standard.pkl + unmon_standard10.pkl  또는  raw_linked.npz
#              선택: clean_features.npz (팀 노트북이 만든 347 피처, full·nosize 관점)
#              1122 원래 구조(02_Data_and_Features/Precomputed_29k_B3/)를 가리켜도 된다
#   WF_CACHE   피처 캐시 (raw_*.npz, team_*_K50_*.npz, clean_features.npz). 기본 <repo>/cache
#   WF_RESULTS 학습 확률(P01, P04)과 분석 결과(Q*). 기본 <repo>/results
REPO = Path(__file__).resolve().parents[1]
RAW_DATA = Path(os.environ.get('WF_DATA', REPO / 'data')).expanduser().resolve()
DATA = RAW_DATA / 'Precomputed_29k_B3' if (RAW_DATA / 'Precomputed_29k_B3').is_dir() else RAW_DATA
CACHE = Path(os.environ.get('WF_CACHE', REPO / 'cache')).expanduser().resolve()
OUT = Path(os.environ.get('WF_RESULTS', REPO / 'results')).expanduser().resolve()
FIG = OUT / 'figures'; MODELS = OUT / 'models'; CONF = REPO / 'configs'
for p in (OUT, CACHE):
    p.mkdir(parents=True, exist_ok=True)


def korean_font():
    """그림용 한글 글꼴: 설치된 것 중 첫 번째 (Windows: Malgun Gothic, macOS: AppleGothic, Linux: Nanum/Noto)"""
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for n in ('Malgun Gothic', 'AppleGothic', 'Apple SD Gothic Neo', 'NanumGothic', 'Noto Sans CJK KR', 'Noto Sans KR'):
        if n in have: return n
    return 'DejaVu Sans'


def find_input(name):
    """입력 파일을 WF_DATA, Precomputed_29k_B3 하위 폴더 순서로 찾는다. 없으면 None"""
    for d in (RAW_DATA, DATA):
        if (d / name).exists(): return d / name
    return None

SEED = 20261022                 # 프로젝트 공통 seed (manifest seed와 동일)
CAPS = (0.01, 0.05, 0.08, 0.10) # 저FPR 운용점
N_JOBS = 4                      # LG 그램 8 logical core 중 절반만 사용


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- data
def load_data():
    """Phase1 노트북의 load_data와 동일한 무결성 검사 + S0/S1 split 배열 반환"""
    with np.load(DATA / 'feature_matrix.npz', allow_pickle=False) as z:
        X = z['X']; trace_id = z['trace_id'].astype(str); names = z['names'].astype(str).tolist()
    meta = pd.read_csv(DATA / 'trace_metadata.csv', dtype={'trace_id': str})
    man = pd.read_csv(DATA / 'split_manifest.csv', dtype={'trace_id': str})
    assert X.shape == (29000, 20) and np.isfinite(X).all()
    assert np.allclose(X[:, 0], X[:, 1] + X[:, 2])
    assert set(trace_id) == set(meta.trace_id) and meta.trace_id.is_unique
    meta = meta.set_index('trace_id').loc[trace_id].reset_index()
    assert meta.source.value_counts().to_dict() == {'mon': 19000, 'unmon': 10000}
    assert (meta.loc[meta.source == 'mon', 'label96'] == meta.loc[meta.source == 'mon', 'url_id'] // 10).all()
    assert (meta.loc[meta.source == 'unmon', 'label96'] == 95).all()
    splits = {}
    exp = {'S0': {'train': (13300, 7000), 'validation': (2850, 1500), 'test': (2850, 1500)},
           'S1': {'train': (11400, 6000), 'validation': (3800, 2000), 'test': (3800, 2000)}}
    src = meta.source.to_numpy()
    for pr in ('S0', 'S1'):
        m = man[man.protocol == pr]
        assert m.trace_id.is_unique and set(m.trace_id) == set(trace_id)
        sp = m.set_index('trace_id').loc[trace_id, 'split'].to_numpy()
        for part, (a, b) in exp[pr].items():
            assert ((src == 'mon') & (sp == part)).sum() == a and ((src == 'unmon') & (sp == part)).sum() == b
        if pr == 'S1':
            t = pd.DataFrame({'u': meta.url_id[src == 'mon'].to_numpy(), 's': sp[src == 'mon']})
            assert t.groupby('u').s.nunique().max() == 1, 'S1 URL leakage'
        splits[pr] = sp
    XF = pd.DataFrame(X, columns=names)
    return XF, meta, splits


def input_hashes():
    return {n: sha256(DATA / n) for n in ('feature_matrix.npz', 'trace_metadata.csv', 'split_manifest.csv')}


def env_info():
    import sklearn, lightgbm, scipy, matplotlib
    return {'python': platform.python_version(), 'platform': platform.platform(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'sklearn': sklearn.__version__, 'lightgbm': lightgbm.__version__,
            'scipy': scipy.__version__, 'matplotlib': matplotlib.__version__}


def cv_folds(meta, S1):
    """Phase1 노트북 셀 49와 동일한 URL-group 3-fold (S1 train 내부). 반환: 각 행의 fold (-1=train 외)"""
    rng = np.random.default_rng(SEED + 700); fold_of = {}
    train = meta[S1 == 'train']
    for label, d in train[train.source.eq('mon')].groupby('label96'):
        urls = rng.permutation(d.url_id.unique()); assert len(urls) == 6
        for j, url in enumerate(urls):
            for tid in d[d.url_id.eq(url)].trace_id:
                fold_of[tid] = j % 3
    for j, tid in enumerate(rng.permutation(train[train.source.eq('unmon')].trace_id.to_numpy())):
        fold_of[tid] = j % 3
    return meta.trace_id.map(fold_of).fillna(-1).astype(int).to_numpy()


# ---------------------------------------------------------------- features (B3 기반)
def ratios11(x: pd.DataFrame) -> pd.DataFrame:
    """Phase1 노트북 derived()와 동일한 11개 상대 피처 (반환: 새 11열만)"""
    def r(a, b): return a / b.replace(0, np.nan)
    o = pd.DataFrame(index=x.index)
    o['switch_rate'] = (x.pos_run_count + x.neg_run_count - 1) / (x.N - 1)
    for d, n in [('pos', 'Npos'), ('neg', 'Nneg')]:
        o[f'{d}_run_cv'] = r(x[f'{d}_run_std'], x[f'{d}_run_mean'])
        o[f'{d}_max_fraction'] = r(x[f'{d}_run_max'], x[n])
        o[f'{d}_p90_over_mean'] = r(x[f'{d}_run_p90'], x[f'{d}_run_mean'])
    o['iat_cv'] = r(x.positive_iat_std, x.positive_iat_mean)
    o['iat_tail_ratio'] = r(x.positive_iat_p90, x.positive_iat_median)
    o['packet_rate'] = r(x.N, x.duration)
    o['run_rate'] = r(x.pos_run_count + x.neg_run_count, x.duration)
    return o


# ---------------------------------------------------------------- metrics
def at_fpr(y, s, cap):
    """validation에서 FPR<=cap을 만족하는 최대 TPR 운용점 (threshold, tpr, fpr)"""
    f, t, thr = roc_curve(y, s, drop_intermediate=False)
    ok = np.flatnonzero(f <= cap + 1e-12)
    i = ok[np.argmax(t[ok])]
    return float(thr[i]), float(t[i]), float(f[i])


def lowfpr(y, s, prefix=''):
    y = np.asarray(y).astype(int); s = np.asarray(s, float)
    r = {'auc': roc_auc_score(y, s), 'ap': average_precision_score(y, s),
         'pauc10': roc_auc_score(y, s, max_fpr=0.10)}
    for c in CAPS:
        th, tp, fp = at_fpr(y, s, c)
        k = int(round(c * 100)); r[f'tpr{k}'] = tp; r[f'fpr{k}'] = fp; r[f'th{k}'] = th
    p = s >= 0.5
    tp_ = (p & (y == 1)).sum(); r['f1_05'] = 2 * tp_ / max(p.sum() + (y == 1).sum(), 1)
    r['tpr_05'] = p[y == 1].mean(); r['fpr_05'] = p[y == 0].mean()
    return {prefix + k: float(v) for k, v in r.items()}


def apply_threshold(y, s, th):
    y = np.asarray(y).astype(int); p = np.asarray(s) >= th
    tp = (p & (y == 1)).sum(); fp = (p & (y == 0)).sum()
    prec = tp / max(p.sum(), 1)
    return {'tpr': float(p[y == 1].mean()), 'fpr': float(p[y == 0].mean()), 'precision': float(prec),
            'f1': float(2 * tp / max(p.sum() + (y == 1).sum(), 1)), 'fp': int(fp), 'tp': int(tp)}


def cluster_bootstrap_delta(y, groups, sa, sb, caps=(0.05, 0.10), B=1000, seed=SEED + 11):
    """같은 평가셋에서 두 점수 sa, sb의 TPR@FPR 차이 (b-a) bootstrap.
    monitored는 URL 단위, unmonitored는 trace 단위로 재표집 (동일 URL 반복은 독립 아님)
    각 bootstrap 표본마다 threshold를 다시 정함 → '분리 능력' 차이의 불확실성"""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int); g = np.asarray(groups)
    pos_groups = [np.flatnonzero((y == 1) & (g == u)) for u in np.unique(g[y == 1])]
    neg_idx = np.flatnonzero(y == 0)
    out = {c: [] for c in caps}; out['auc'] = []
    for _ in range(B):
        pg = rng.integers(0, len(pos_groups), len(pos_groups))
        ii = np.concatenate([pos_groups[k] for k in pg] + [rng.choice(neg_idx, len(neg_idx))])
        yy = y[ii]
        for c in caps:
            out[c].append(at_fpr(yy, sb[ii], c)[1] - at_fpr(yy, sa[ii], c)[1])
        out['auc'].append(roc_auc_score(yy, sb[ii]) - roc_auc_score(yy, sa[ii]))
    return {str(k): (float(np.mean(v)), float(np.quantile(v, .025)), float(np.quantile(v, .975))) for k, v in out.items()}


def save_npz(path, compressed=True, **arrays):
    """임시 파일(<이름>.tmp)에 다 쓴 뒤 이름을 바꾼다. 중단돼도 반쯤 쓴 .npz가 남지 않으므로
    '파일이 있으면 건너뜀'으로 이어 돌리거나 여러 작업을 동시에 돌려도 안전하다. 저장되는 배열 값은 그대로"""
    path = Path(path); tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        (np.savez_compressed if compressed else np.savez)(f, **arrays)
    os.replace(tmp, path)


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding='utf-8')


# ---------------------------------------------------------------- plotting (dataviz reference palette, fixed order)
PAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e6e5e0', '#fcfcfb'


def style(ax, title, ylabel=None, xlabel=None):
    ax.set_title(title, loc='left', fontsize=10.5, color=INK)
    if ylabel: ax.set_ylabel(ylabel, color=INK2)
    if xlabel: ax.set_xlabel(xlabel, color=INK2)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_color('#c3c2b7')
    ax.tick_params(colors=INK2, labelsize=8.5); ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.set_facecolor(SURF)
