"""N01 — 팀 최신 노트북(WF_Round2_Reproduction_Colab.ipynb) 셀 10·15의 정제·피처 함수를 그대로 옮김. 라벨·split 미사용
- clean / base20 / seq_blocks / BLOCK_NAMES는 노트북 코드와 같은 식 (변수명만 유지)
- 정제: 원래 시각 55.5초 이내 → 앞 K패킷 제거 → 시각 0부터 → 50초까지 (노트북 DROP=50, TMAX=55.5, RELMAX=50.0)
출력: cache/team_clean_K{K}.npz (base 20 + cumul 150 + burst 68 + segment 40 + kfp 58)"""
import sys
import numpy as np, pandas as pd
from common import *
from c01_verify_b3 import iter_traces
TMAX, RELMAX = 55.5, 50.0


def clean(d, t, drop_prefix=0, max_time=None, rel_max=None):
    if max_time is not None:
        k = np.searchsorted(t, max_time, side='right'); d, t = d[:k], t[:k]
    d, t = d[drop_prefix:], t[drop_prefix:]
    if len(t): t = t - t[0]
    if rel_max is not None:
        k = np.searchsorted(t, rel_max, side='right'); d, t = d[:k], t[:k]
    return d, t


def _runs(d):
    if len(d) == 0: return np.array([], dtype=int), np.array([], dtype=np.int8)
    b = np.flatnonzero(np.diff(d)) + 1; starts = np.r_[0, b]
    return np.diff(np.r_[starts, len(d)]), d[starts]


def _stats(v):
    return [0.] * 5 if len(v) == 0 else [float(len(v)), float(v.mean()), float(v.std()), float(v.max()), float(np.percentile(v, 90))]


def base20(d, t):
    n = len(d); npos = int((d > 0).sum()); lens, sign = _runs(d)
    iat = np.diff(t); piat = iat[iat > 0]
    pi = [float(piat.mean()), float(np.median(piat)), float(piat.std()), float(np.percentile(piat, 90))] if len(piat) else [0.] * 4
    return [n, npos, n - npos, npos / max(n, 1), *_stats(lens[sign > 0]), *_stats(lens[sign < 0]),
            float(t[-1] - t[0]) if n else 0., float((iat == 0).mean()) if len(iat) else 0., *pi]


def interp_curve(y, k):
    if len(y) == 0: return np.zeros(k)
    return np.interp(np.linspace(0, len(y) - 1, k), np.arange(len(y)), y)


def seq_blocks(d, t, n_cumul=100, n_bursts=50, n_seg=20, chunk=20):
    n = len(d); out = {}
    c = np.cumsum(d)
    out['cumul'] = np.r_[interp_curve(c, n_cumul), interp_curve(c / max(n, 1), n_cumul // 2)]
    lens, sign = _runs(d)
    seq = np.zeros(n_bursts); m = min(n_bursts, len(lens)); seq[:m] = (lens * sign)[:m]
    edges = [1, 2, 3, 5, 9, 17, 33, 65, 129, 1e9]
    hp = np.histogram(lens[sign > 0], edges)[0]; hn = np.histogram(lens[sign < 0], edges)[0]
    out['burst'] = np.r_[seq, hp / max(hp.sum(), 1), hn / max(hn.sum(), 1)]
    seg = np.array_split(d, n_seg) if n >= n_seg else [d] + [np.array([])] * (n_seg - 1)
    pos_ratio = [float((s > 0).mean()) if len(s) else 0. for s in seg]
    tb = np.histogram(t, bins=np.linspace(0, max(t[-1], 1e-9), n_seg + 1))[0] / max(n, 1) if n else np.zeros(n_seg)
    out['segment'] = np.r_[pos_ratio, tb]
    k = n // chunk
    conc = (d[:k * chunk].reshape(k, chunk) > 0).sum(1) if k else np.array([0])
    first = np.zeros(30); mm = min(30, len(conc)); first[:mm] = conc[:mm]
    out['kfp'] = np.r_[first, conc.mean(), conc.std(), conc.max(), np.median(conc), interp_curve(conc.astype(float), 20),
                       (d[:30] > 0).sum(), (d[-30:] > 0).sum(), (d[:30] < 0).sum(), (d[-30:] < 0).sum()]
    return out


BLOCK_NAMES = {
    'cumul': [f'cumul_{i}' for i in range(100)] + [f'cumuln_{i}' for i in range(50)],
    'burst': [f'burst_{i}' for i in range(50)] + [f'bhist_pos_{i}' for i in range(9)] + [f'bhist_neg_{i}' for i in range(9)],
    'segment': [f'seg_pos_{i}' for i in range(20)] + [f'seg_time_{i}' for i in range(20)],
    'kfp': [f'kfp_first_{i}' for i in range(30)] + ['kfp_mean', 'kfp_std', 'kfp_max', 'kfp_median'] +
           [f'kfp_curve_{i}' for i in range(20)] + ['out_first30', 'out_last30', 'in_first30', 'in_last30']}

if __name__ == '__main__':
    XF, meta, splits = load_data(); y = meta.label_binary.to_numpy()
    for K in [int(a) for a in sys.argv[1:]] or [50]:
        base, blocks = [], {k: [] for k in BLOCK_NAMES}
        for tid, s in iter_traces(meta):
            d, t = clean(np.where(s > 0, 1, -1).astype(np.int8), np.abs(s), K, TMAX, RELMAX)
            base.append(base20(d, t))
            for k, v in seq_blocks(d, t).items(): blocks[k].append(v)
        base = np.array(base, float)
        save_npz(CACHE / f'team_clean_K{K}.npz', base=base, b3_names=np.array(XF.columns).astype(str), trace_id=meta.trace_id.to_numpy().astype(str),
                            **{k: np.vstack(v) for k, v in blocks.items()}, **{k + '_names': np.array(n) for k, n in BLOCK_NAMES.items()})
        print(f'K={K}: 정제 후 최대 길이 mon {base[y == 1, 14].max():.2f} unmon {base[y == 0, 14].max():.2f} | 빈 trace {(base[:, 0] == 0).sum()}', flush=True)
