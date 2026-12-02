"""Original N01 feature functions, with the old data entry point removed."""

import numpy as np
import pandas as pd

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



def ratios11(x: pd.DataFrame) -> pd.DataFrame:
    """Return the 11 ratio features derived from the B3 summaries."""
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
