"""C01 — 원본 캐시에서 B3 20D를 재계산해 제공된 feature_matrix.npz와 대조 (trace 정렬·정의 검증)

B3 정의 (프로포절 4.1 + Phase1 항등식에서 역추정)
- direction: v>0 → +1, v<=0 → -1 (조교 코드와 동일), time=abs(v)
- Basic: N, Npos, Nneg, pos_ratio
- Burst: 방향별 연속구간(run) count/mean/std/max/p90
- Timing: duration(=t_last-t_first), zero_iat_ratio, 0 초과 IAT mean/median/std/p90
raw_sha256(metadata) 계산 방식도 몇 가지 후보로 시험 → 일치 시 trace 동일성 확정
"""
import hashlib
import numpy as np, pandas as pd
from common import *


def load_raw():
    m = np.load(CACHE / 'raw_mon.npz'); u = np.load(CACHE / 'raw_unmon.npz')
    return m, u


def iter_traces(meta):
    m, u = load_raw()
    mv, mo = m['values'], m['offsets']; uv, uo = u['values'], u['offsets']
    url, rep = m['url_id'], m['repeat_id']
    pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(url, rep))}
    for tid, src, uid, rid in zip(meta.trace_id, meta.source, meta.url_id, meta.repeat_id):
        if src == 'mon':
            i = pos[(int(uid), int(rid))]; yield tid, mv[mo[i]:mo[i + 1]]
        else:
            i = int(tid.split(':')[1]); yield tid, uv[uo[i]:uo[i + 1]]


def runs(d):
    """d: +1/-1 배열 → (값, 길이) runs"""
    if len(d) == 0: return np.array([]), np.array([])
    ch = np.flatnonzero(np.diff(d) != 0) + 1
    starts = np.concatenate([[0], ch]); lens = np.diff(np.concatenate([starts, [len(d)]]))
    return d[starts], lens


def stats(a):
    if len(a) == 0: return [0, 0, 0, 0, 0]
    return [len(a), a.mean(), a.std(), a.max(), np.percentile(a, 90)]


def b3(v):
    d = np.where(v > 0, 1, -1); t = np.abs(v); N = len(v)
    npos = int((d > 0).sum()); nneg = N - npos
    rv, rl = runs(d)
    pr = stats(rl[rv > 0].astype(float)); nr = stats(rl[rv < 0].astype(float))
    iat = np.diff(t); piat = iat[iat > 0]
    dur = t[-1] - t[0] if N else 0.0
    zr = float((iat == 0).mean()) if len(iat) else 0.0
    ps = [piat.mean(), np.median(piat), piat.std(), np.percentile(piat, 90)] if len(piat) else [0, 0, 0, 0]
    return [N, npos, nneg, npos / N if N else 0] + pr + nr + [dur, zr] + ps


if __name__ == '__main__':
    XF, meta, splits = load_data()
    meta = meta.copy()
    if 'repeat_id' not in meta: raise SystemExit('repeat_id 없음')
    rows = []; sha_hits = {k: 0 for k in ('f64_signed', 'f64_list_repr', 'f32_signed')}
    for k, (tid, v) in enumerate(iter_traces(meta)):
        rows.append(b3(v))
        if k < 200:  # raw_sha256 방식 후보 시험
            ref = meta.raw_sha256.iloc[k]
            if hashlib.sha256(v.astype('<f8').tobytes()).hexdigest() == ref: sha_hits['f64_signed'] += 1
            if hashlib.sha256(repr(v.tolist()).encode()).hexdigest() == ref: sha_hits['f64_list_repr'] += 1
            if hashlib.sha256(v.astype('<f4').tobytes()).hexdigest() == ref: sha_hits['f32_signed'] += 1
    R = np.array(rows, float); X = XF.to_numpy()
    diff = np.abs(R - X); rel = diff / np.maximum(np.abs(X), 1e-9)
    rep = pd.DataFrame({'feature': XF.columns, 'max_abs_diff': diff.max(0), 'max_rel_diff': rel.max(0),
                        'rows_rel_gt_1e-6': (rel > 1e-6).sum(0)})
    print(rep.to_string())
    print('raw_sha256 hits (first 200 traces):', sha_hits)
    rep.to_csv(OUT / 'C01_b3_reextraction_check.csv', index=False)
    save_json({'sha_hits_first200': sha_hits, 'all_close_rtol1e-6': bool((rel <= 1e-6).all()),
               'n_rows': int(len(R))}, OUT / 'C01_b3_reextraction_summary.json')
