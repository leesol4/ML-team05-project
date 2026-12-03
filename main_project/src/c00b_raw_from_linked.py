"""C00b — 원본 PKL 대신 2라운드 노트북의 raw_linked.npz(메타데이터 순서, SHA-256 검증 완료)로 raw 캐시를 만든다.
c00_cache_raw.py와 같은 형식(cache/raw_mon.npz, cache/raw_unmon.npz)을 출력한다.
(1122의 setup_local_raw_cache.py를 경로만 common.py 기준으로 바꿔 옮김)
사용: python c00b_raw_from_linked.py   (WF_DATA에 raw_linked.npz, feature_matrix.npz, trace_metadata.csv 필요)"""
import numpy as np, pandas as pd
from common import CACHE, DATA, find_input, save_npz

src = find_input('raw_linked.npz'); assert src is not None, 'WF_DATA에 raw_linked.npz가 없습니다'
z = np.load(src); flat, off = z['flat'], z['off']
with np.load(DATA / 'feature_matrix.npz') as f: tid = f['trace_id'].astype(str)
meta = pd.read_csv(DATA / 'trace_metadata.csv', dtype={'trace_id': str}).set_index('trace_id').loc[tid].reset_index()


def pack(rows):
    tr = [flat[off[i]:off[i + 1]] for i in rows]; lens = np.array([len(t) for t in tr])
    return np.concatenate(tr), np.r_[0, np.cumsum(lens)]


mon = meta.index[meta.source == 'mon'].to_numpy(); mon = mon[np.lexsort((meta.repeat_id[mon], meta.url_id[mon]))]
v, o = pack(mon); save_npz(CACHE / 'raw_mon.npz', compressed=False, values=v, offsets=o, url_id=meta.url_id[mon].to_numpy(), repeat_id=meta.repeat_id[mon].to_numpy())
un = meta.index[meta.source == 'unmon'].to_numpy(); num = np.array([int(t.split(':')[1]) for t in meta.trace_id[un]])
un = un[np.argsort(num)]; assert (np.sort(num) == np.arange(len(un))).all()
v, o = pack(un); save_npz(CACHE / 'raw_unmon.npz', compressed=False, values=v, offsets=o)
print('raw caches written', len(mon), len(un))
