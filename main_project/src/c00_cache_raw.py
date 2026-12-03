"""C00 — 원본 PKL을 메모리 절약형 numpy 캐시로 변환 (원본 파일은 읽기만 함)

- 원본 PKL은 Python float 리스트 → 그대로 로드 시 약 2.5GB+ (LG 그램 RAM 8GB 고려)
- pure-Python Unpickler의 APPENDS를 가로채 float를 array('d')에 바로 저장 → 값당 8B
- 출력: cache/raw_mon.npz, cache/raw_unmon.npz  (values: signed timestamp float64, offsets)
- 값의 의미: abs(v)=timestamp, sign=direction (v>0 → +, v<=0 → -) — 패킷 크기 정보 없음
"""
import pickle, sys, time
from array import array
from pathlib import Path
import numpy as np

from common import CACHE, find_input, save_npz   # 1129_repro: 경로는 common.py에서 (WF_DATA, WF_CACHE)


class Trace(list):
    """EMPTY_LIST 대체: float 묶음은 chunks(array('d'))에 저장"""
    __slots__ = ('chunks',)

    def __init__(self):
        super().__init__()
        self.chunks = None


class CompactUnpickler(pickle._Unpickler):
    dispatch = dict(pickle._Unpickler.dispatch)

    def load_empty_list(self):
        self.append(Trace())
    dispatch[pickle.EMPTY_LIST[0]] = load_empty_list

    def load_appends(self):
        items = self.pop_mark()
        obj = self.stack[-1]
        if items and type(items[0]) is float and isinstance(obj, Trace):
            if obj.chunks is None:
                obj.chunks = []
            obj.chunks.append(array('d', items))
        else:
            obj.extend(items)
    dispatch[pickle.APPENDS[0]] = load_appends

    def load_append(self):
        value = self.stack.pop()
        obj = self.stack[-1]
        if type(value) is float and isinstance(obj, Trace):
            if obj.chunks is None:
                obj.chunks = []
            obj.chunks.append(array('d', [value]))
        else:
            obj.append(value)
    dispatch[pickle.APPEND[0]] = load_append


def to_np(tr):
    if isinstance(tr, Trace) and tr.chunks is not None:
        assert len(tr) == 0
        return np.frombuffer(b''.join(c.tobytes() for c in tr.chunks), dtype=np.float64)
    return np.asarray(list(tr), dtype=np.float64)


def pack(traces):
    lens = np.array([len(t) for t in traces], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lens)])
    values = np.concatenate(traces) if len(traces) else np.zeros(0)
    return values, offsets


def main():
    t0 = time.time()
    src = find_input('mon_standard.pkl')
    with open(src, 'rb') as f:
        data = CompactUnpickler(f).load()
    print('mon loaded', type(data).__name__, len(data), f'{time.time()-t0:.0f}s', flush=True)
    keys = sorted(data.keys()) if isinstance(data, dict) else list(range(len(data)))
    assert keys == list(range(950)), keys[:5]
    traces, url, rep = [], [], []
    for k in keys:
        for j, tr in enumerate(data[k]):
            traces.append(to_np(tr)); url.append(k); rep.append(j)
        data[k] = None
    del data
    v, o = pack(traces)
    save_npz(CACHE / 'raw_mon.npz', compressed=False, values=v, offsets=o, url_id=np.array(url), repeat_id=np.array(rep))
    print('mon saved', len(traces), v.shape, f'{time.time()-t0:.0f}s', flush=True)
    del traces, v, o

    src = find_input('unmon_standard10.pkl')
    with open(src, 'rb') as f:
        data = CompactUnpickler(f).load()
    print('unmon loaded', type(data).__name__, len(data), f'{time.time()-t0:.0f}s', flush=True)
    seq = [data[k] for k in sorted(data.keys())] if isinstance(data, dict) else data
    traces = [to_np(tr) for tr in seq]
    del data, seq
    v, o = pack(traces)
    save_npz(CACHE / 'raw_unmon.npz', compressed=False, values=v, offsets=o)
    print('unmon saved', len(traces), v.shape, f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
