"""N02 — 팀 최신 노트북의 baseline·2라운드 모델을 S1(재현)과 S0(비교)에서 실행. 노트북 셀 17·19·21의 절차 그대로
- baseline: 원본 20피처, 고정 반복(Closed·Binary 140, Open96 180)
- 2라운드: 정제 347피처. S1은 노트북의 동결 반복 횟수(Binary 505 / Closed95 651 / Open96 904)로 Train만 학습 → Validation·Test 예측
           S0은 동결 값이 없음 → 같은 절차(S0 Validation primary 기준 early stopping, patience 100)로 반복 횟수를 정한 뒤 그 횟수까지의 트리로 예측
           (같은 seed에서 그 횟수로 다시 학습한 것과 같은 모델). 반복 횟수 결정에 Test는 쓰지 않음
- Test는 설정이 모두 고정된 뒤 1회 예측. 기존 Test는 여러 번 본 split이므로 독립 검증이 아님
- n_jobs: 노트북은 로컬 14코어, 여기서는 4 → extra_trees 모델은 소수 셋째 자리에서 다를 수 있음(노트북에 명시된 현상)
사용: python n02_team_repro.py S1 S0  → results/N02_team_repro_<S>.csv, N02_pred_<S>.npz"""
import sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, roc_curve
from common import *

XF0, meta, splits = load_data(); MON = meta.source.eq('mon').to_numpy()
Y96 = meta.label96.to_numpy(int); YB = meta.label_binary.to_numpy(int); labels = lambda task: YB if task == 'binary' else Y96


def team_X(K=50):
    z = np.load(CACHE / f'team_clean_K{K}.npz'); assert (z['trace_id'] == meta.trace_id.to_numpy().astype(str)).all()
    b = pd.DataFrame(z['base'], columns=z['b3_names'])
    return pd.concat([b, ratios11(b)] + [pd.DataFrame(z[k], columns=z[k + '_names']) for k in ('cumul', 'burst', 'segment', 'kfp')], axis=1)


def normalize(p): return p if p.ndim == 1 else p / np.maximum(p.sum(axis=1, keepdims=True), 1e-300)


def primary(y, p):
    if p.ndim == 1: return f1_score(y, p >= .5)
    return f1_score(y, p.argmax(1), average='macro', labels=np.arange(p.shape[1]), zero_division=0)


def lgb_primary(y, p): return [('primary', primary(y.astype(int), normalize(p)), True)]


def train(task, X, params, tr, va=None, class_weight=None, n_jobs=N_JOBS):
    prm = {**params, 'random_state': SEED, 'n_jobs': n_jobs, 'verbosity': -1}
    if class_weight is not None: prm['class_weight'] = class_weight
    y = labels(task)
    if va is None: return lgb.LGBMClassifier(**prm).fit(X.iloc[tr], y[tr]), prm['n_estimators']
    m = lgb.LGBMClassifier(**prm, metric='None')
    m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])], eval_metric=lgb_primary, callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
    return m, m.best_iteration_


def predict(m, X, rows, n_iter=None): return normalize(m.booster_.predict(X.iloc[rows], num_iteration=n_iter))


def course_metrics(task, y, p, thr=0.5):
    if task == 'closed95':
        pred = p.argmax(1); return {'Accuracy': (pred == y).mean(), 'Macro-F1': f1_score(y, pred, average='macro', zero_division=0)}
    if task == 'binary':
        pred = p >= thr; tp = (pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum()
        return {'TPR': tp / (y == 1).sum(), 'FPR': fp / (y == 0).sum(), 'Precision': tp / max(tp + fp, 1), 'F1': 2 * tp / ((y == 1).sum() + pred.sum()),
                'ROC AUC': roc_auc_score(y, p), 'AP (PR AUC)': average_precision_score(y, p)}
    pred = p.argmax(1); mon = y != 95; pm = pred != 95
    tp = (mon & pm & (pred == y)).sum(); wp = (mon & pm & (pred != y)).sum(); fp = (~mon & pm).sum()
    return {'Accuracy': (pred == y).mean(), 'Macro-F1': f1_score(y, pred, average='macro', zero_division=0), 'Detection rate': pm[mon].mean(),
            'TPR (site)': tp / mon.sum(), 'FPR': fp / (~mon).sum(), 'Precision': tp / max(tp + wp + fp, 1)}


BASELINE = {'closed95': dict(n_estimators=140, learning_rate=.05, num_leaves=31, min_child_samples=30), 'binary': dict(n_estimators=140, learning_rate=.05, num_leaves=31, min_child_samples=30),
            'open96': dict(n_estimators=180, learning_rate=.05, num_leaves=15, min_child_samples=50)}
BG_HALF = {k: (.5 if k == 95 else 1.) for k in range(96)}
ROUND2 = {'binary': dict(params=dict(n_estimators=2000, learning_rate=.05, num_leaves=31, min_child_samples=30), cw=None, rounds=505),
          'closed95': dict(params=dict(n_estimators=1000, learning_rate=.05, num_leaves=31, min_child_samples=30, extra_trees=True), cw=None, rounds=651),
          'open96': dict(params=dict(n_estimators=1000, learning_rate=.05, num_leaves=15, min_child_samples=50, max_delta_step=5, extra_trees=True), cw=BG_HALF, rounds=904)}

if __name__ == '__main__':
    X_SEQ = team_X(50); assert X_SEQ.shape == (29000, 347)
    for PR in sys.argv[1:]:
        SP = splits[PR]; path = OUT / f'N02_team_repro_{PR}.csv'; rows = pd.read_csv(path).to_dict('records') if path.exists() else []; P = {}
        if (OUT / f'N02_pred_{PR}.npz').exists(): P = dict(np.load(OUT / f'N02_pred_{PR}.npz'))

        def idx(task, part): return np.flatnonzero((SP == part) & (MON if task == 'closed95' else np.ones(len(meta), bool)))

        for model in ('baseline', 'round2'):
            for task in ('binary', 'closed95', 'open96'):
                if any(r['model'] == model and r['task'] == task for r in rows): continue
                tr, va, te = idx(task, 'train'), idx(task, 'validation'), idx(task, 'test'); t0 = time.time(); y = labels(task)
                if model == 'baseline': X = XF0; m, n = train(task, X, BASELINE[task], tr); how = 'fixed (proposal)'
                elif PR == 'S1': X = X_SEQ; c = ROUND2[task]; m, n = train(task, X, {**c['params'], 'n_estimators': c['rounds']}, tr, class_weight=c['cw']); how = 'frozen in notebook'
                else: X = X_SEQ; c = ROUND2[task]; m, n = train(task, X, c['params'], tr, va, c['cw']); how = 'S0 validation early stopping'
                for part, ii in (('validation', va), ('test', te)):
                    p = predict(m, X, ii, n); P[f'{model}_{task}_{part}'] = p.astype(np.float32)
                    rows.append({'protocol': PR, 'model': model, 'task': task, 'part': part, 'rounds': int(n), 'rounds_from': how, 'n_train': len(tr), 'n_eval': len(ii), **{k: float(v) for k, v in course_metrics(task, y[ii], p).items()}, 'sec': time.time() - t0})
                    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
                pd.DataFrame(rows).to_csv(path, index=False); np.savez_compressed(OUT / f'N02_pred_{PR}.npz', **P)
