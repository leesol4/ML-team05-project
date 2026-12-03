"""Q03 — LR 메타-러너 (Stacking): P01 p650 예측을 입력으로 LogisticRegression 학습·평가
훈련: fold 0,1,2의 out-of-fold 예측을 쌓은 ~11000행 × (N_views × 96) 행렬
검증: fold 9 (Validation)

사용:
  python q03_meta_learner.py             → 기본 10 views
  python q03_meta_learner.py --wang      → 10 views + wang/full_wang (Q01 먼저 실행 필요)
  python q03_meta_learner.py --aug       → aug10 뷰 포함 (Q02 먼저 실행 필요)
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, CONF, save_json
from n02_team_repro import Y96, meta

PD = OUT / 'P01'
ROUNDS = 650

BASE_VIEWS = json.load(open(CONF / 'frozen_s1_closed95_multiview.json', encoding='utf-8'))['views']   # 관점 목록은 동결 설정 한 곳에서


def load_preds(views, fold, seed=0):
    """views의 p{ROUNDS} 예측을 로드해 (N, n_views × 96) 행렬 반환.
    한 view라도 없으면 None 반환."""
    ps, idx_ref = [], None
    for v in views:
        fp = PD / f'{v}_f{fold}_s{seed}.npz'
        if not fp.exists():
            return None, None
        d = np.load(fp)
        idx = d['idx']; p = d[f'p{ROUNDS}'].astype(float)
        if idx_ref is None:
            idx_ref = idx
        else:
            assert (idx == idx_ref).all(), f'{v} fold {fold}: idx 불일치'
        ps.append(p)
    return np.concatenate(ps, axis=1), idx_ref


def simple_avg(views, fold, seed=0):
    """단순 확률 평균 → 정확도 반환 (기준선)"""
    ps, idx = load_preds(views, fold, seed)
    if ps is None:
        return None
    n = len(views); n96 = ps.shape[1] // n
    avg = ps.reshape(len(idx), n, n96).mean(axis=1)
    return float((avg.argmax(1) == Y96[idx]).mean()), idx


def run_meta_learner(views):
    print(f'\n── Q03 메타-러너  ({len(views)} views) ──')
    # 1. out-of-fold 메타 훈련 데이터 구성
    all_X, all_y, fold_id = [], [], []
    for f in (0, 1, 2):
        X, idx = load_preds(views, f)
        if X is None:
            print(f'  fold {f} 파일 없음'); return
        all_X.append(X); all_y.append(Y96[idx]); fold_id.extend([f] * len(idx))
    X_all = np.vstack(all_X)
    y_all = np.concatenate(all_y)
    fold_id = np.array(fold_id)

    # 2. 3-fold 메타 CV
    cv_accs_lr, cv_accs_avg = [], []
    for f in (0, 1, 2):
        mask_tr = fold_id != f; mask_va = fold_id == f
        sc = StandardScaler().fit(X_all[mask_tr])
        lr = LogisticRegression(C=0.5, max_iter=300, solver='lbfgs',
                                 multi_class='multinomial', n_jobs=-1).fit(
            sc.transform(X_all[mask_tr]), y_all[mask_tr])
        pred = lr.predict(sc.transform(X_all[mask_va]))
        cv_accs_lr.append(float((pred == y_all[mask_va]).mean()))
        # 같은 fold의 단순 평균
        n = len(views); n96 = X_all.shape[1] // n
        avg = X_all[mask_va].reshape(mask_va.sum(), n, n96).mean(axis=1)
        cv_accs_avg.append(float((avg.argmax(1) == y_all[mask_va]).mean()))
    print(f'  LR  meta CV  : {np.mean(cv_accs_lr):.4f} ({"/".join(f"{a:.4f}" for a in cv_accs_lr)})')
    print(f'  Avg meta CV  : {np.mean(cv_accs_avg):.4f} ({"/".join(f"{a:.4f}" for a in cv_accs_avg)})')

    # 3. Validation (fold 9)
    X_val, idx_val = load_preds(views, 9)
    if X_val is None:
        print('  fold 9 없음'); return
    # 전체 훈련 후 val 예측
    sc_all = StandardScaler().fit(X_all)
    lr_all = LogisticRegression(C=0.5, max_iter=300, solver='lbfgs',
                                 multi_class='multinomial', n_jobs=-1).fit(
        sc_all.transform(X_all), y_all)
    pred_val = lr_all.predict(sc_all.transform(X_val))
    acc_val = float((pred_val == Y96[idx_val]).mean())
    f1_val  = f1_score(Y96[idx_val], pred_val, average='macro')
    n = len(views); n96 = X_val.shape[1] // n
    avg_val = X_val.reshape(len(idx_val), n, n96).mean(axis=1)
    acc_avg = float((avg_val.argmax(1) == Y96[idx_val]).mean())
    print(f'  LR  meta Val : acc={acc_val:.4f}  F1={f1_val:.4f}')
    print(f'  Avg      Val : acc={acc_avg:.4f}')
    print(f'  차이 (LR - Avg): {acc_val - acc_avg:+.4f}')
    save_json({'views': views, 'cv_lr': cv_accs_lr, 'cv_lr_mean': float(np.mean(cv_accs_lr)), 'cv_avg': cv_accs_avg,
               'cv_avg_mean': float(np.mean(cv_accs_avg)), 'val_lr_acc': acc_val, 'val_lr_macro_f1': float(f1_val), 'val_avg_acc': acc_avg},
              OUT / 'Q03_meta_learner.json')
    print('  저장:', OUT / 'Q03_meta_learner.json')


if __name__ == '__main__':
    views = BASE_VIEWS[:]
    if '--wang' in sys.argv:
        views += ['wang', 'full_wang']
        print('Wang 뷰 포함')
    if '--aug' in sys.argv:
        views += ['aug10']
        print('aug10 뷰 포함')
    run_meta_learner(views)
