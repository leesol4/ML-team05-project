"""Q04 — S1 Binary 임계값 튜닝: 10개 뷰 평균 확률에서 Validation으로 FPR 목표에 맞는 임계값 결정
p04_multiview_transfer.py S1 binary 실행 후 사용.

사용:
  python q04_binary_threshold.py           → Validation에서 TPR/FPR 커브 출력 + 추천 임계값
  python q04_binary_threshold.py --test    → Validation 임계값으로 Test 평가
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, CONF
from n02_team_repro import Y96, YB, meta, splits, MON, course_metrics, normalize

PD = OUT / 'P04'
VIEWS = json.load(open(CONF / 'frozen_s1_closed95_multiview.json', encoding='utf-8'))['views']   # 관점 목록은 동결 설정 한 곳에서
S1 = splits['S1']


def load_binary_preds(part='val'):
    """10개 뷰의 binary 확률(monitored 확률)을 로드해 평균. part='val'|'test'"""
    ps = []
    for v in VIEWS:
        fp = PD / f'S1_binary_{v}.npz'
        if not fp.exists():
            print(f'  없음: {fp.name}'); return None, None
        d = np.load(fp); p = d[part].astype(float)
        ps.append(p)
    # P04 binary 예측: n02_team_repro normalize() → binary는 1D (클래스1 확률)
    avg = np.mean(ps, axis=0)
    if avg.ndim == 2:   # 혹시 2D인 경우 대비
        avg = avg[:, 1]
    # idx
    d0 = np.load(PD / f'S1_binary_{VIEWS[0]}.npz')
    idx = d0['va'] if part == 'val' else d0['te']
    return avg, idx


def evaluate_at_threshold(scores, idx, y_true, threshold):
    pred = scores >= threshold
    tp = int((pred & (y_true == 1)).sum())
    fp = int((pred & (y_true == 0)).sum())
    fn = int((~pred & (y_true == 1)).sum())
    tn = int((~pred & (y_true == 0)).sum())
    tpr = tp / max((tp + fn), 1)
    fpr = fp / max((fp + tn), 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * tp / max(tp + fp + tp + fn, 1)
    return {'tpr': tpr, 'fpr': fpr, 'precision': prec, 'f1': f1, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn}


def main():
    # Validation 로드
    scores_val, idx_val = load_binary_preds('val')
    if scores_val is None: print('P04 S1 binary 없음. 먼저 p04_multiview_transfer.py S1 binary 실행'); return
    y_val = YB[idx_val]

    auc = roc_auc_score(y_val, scores_val)
    print(f'\nS1 Binary 10-뷰 앙상블  Validation AUC: {auc:.4f}')
    print(f'(기준 round2 single: {0.9318:.4f})\n')

    # 여러 임계값에서 성능
    print(f'{"임계값":>6}  {"TPR":>6}  {"FPR":>6}  {"Precision":>9}  {"F1":>6}')
    print('-' * 48)
    best_f1_th, best_f1 = 0.5, 0.0; rows = []
    for th in [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]:
        r = evaluate_at_threshold(scores_val, idx_val, y_val, th); rows.append({'part': 'validation', 'threshold': th, **r, 'auc': auc})
        marker = ' ←' if th == 0.5 else ''
        print(f'  {th:.2f}   {r["tpr"]:.4f}  {r["fpr"]:.4f}   {r["precision"]:.4f}   {r["f1"]:.4f}{marker}')
        if r['f1'] > best_f1: best_f1 = r['f1']; best_f1_th = th

    # ROC 커브에서 FPR≤20% 최대 TPR
    fpr_arr, tpr_arr, thr_arr = roc_curve(y_val, scores_val)
    ok = fpr_arr <= 0.20
    if ok.any():
        best_i = np.argmax(tpr_arr[ok])
        best_tpr_at20 = tpr_arr[ok][best_i]
        best_th_at20 = thr_arr[ok][best_i]
        print(f'\nFPR≤20% 최대 TPR: {best_tpr_at20:.4f}  (임계값 {best_th_at20:.4f})')

    print(f'\n추천 임계값 (Validation F1 최대): {best_f1_th:.2f}  (F1={best_f1:.4f})')

    # Test 평가 (--test 플래그 시)
    if '--test' in sys.argv:
        # Test는 구성(v2, 기준값 0.5 규칙)을 동결한 뒤에만 연다. Validation 기준값은 다른 운영 지점으로만 보고
        assert (CONF / 'frozen_s1_closed95_multiview_v2.json').exists(), 'v2 동결 전에는 Test를 열지 않음 (--test 없이 실행)'
        scores_test, idx_test = load_binary_preds('test')
        if scores_test is None: return
        y_test = YB[idx_test]
        print(f'\n── Test 결과 (임계값 {best_f1_th:.2f}) ──')
        r = evaluate_at_threshold(scores_test, idx_test, y_test, best_f1_th); auc_t = roc_auc_score(y_test, scores_test)
        rows.append({'part': 'test', 'threshold': best_f1_th, 'rule': 'val F1 max', **r, 'auc': auc_t})
        print(f'  TPR: {r["tpr"]:.4f}  FPR: {r["fpr"]:.4f}  Precision: {r["precision"]:.4f}  F1: {r["f1"]:.4f}')
        print(f'  AUC: {roc_auc_score(y_test, scores_test):.4f}')
        # 임계값 0.5와 비교
        print(f'\n── Test 비교 (임계값 0.5) ──')
        r50 = evaluate_at_threshold(scores_test, idx_test, y_test, 0.5); rows.append({'part': 'test', 'threshold': 0.5, 'rule': '0.5', **r50, 'auc': auc_t})
        print(f'  TPR: {r50["tpr"]:.4f}  FPR: {r50["fpr"]:.4f}  Precision: {r50["precision"]:.4f}  F1: {r50["f1"]:.4f}')
        # Macro-F1 (95-class 형태로 변환)
        pred50 = (scores_test >= 0.5).astype(int)
        pred_best = (scores_test >= best_f1_th).astype(int)
        mf1_50 = f1_score(y_test, pred50, average='macro')
        mf1_best = f1_score(y_test, pred_best, average='macro')
        print(f'  Macro-F1 @0.5: {mf1_50:.4f}  @{best_f1_th:.2f}: {mf1_best:.4f}')
    pd.DataFrame(rows).to_csv(OUT / 'Q04_binary_threshold.csv', index=False); print('저장:', OUT / 'Q04_binary_threshold.csv')


if __name__ == '__main__':
    main()
