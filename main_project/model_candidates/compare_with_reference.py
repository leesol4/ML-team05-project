"""Compare a new run's test_results.csv with the recorded one in reference/.

Usage: python compare_with_reference.py [--out DIR] [--tol PP]
  --out  folder that holds rf_knn/, lightgbm_mlp_catboost/ and svm_tuning/ (default: main_project/results/model_candidates)
  --tol  allowed difference in percentage points (default 0.5)
Prints one line per result row (protocol, task and model, or protocol and role for svm_tuning) and exits with 1 if any difference exceeds --tol.
Uses only the Python standard library.
"""
import argparse, csv, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYS = {'rf_knn': ('protocol', 'task', 'model'), 'lightgbm_mlp_catboost': ('protocol', 'task', 'model'),
        'svm_tuning': ('protocol', 'role')}
METRICS = ('test_accuracy', 'test_macro_f1', 'test_precision', 'test_recall', 'test_f1', 'test_fpr',
           'test_roc_auc', 'test_site_identification')


def load(path, cols):
    with open(path, newline='', encoding='utf-8') as f:
        return {tuple(r[c] for c in cols): r for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE.parent / 'results' / 'model_candidates'))
    ap.add_argument('--tol', type=float, default=0.5)
    a = ap.parse_args()
    worst, missing, compared = 0.0, [], 0
    for run, cols in KEYS.items():
        new_path = Path(a.out) / run / 'test_results.csv'
        if not new_path.exists():
            missing.append(str(new_path)); continue
        compared += 1
        ref, new = load(HERE / 'reference' / run / 'test_results.csv', cols), load(new_path, cols)
        print(f'== {run}')
        for key in sorted(ref):
            if key not in new:
                print(f'  {" ".join(key):32s} MISSING in new run'); worst = float('inf'); continue
            diffs = {m: abs(float(new[key][m]) - float(ref[key][m])) * 100 for m in METRICS
                     if ref[key].get(m) not in (None, '') and new[key].get(m) not in (None, '')}
            m, d = max(diffs.items(), key=lambda kv: kv[1])
            acc_ref, acc_new = float(ref[key]['test_accuracy']) * 100, float(new[key]['test_accuracy']) * 100
            flag = 'OK ' if d <= a.tol else 'DIFF'
            print(f'  {flag} {" ".join(key):32s} accuracy {acc_new:6.2f}% (reference {acc_ref:6.2f}%)'
                  f'  largest difference {d:.2f} pp ({m})')
            worst = max(worst, d)
    for p in missing:
        print(f'not found, skipped (run that script first): {p}')
    if not compared:
        sys.exit(1)
    print(f'largest difference: {worst:.2f} pp (tolerance {a.tol} pp)')
    sys.exit(0 if worst <= a.tol else 1)


if __name__ == '__main__':
    main()
