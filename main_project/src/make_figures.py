"""Report figures, computed from this run's outputs (no hard-coded numbers).

Inputs (written by the train and eval stages, or unpacked from the probability bundle):
  results/P01/<view>_f{0,1,2,9}_s0.npz   S1 Closed95 probabilities at 200/400/650 rounds (CV folds 0-2, Validation)
  results/P04/S1_binary_<view>.npz       S1 Binary probabilities (Validation)
  results/Q03_meta_learner.json, Q06_geo_eval.csv, Q09_binary_views.csv, Q10_test_v2.csv, Q11_rules_ablation.csv

Split discipline: figures 1-4 and 6 use only CV folds and Validation, the data used to choose the method.
Figure 5 is the only one that shows Test, as the final report of the frozen rule.

  fig1_overconfidence.png  per-view accuracy and share of wrong predictions made with probability >= 0.5 (CV)
  fig2_rules.png           CV accuracy of each combination rule (Q11, Q03)
  fig3_folds.png           arithmetic vs geometric mean per CV fold and on Validation (Q06)
  fig4_binary_views.png    S1 Binary: per-view AUC vs median score of unmonitored traces (Validation)
  fig5_test.png            1122 vs 1129 on Test (Q10)
  fig6_tuning.png          accuracy vs number of boosting rounds, per view and for the ensembles (CV, Validation)

Run: python src/make_figures.py   -> results/figures/
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT as _OUT, CONF
from n02_team_repro import Y96, YB

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = _OUT / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
V = json.load(open(CONF / 'frozen_s1_closed95_multiview.json', encoding='utf-8'))['views']
NAMES = {'full': 'Full', 'nosize': 'No-size', 'prefix300': 'First 300', 'prefix1000': 'First 1,000', 'prefix3000': 'First 3,000',
         'sl_S1000': 'Last 1,000', 'sl_W1000_3000': 'Middle 1,000-3,000', 'sl_S3000': 'Last 3,000', 'sl_S300': 'Last 300', 'sl_S100': 'Last 100'}
GRID, CV_FOLDS, EPS = (200, 400, 650), (0, 1, 2), 1e-6

BLUE, ORANGE, GRAY, LIGHT = '#257de0', '#f47230', '#9c9c9c', '#cfcfcf'
INK, INK2, GRID_C, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': AXIS,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID_C, 'grid.linewidth': 0.8,
    'axes.axisbelow': True, 'figure.dpi': 130, 'savefig.bbox': 'tight',
})


def need(path):
    if not path.exists():
        sys.exit(f'{path} is missing. Run the train and eval stages first (or use --bundle).')
    return path


def save(fig, name):
    fig.savefig(OUT / name, facecolor='white')
    plt.close(fig)
    print('saved', OUT / name)


def p01(fold, rounds=650):
    """(views, n, 96) probabilities and labels for one S1 Closed95 fold."""
    ds = [np.load(need(_OUT / 'P01' / f'{v}_f{fold}_s0.npz')) for v in V]
    assert all(np.array_equal(d['idx'], ds[0]['idx']) for d in ds)
    return np.stack([d[f'p{rounds}'] for d in ds]).astype(np.float64), Y96[ds[0]['idx']]


def arith(ps): return ps.mean(0).argmax(1)
def geo(ps): return np.log(ps + EPS).mean(0).argmax(1)


def fig1_overconfidence():
    folds = [p01(f) for f in CV_FOLDS]
    ps = np.concatenate([p for p, _ in folds], axis=1); y = np.concatenate([t for _, t in folds])
    pred, top = ps.argmax(2), ps.max(2)
    acc = 100 * (pred == y).mean(1)
    over = np.array([100 * (top[i][pred[i] != y] >= 0.5).mean() for i in range(len(V))])
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    rows = range(len(V))
    ax.barh([i - 0.2 for i in rows], acc, height=0.36, color=GRAY, label='Accuracy of the view alone')
    ax.barh([i + 0.2 for i in rows], over, height=0.36, color=BLUE, label='Wrong predictions made with probability >= 0.5')
    for i, (a, o) in enumerate(zip(acc, over)):
        ax.text(a + 0.8, i - 0.2, f'{a:.1f}', va='center', fontsize=8, color=INK2)
        ax.text(o + 0.8, i + 0.2, f'{o:.1f}', va='center', fontsize=8, color=INK)
    ax.set_yticks(list(rows), [NAMES[v] for v in V]); ax.invert_yaxis()
    ax.set_xlim(0, max(over.max(), acc.max()) + 10); ax.set_xlabel('%'); ax.grid(axis='y', visible=False)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncols=1, fontsize=9, frameon=False)
    ax.set_title(f'Per-view accuracy and confident mistakes (S1 Closed95, CV, {len(y):,} traces)', loc='left', fontsize=11, pad=44)
    save(fig, 'fig1_overconfidence.png')


def fig2_rules():
    q11 = pd.read_csv(need(_OUT / 'Q11_rules_ablation.csv')).set_index('name')['cv_acc']
    q03 = json.load(open(need(_OUT / 'Q03_meta_learner.json'), encoding='utf-8'))
    rules = [('LR meta-learner', q03['cv_lr_mean']), ('Rank mean', q11['순위 평균 (재구성)']),
             ('Mean of squares', q11['제곱 평균']), ('Arithmetic mean (1122)', q11['산술 평균 (1122)']),
             ('Confidence-weighted mean', q11['확신도 가중 평균 (재구성)']), ('Mean of square roots', q11['제곱근 평균']),
             ('Geometric mean (1129, chosen)', q11['기하 평균 (v2, 1e-6)'])]
    rules = sorted(((n, 100 * v) for n, v in rules), key=lambda r: r[1])
    names, vals = zip(*rules)
    colors = [BLUE if 'chosen' in n else GRAY if '1122' in n else LIGHT for n in names]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.barh(names, vals, height=0.6, color=colors)
    for n, v in zip(names, vals):
        ax.text(v + 0.1, n, f'{v:.2f}%', va='center', fontsize=9)
    base = 100 * q11['산술 평균 (1122)']
    ax.axvline(base, color=AXIS, lw=1, ls='--')
    lo = np.floor(min(vals)) - 2
    ax.set_xlim(lo, np.ceil(max(vals)) + 1.5)
    ax.set_xlabel(f'CV accuracy (%)   note: the axis starts at {lo:.0f}%'); ax.grid(axis='y', visible=False)
    ax.set_title('S1 Closed95: CV accuracy of each combination rule', loc='left', fontsize=11)
    save(fig, 'fig2_rules.png')


def fig3_folds():
    q = pd.read_csv(need(_OUT / 'Q06_geo_eval.csv'))
    q = q[(q.protocol == 'S1') & (q.task == 'closed95')].set_index(['part', 'rule'])['Accuracy']
    parts = [('cv0', 'Fold 0'), ('cv1', 'Fold 1'), ('cv2', 'Fold 2')]
    a = [100 * q[(p, 'arith')] for p, _ in parts]; g = [100 * q[(p, 'geo')] for p, _ in parts]
    a += [np.mean(a), 100 * q[('validation', 'arith')]]; g += [np.mean(g), 100 * q[('validation', 'geo')]]
    labels = [l for _, l in parts] + ['CV mean', 'Validation']
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = range(len(labels))
    ax.bar([i - 0.19 for i in x], a, width=0.36, color=GRAY, label='Arithmetic mean (1122)')
    ax.bar([i + 0.19 for i in x], g, width=0.36, color=BLUE, label='Geometric mean (1129)')
    for i, (u, w) in enumerate(zip(a, g)):
        ax.text(i - 0.19, u + 0.15, f'{u:.2f}', ha='center', fontsize=8, color=INK2)
        ax.text(i + 0.19, w + 0.15, f'{w:.2f}', ha='center', fontsize=8)
    lo = np.floor(min(a + g)) - 3
    ax.set_xticks(list(x), labels); ax.set_ylim(lo, max(a + g) + 2)
    ax.set_ylabel(f'Accuracy (%)   note: starts at {lo:.0f}%'); ax.grid(axis='x', visible=False)
    ax.legend(loc='upper left', fontsize=9, frameon=False)
    ax.set_title('S1 Closed95: each CV fold and Validation', loc='left', fontsize=11)
    save(fig, 'fig3_folds.png')


def fig4_binary_views():
    auc = pd.read_csv(need(_OUT / 'Q09_binary_views.csv')).set_index('model')['AUC']
    D = {v: np.load(need(_OUT / 'P04' / f'S1_binary_{v}.npz')) for v in V}
    y = YB[D[V[0]]['va']]
    med = {v: float(np.median(D[v]['val'].astype(np.float64)[y == 0])) for v in V}
    prior = float(YB.mean())   # share of monitored traces in the data (19,000 / 29,000)
    head, tail = [v for v in V if not v.startswith('sl_')], [v for v in V if v.startswith('sl_')]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.scatter([auc[v] for v in head], [med[v] for v in head], s=60, color=BLUE, edgecolor='white', lw=1.5, label='Full, no-size, first-N views', zorder=3)
    ax.scatter([auc[v] for v in tail], [med[v] for v in tail], s=60, color=ORANGE, marker='s', edgecolor='white', lw=1.5, label='Last-N and middle views', zorder=3)
    for v in tail:
        ax.annotate(NAMES[v], (auc[v], med[v]), textcoords='offset points', xytext=(7, -3), fontsize=7.5, color=INK2)
    hx, hy = min(auc[v] for v in head), max(med[v] for v in head)   # these five sit close together: one label for the group
    ax.annotate(', '.join(NAMES[v] for v in head), (hx, hy), textcoords='offset points', xytext=(-4, 8), ha='right', fontsize=7.5, color=INK2)
    ax.axhline(0.5, color=AXIS, lw=1, ls='--'); ax.text(ax.get_xlim()[0], 0.505, ' threshold 0.5', fontsize=8, color=INK2, va='bottom')
    ax.axhline(prior, color=AXIS, lw=1, ls=':'); ax.text(ax.get_xlim()[0], prior + 0.005, f' share of monitored traces in the data {prior:.3f}', fontsize=8, color=INK2, va='bottom')
    ax.set_xlabel('AUC of the view alone (S1 Binary, Validation)'); ax.set_ylabel('Median score of unmonitored traces')
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncols=2, fontsize=9, frameon=False)
    ax.set_title('S1 Binary: per-view AUC and scores of unmonitored traces', loc='left', fontsize=11, pad=26)
    save(fig, 'fig4_binary_views.png')


def fig5_test():
    q = pd.read_csv(need(_OUT / 'Q10_test_v2.csv'))
    q = q[q.part == 'test']

    def pick(protocol, task, model, metric, **cond):
        r = q[(q.protocol == protocol) & (q.task == task) & (q.model == model)]
        for k, v in cond.items():
            r = r[np.isclose(r[k].astype(float), v)] if isinstance(v, float) else r[r[k].astype(str) == v]
        assert len(r) == 1, (protocol, task, model, metric, cond)
        return 100 * float(r[metric].iloc[0])

    items = [('S1 Closed95\naccuracy', ('S1', 'closed95', 'Accuracy', {}), ('1122 arith', 'v2 geo')),
             ('S1 Closed95\nMacro-F1', ('S1', 'closed95', 'MacroF1', {}), ('1122 arith', 'v2 geo')),
             ('S1 Open96\nTPR (site)', ('S1', 'open96', 'TPR_site', {'target_val_fpr': 0.03}), ('1122 arith', 'v2 geo site')),
             ('S1 Open96\nMacro-F1', ('S1', 'open96', 'MacroF1', {'target_val_fpr': 0.03}), ('1122 arith', 'v2 geo site')),
             ('S1 Binary\nF1', ('S1', 'binary', 'F1', {'th_rule': '0.5'}), ('1122 arith', 'v2 geo')),
             ('S0 Closed95\naccuracy', ('S0', 'closed95', 'Accuracy', {}), ('1122 arith', 'v2 geo'))]
    labels = [i[0] for i in items]
    old = [pick(pr, t, m0, met, **c) for _, (pr, t, met, c), (m0, _) in items]
    new = [pick(pr, t, m1, met, **c) for _, (pr, t, met, c), (_, m1) in items]
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    x = range(len(labels))
    ax.bar([i - 0.19 for i in x], old, width=0.36, color=GRAY, label='1122 (arithmetic mean)')
    ax.bar([i + 0.19 for i in x], new, width=0.36, color=BLUE, label='1129 (geometric mean)')
    for i, (o, n) in enumerate(zip(old, new)):
        ax.text(i - 0.19, o + 0.6, f'{o:.2f}', ha='center', fontsize=8, color=INK2)
        ax.text(i + 0.19, n + 0.6, f'{n:.2f}', ha='center', fontsize=8)
        ax.text(i, max(o, n) + 4.2, f'{n - o:+.2f} pp', ha='center', fontsize=9, fontweight='bold')
    ax.set_xticks(list(x), labels, fontsize=9); ax.set_ylim(0, 112); ax.set_ylabel('%'); ax.grid(axis='x', visible=False)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), fontsize=9, ncols=2, frameon=False)
    ax.set_title('Test: 1122 vs 1129 (Open96 at 3% Validation FPR, Binary at threshold 0.5)', loc='left', fontsize=11, pad=26)
    save(fig, 'fig5_test.png')


def fig6_tuning():
    """Accuracy vs boosting rounds. Uses the probabilities P01 stores at 200, 400 and 650 rounds; no retraining."""
    data = {f: {g: p01(f, g) for g in GRID} for f in CV_FOLDS + (9,)}

    def acc(f, g, fn): ps, y = data[f][g]; return 100 * float((fn(ps) == y).mean())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=False)
    for ax, (title, folds) in zip(axes, (('CV (mean of folds 0-2)', CV_FOLDS), ('Validation', (9,)))):
        for i, v in enumerate(V):
            ys = [np.mean([100 * float((data[f][g][0][i].argmax(1) == data[f][g][1]).mean()) for f in folds]) for g in GRID]
            ax.plot(GRID, ys, color=LIGHT, lw=1.2, marker='o', ms=3, zorder=2, label='Single views' if i == 0 else None)
        ends = {}
        for name, fn, col in (('Arithmetic mean (1122)', arith, GRAY), ('Geometric mean (1129)', geo, BLUE)):
            ys = [np.mean([acc(f, g, fn) for f in folds]) for g in GRID]
            ax.plot(GRID, ys, color=col, lw=2, marker='o', ms=8, mec='white', mew=2, zorder=3, label=name)
            ends[name] = ys[-1]
        (lo_n, lo), (hi_n, hi) = sorted(ends.items(), key=lambda kv: kv[1])
        close = hi - lo < 1.5   # keep the two end labels from overlapping
        ax.annotate(f'{hi:.2f}', (GRID[-1], hi), textcoords='offset points', xytext=(8, 4 if close else -3), fontsize=8.5, color=INK)
        ax.annotate(f'{lo:.2f}', (GRID[-1], lo), textcoords='offset points', xytext=(8, -10 if close else -3), fontsize=8.5, color=INK2)
        ax.set_xticks(GRID); ax.set_xlim(150, 720); ax.set_xlabel('Boosting rounds (trees per class)')
        ax.set_title(title, loc='left', fontsize=10.5)
    axes[0].set_ylabel('S1 Closed95 accuracy (%)')
    axes[0].legend(loc='lower right', fontsize=8.5, frameon=False)
    fig.suptitle('S1 Closed95: accuracy vs number of boosting rounds (650 used)', x=0.06, ha='left', fontsize=11)
    save(fig, 'fig6_tuning.png')


if __name__ == '__main__':
    for f in (fig1_overconfidence, fig2_rules, fig3_folds, fig4_binary_views, fig5_test, fig6_tuning):
        f()
    print('figures in', OUT)
