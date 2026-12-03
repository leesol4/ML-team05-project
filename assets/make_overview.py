"""Front-page chart (assets/results_overview_{light,dark}.png), drawn from the reported results files.

  Main project: main_project/reference/Q10_test_v2.csv (1122 and 1129 on Test)
  Extra credit: extra_credit/reference/expected.json (final model on XL Test). The baseline scores
                (XL008/XL009 Multi-view10, XL001 B3 LightGBM) are not stored in a file in this repository;
                they are the values in extra_credit/README.md section 1 and are listed in BASELINE below.
Run from the repository root: python assets/make_overview.py   (needs matplotlib)
"""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'assets'

THEMES = {
    'light': dict(surface='#ffffff', text='#191919', text2='#666666', grid='#e6e6e6', axis='#bdbdbd', before='#a3a3a3', after='#257de0'),
    'dark':  dict(surface='#0d1117', text='#efefef', text2='#9c9c9c', grid='#2a2f36', axis='#4a4f57', before='#6b6b6b', after='#338ced'),
}
def q10(protocol, task, model, metric, **cond):
    with open(ROOT / 'main_project/reference/Q10_test_v2.csv', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['protocol'] == protocol and r['task'] == task and r['part'] == 'test' and r['model'] == model
                and all(abs(float(r[k]) - v) < 1e-9 if isinstance(v, float) else r[k] == v for k, v in cond.items())]
    assert len(rows) == 1, (protocol, task, model, metric, cond)
    return 100 * float(rows[0][metric])


XL = json.load(open(ROOT / 'extra_credit/reference/expected.json', encoding='utf-8'))['test']
BASELINE = {'closed_accuracy': 13.35, 'open_site_tpr': 4.35, 'binary_monitored_f1': 57.63}   # extra_credit/README.md, section 1
PANELS = [
    ('Main project · course dataset', '1122 (arithmetic mean)', '1129 (geometric mean)',
     [('S1 Closed95\naccuracy', q10('S1', 'closed95', '1122 arith', 'Accuracy'), q10('S1', 'closed95', 'v2 geo', 'Accuracy')),
      ('S1 Closed95\nMacro-F1', q10('S1', 'closed95', '1122 arith', 'MacroF1'), q10('S1', 'closed95', 'v2 geo', 'MacroF1')),
      ('S1 Open96\nTPR (site)', q10('S1', 'open96', '1122 arith', 'TPR_site', target_val_fpr=0.03), q10('S1', 'open96', 'v2 geo site', 'TPR_site', target_val_fpr=0.03)),
      ('S0 Closed95\naccuracy', q10('S0', 'closed95', '1122 arith', 'Accuracy'), q10('S0', 'closed95', 'v2 geo', 'Accuracy'))]),
    ('Extra credit · TrafficSliver BWR (XL)', 'Baseline', 'Final model',
     [('Closed95\naccuracy', BASELINE['closed_accuracy'], 100 * XL['closed']['accuracy']),
      ('Open96 site\nidentification', BASELINE['open_site_tpr'], 100 * XL['open']['site_tpr']),
      ('Binary\nmonitored F1', BASELINE['binary_monitored_f1'], 100 * XL['binary']['monitored_f1'])]),
]

for name, t in THEMES.items():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={'width_ratios': [4, 3], 'wspace': 0.12}, facecolor=t['surface'])
    for ax, (title, lb, la, rows) in zip(axes, PANELS):
        ax.set_facecolor(t['surface'])
        w, gap = 0.38, 0.03
        for i, (label, b, a) in enumerate(rows):
            ax.bar(i - (w + gap) / 2, b, w, color=t['before'], linewidth=0)
            ax.bar(i + (w + gap) / 2, a, w, color=t['after'], linewidth=0)
            ax.text(i - (w + gap) / 2, b + 1.2, f'{b:.2f}', ha='center', va='bottom', fontsize=8, color=t['text2'])
            ax.text(i + (w + gap) / 2, a + 1.2, f'{a:.2f}', ha='center', va='bottom', fontsize=8, color=t['text'], fontweight='bold')
            ax.text(i, max(a, b) + 7.5, f'+{a - b:.2f} pp', ha='center', va='bottom', fontsize=9.5, color=t['text'], fontweight='bold')
        ax.set_xlim(-0.6, len(rows) - 0.4); ax.set_ylim(0, 110)
        ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows], color=t['text2'], fontsize=9)
        ax.set_yticks([0, 25, 50, 75, 100]); ax.tick_params(axis='y', colors=t['text2'], labelsize=8.5, length=0)
        ax.tick_params(axis='x', length=0, pad=6)
        ax.yaxis.grid(True, color=t['grid'], linewidth=0.8); ax.set_axisbelow(True)
        for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
        ax.spines['bottom'].set_color(t['axis'])
        ax.set_title(title, loc='left', color=t['text'], fontsize=11.5, fontweight='bold', pad=26)
        # legend: swatch + text in text ink
        for k, (lab, col) in enumerate(((lb, t['before']), (la, t['after']))):
            x0 = 0.0 + k * (0.40 if len(rows) == 4 else 0.30)
            ax.add_patch(plt.Rectangle((x0, 1.035), 0.022, 0.035, transform=ax.transAxes, facecolor=col, clip_on=False, linewidth=0))
            ax.text(x0 + 0.032, 1.052, lab, transform=ax.transAxes, va='center', fontsize=9, color=t['text2'])
    axes[0].set_ylabel('Test score (%)', color=t['text2'], fontsize=9)
    fig.savefig(OUT / f'results_overview_{name}.png', dpi=200, bbox_inches='tight', facecolor=t['surface'])
    plt.close(fig)
print('saved')
