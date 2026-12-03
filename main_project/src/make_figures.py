"""Figures for the 1129 Notion write-up.

All numbers are copied from the 1129 analysis documents
(docs/*.md, reference/results_summary.md) — 재학습 결과가 아니라 보고서 수치를 그린다.
재학습 결과의 곡선은 q12_curves.py, 수치 대조는 reproduce.py eval 단계를 본다.
Run: python src/make_figures.py   → results/figures/
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT as _OUT, korean_font

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = _OUT / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE = '#257de0', '#f47230'
GRAY, LIGHT = '#9c9c9c', '#cfcfcf'
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'

plt.rcParams.update({
    'font.family': korean_font(), 'axes.unicode_minus': False,
    'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': AXIS,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.axisbelow': True, 'figure.dpi': 130, 'savefig.bbox': 'tight',
    'legend.frameon': False,
})

VIEWS = ['Full', 'No-size', 'Prefix 300', 'Prefix 1000', 'Prefix 3000',
         'Suffix 1000', 'Middle', 'Suffix 3000', 'Suffix 300', 'Suffix 100']


def save(fig, name):
    fig.savefig(OUT / name, facecolor='white')
    plt.close(fig)


def fig1_overconfidence():
    acc = [54.2, 54.6, 42.0, 48.4, 53.8, 43.8, 25.9, 44.5, 41.7, 39.1]
    over = [62.4, 61.9, 73.8, 71.0, 66.0, 57.9, 38.0, 59.2, 56.0, 60.0]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    y = range(len(VIEWS))
    ax.barh([i - 0.2 for i in y], acc, height=0.36, color=GRAY, label='단독 Accuracy')
    ax.barh([i + 0.2 for i in y], over, height=0.36, color=BLUE,
            label='오답 중 확신도 0.5 이상')
    for i, (a, o) in enumerate(zip(acc, over)):
        ax.text(a + 0.8, i - 0.2, f'{a:.1f}', va='center', fontsize=8, color=INK2)
        ax.text(o + 0.8, i + 0.2, f'{o:.1f}', va='center', fontsize=8, color=INK)
    ax.set_yticks(list(y), VIEWS)
    ax.invert_yaxis()
    ax.set_xlim(0, 85)
    ax.set_xlabel('%')
    ax.grid(axis='y', visible=False)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncols=2, fontsize=9)
    ax.set_title('View별 단독 Accuracy와 오답 시 확신도 0.5 이상 비율 (S1 Closed95, CV 11,400개)',
                 loc='left', fontsize=11, pad=28)
    save(fig, 'fig1_overconfidence.png')


def fig2_rules():
    rules = [('LR 메타-러너', 59.39), ('순위 평균', 58.14), ('확률 제곱 후 평균', 63.60),
             ('산술 평균 (1122)', 64.33), ('확신도 가중 평균', 64.38),
             ('제곱근 후 평균', 65.18), ('기하 평균 (채택)', 65.41)]
    rules.sort(key=lambda r: r[1])
    names, vals = zip(*rules)
    colors = [BLUE if '채택' in n else GRAY if '1122' in n else LIGHT for n in names]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.barh(names, vals, height=0.6, color=colors)
    for n, v in zip(names, vals):
        ax.text(v + 0.1, n, f'{v:.2f}%', va='center', fontsize=9)
    ax.axvline(64.33, color=AXIS, lw=1, ls='--')
    ax.set_xlim(56, 67)
    ax.set_xlabel('CV Accuracy (%)  ※ 가로축은 56%에서 시작')
    ax.grid(axis='y', visible=False)
    ax.set_title('결합 방식별 S1 Closed95 CV Accuracy', loc='left', fontsize=11)
    save(fig, 'fig2_rules.png')


def fig3_folds():
    labels = ['Fold 0', 'Fold 1', 'Fold 2', 'CV 평균', 'Validation']
    arith = [61.47, 66.16, 65.37, 64.33, 71.37]
    geo = [63.11, 67.11, 66.03, 65.41, 71.66]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = range(len(labels))
    ax.bar([i - 0.19 for i in x], arith, width=0.36, color=GRAY, label='산술 평균 (1122)')
    ax.bar([i + 0.19 for i in x], geo, width=0.36, color=BLUE, label='기하 평균 (1129)')
    for i, (a, g) in enumerate(zip(arith, geo)):
        ax.text(i - 0.19, a + 0.15, f'{a:.2f}', ha='center', fontsize=8, color=INK2)
        ax.text(i + 0.19, g + 0.15, f'{g:.2f}', ha='center', fontsize=8)
    ax.set_xticks(list(x), labels)
    ax.set_ylim(58, 73.5)
    ax.set_ylabel('Accuracy (%)  ※ 58%에서 시작')
    ax.grid(axis='x', visible=False)
    ax.legend(loc='upper left', fontsize=9)
    ax.set_title('fold별 CV와 Validation Accuracy (S1 Closed95)', loc='left', fontsize=11)
    save(fig, 'fig3_folds.png')


def fig4_binary_views():
    auc = [0.9318, 0.9286, 0.9195, 0.9247, 0.9325, 0.7951, 0.7182, 0.8330, 0.7692, 0.7435]
    med = [0.205, 0.227, 0.267, 0.222, 0.218, 0.500, 0.621, 0.438, 0.543, 0.566]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.scatter(auc[:5], med[:5], s=60, color=BLUE, edgecolor='white', lw=1.5,
               label='Full·No-size·Prefix 5개', zorder=3)
    ax.scatter(auc[5:], med[5:], s=60, color=ORANGE, marker='s', edgecolor='white',
               lw=1.5, label='Middle·Suffix 5개', zorder=3)
    for v, a, m in zip(VIEWS[5:], auc[5:], med[5:]):
        ax.annotate(v, (a, m), textcoords='offset points', xytext=(7, -3), fontsize=8)
    ax.annotate('Full, No-size, Prefix 3종', (0.926, 0.205), textcoords='offset points',
                xytext=(-10, -18), ha='right', fontsize=8)
    ax.axhline(0.5, color=AXIS, lw=1, ls='--')
    ax.text(0.702, 0.508, '임계값 0.5', fontsize=8, color=INK2)
    ax.axhline(0.655, color=AXIS, lw=1, ls=':')
    ax.text(0.702, 0.663, 'Train의 Monitored 비율 0.655', fontsize=8, color=INK2)
    ax.set_xlim(0.70, 0.96)
    ax.set_ylim(0.1, 0.72)
    ax.set_xlabel('View 단독 AUC (S1 Binary Validation)')
    ax.set_ylabel('Unmonitored 점수 중앙값')
    ax.legend(loc='lower left', fontsize=9)
    ax.set_title('S1 Binary: View별 AUC와 Unmonitored 점수 중앙값',
                 loc='left', fontsize=11)
    save(fig, 'fig4_binary_views.png')


def fig5_test():
    labels = ['S1 Closed95\nAccuracy', 'S1 Closed95\nMacro-F1', 'S1 Open96\n사이트 TPR',
              'S1 Open96\nMacro-F1', 'S1 Binary\nF1', 'S0 Closed95\nAccuracy']
    old = [68.63, 65.76, 57.13, 64.66, 90.42, 94.70]
    new = [70.11, 67.45, 57.74, 65.47, 90.49, 94.74]
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    x = range(len(labels))
    ax.bar([i - 0.19 for i in x], old, width=0.36, color=GRAY, label='1122 (산술 평균)')
    ax.bar([i + 0.19 for i in x], new, width=0.36, color=BLUE, label='1129 (기하 평균)')
    for i, (o, n) in enumerate(zip(old, new)):
        ax.text(i - 0.19, o + 0.6, f'{o:.2f}', ha='center', fontsize=8, color=INK2)
        ax.text(i + 0.19, n + 0.6, f'{n:.2f}', ha='center', fontsize=8)
        ax.text(i, max(o, n) + 4.2, f'{n - o:+.2f}%p', ha='center', fontsize=9,
                fontweight='bold')
    ax.set_xticks(list(x), labels, fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_ylabel('%')
    ax.grid(axis='x', visible=False)
    ax.legend(loc='upper left', fontsize=9, ncols=2)
    ax.set_title('1122 대비 1129 Test 성능', loc='left', fontsize=11)
    save(fig, 'fig5_test.png')


if __name__ == '__main__':
    fig1_overconfidence()
    fig2_rules()
    fig3_folds()
    fig4_binary_views()
    fig5_test()
    print('saved to', OUT, '— 보고서 수치(docs, reference)로 그린 그림이다. 재학습 결과로 그린 곡선은 results/curves/ (q12_curves.py)')
