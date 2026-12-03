"""Revision round 1 figures: fig_e1.pdf (E1) and fig_e2.pdf (E2), values from results/rev1_summary.json and the
per-record files.  usage: python fig_rev1.py"""
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'pdf.fonttype': 42, 'axes.grid': True, 'grid.alpha': 0.3, 'axes.axisbelow': True,
                     'lines.linewidth': 1.2})
OKABE = ['#000000', '#E69F00', '#56B4E9', '#009E73', '#D55E00', '#CC79A7', '#0072B2']
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W2IN = 190 / 25.4
MODELS = ['deepseekv4.1-flash-1017', 'glm5.3-flash', 'sarvam-105b', 'qwen2.5:7b', 'qwen2.5:3b', 'qwen2.5:1.5b']
MN = {'deepseekv4.1-flash-1017': 'DeepSeek\nV4.1 Flash', 'glm5.3-flash': 'GLM-5.3\nFlash', 'sarvam-105b': 'Sarvam\n105B',
      'qwen2.5:7b': 'Qwen\n7B', 'qwen2.5:3b': 'Qwen\n3B', 'qwen2.5:1.5b': 'Qwen\n1.5B'}
MS = {'deepseekv4.1-flash-1017': 'DS', 'glm5.3-flash': 'GLM', 'sarvam-105b': 'SV', 'qwen2.5:7b': 'Q7B',
      'qwen2.5:3b': 'Q3B', 'qwen2.5:1.5b': 'Q1.5B'}
MCOL = {'deepseekv4.1-flash-1017': OKABE[6], 'glm5.3-flash': OKABE[3], 'sarvam-105b': OKABE[5], 'qwen2.5:7b': OKABE[0],
        'qwen2.5:3b': OKABE[2], 'qwen2.5:1.5b': OKABE[1]}
WCOL = {'W1': '#BBBBBB', 'W2': OKABE[2], 'W3': OKABE[0], 'W3c': OKABE[3]}


def lab(ax, s, x=-0.14):
    ax.text(x, 1.03, s, transform=ax.transAxes, fontweight='bold')


def fig_e1(S):
    E = S['e1']
    fig, axs = plt.subplots(1, 3, figsize=(W2IN, 3.1), gridspec_kw={'width_ratios': [1.2, 1.0, 1.2]})
    ax = axs[0]; x = np.arange(len(MODELS)); w = 0.2
    for j, wf in enumerate(('W1', 'W2', 'W3', 'W3c')):
        xs, v = [], []
        for i, m in enumerate(MODELS):
            if wf == 'W1':
                c = E['W1'].get(m)
                val = c['correct'] if c else None
            else:
                c = E.get(f'{m}|{wf}', {}).get('3')
                val = c['correct'] if c else None
            if val is not None:
                xs.append(i + (j - 1.5) * w); v.append(100 * val)
        ax.bar(xs, v, w, color=WCOL[wf], label=wf)
    ax.set_xticks(x); ax.set_xticklabels([MS[m] for m in MODELS])
    ax.set_ylabel('Tasks fully correct (%)'); ax.set_ylim(0, 112)
    ax.legend(frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.12), fontsize=6.5)
    lab(ax, '(a)', -0.11)
    ax = axs[1]
    for m in MODELS:
        for wf, ls in (('W3', '--'), ('W3c', '-')):
            c = E.get(f'{m}|{wf}')
            if not c or '1' not in c or '5' not in c or c['1']['n'] != c['5']['n']:
                continue
            ax.plot([1, 3, 5], [100 * c[a]['correct'] for a in ('1', '3', '5')], ls, color=MCOL[m], marker='o', ms=3,
                    label=MN[m].replace('\n', ' ') if wf == 'W3c' else None)
    ax.set_xticks([1, 3, 5]); ax.set_xlabel('Attempt budget A (calls)'); ax.set_ylabel('Tasks fully correct (%)')
    ax.set_ylim(-5, 108)
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], color='#666666', ls='-'), Line2D([], [], color='#666666', ls='--')]; l += ['W3c', 'W3']
    ax.legend(h, l, frameon=False, fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.27), ncol=2)
    lab(ax, '(b)', -0.2)
    ax = axs[2]
    for i, m in enumerate(MODELS):
        for j, wf in enumerate(('W2', 'W3')):
            c = E.get(f'{m}|{wf}', {}).get('3')
            if not c:
                continue
            xx = i + (j - 0.5) * 0.38
            cr, se = 100 * c['correct'], 100 * c['silent']
            ax.bar(xx, cr, 0.36, color=OKABE[3], label='Correct' if i == 0 and j == 0 else None)
            ax.bar(xx, se, 0.36, bottom=cr, color=OKABE[4], label='Silent error' if i == 0 and j == 0 else None)
            ax.bar(xx, 100 - cr - se, 0.36, bottom=cr + se, color='#CCCCCC', label='No answer / escalated' if i == 0 and j == 0 else None)
            ax.text(xx, 101, wf[1], ha='center', va='bottom', fontsize=5.5)
    ax.set_xticks(np.arange(len(MODELS))); ax.set_xticklabels([MS[m] for m in MODELS])
    ax.set_ylabel('Share of tasks (%)'); ax.set_ylim(0, 112)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=1, fontsize=6.5)
    lab(ax, '(c)', -0.16)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(ROOT, 'figures', 'fig_e1.pdf'), bbox_inches='tight', pad_inches=0.02)
    fig.savefig(os.path.join(ROOT, 'figures', 'fig_e1.png'), dpi=150, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def fig_e2(S):
    from e2_sim import SUB
    data = {json.loads(l)['id']: json.loads(l) for l in open(os.path.join(ROOT, 'data', 'e2_case14.jsonl'), encoding='utf-8')}
    preds = {json.loads(l)['id']: json.loads(l) for l in open(os.path.join(ROOT, 'results', 'e2', 'pred_case14.jsonl'))}
    ids = sorted(i for i, r in data.items() if 70 <= r['rep'] < 74)           # the 40 records every method saw
    methods = [('D1_rule', 'D1 rule (SE)'), ('D5_gb_phys', 'D5 GB physics')]
    pr = {k: {i: preds[i][k] for i in ids} for k, _ in methods}
    for m, short in (('deepseekv4.1-flash-1017', 'DeepSeek'), ('glm5.3-flash', 'GLM'), ('sarvam-105b', 'Sarvam'),
                     ('qwen2.5:7b', 'Qwen 7B'), ('qwen2.5:3b', 'Qwen 3B'), ('qwen2.5:1.5b', 'Qwen 1.5B')):
        for wf in ('W1', 'W2', 'W3K'):
            f = os.path.join(ROOT, 'results', 'e2', f'llm_case14_{m.replace(":", "_")}__{wf}.jsonl')
            if not os.path.exists(f):
                continue
            rows = {json.loads(l)['id']: json.loads(l) for l in open(f, encoding='utf-8')}
            if all(i in rows for i in ids):
                k = f'{m}|{wf}'; methods.append((k, f'{short} {wf}')); pr[k] = {i: rows[i]['pred'] or 'NONE' for i in ids}
    from sklearn.metrics import f1_score
    y = [data[i]['label'] for i in ids]
    f1 = [f1_score(y, [pr[k][i] for i in ids], labels=['NORMAL', 'PHYSICAL_EVENT', 'DATA_QUALITY', 'CYBER'], average='macro',
                   zero_division=0) for k, _ in methods]
    fig, axs = plt.subplots(1, 2, figsize=(W2IN, 3.6), gridspec_kw={'width_ratios': [0.75, 1.6]})
    ax = axs[0]
    cols = ['#555555' if k.startswith('D') else WCOL['W1'] if k.endswith('W1') else WCOL['W2'] if k.endswith('W2') else OKABE[3]
            for k, _ in methods]
    ax.barh(range(len(methods)), f1, color=cols, height=0.65)
    ax.set_yticks(range(len(methods))); ax.set_yticklabels([n for _, n in methods]); ax.invert_yaxis()
    ax.set_xlabel('Macro-F1 (40 common records)'); ax.set_xlim(0, 1)
    lab(ax, '(a)', -0.5)
    ax = axs[1]
    Mx = np.array([[np.mean([pr[k][i] == data[i]['label'] for i in ids if data[i]['sub'] == s]) for s in SUB] for k, _ in methods])
    im = ax.imshow(Mx * 100, cmap='Greys', vmin=0, vmax=100, aspect='auto')
    ax.set_xticks(range(len(SUB))); ax.set_xticklabels([s.replace('_', ' ') for s in SUB], rotation=35, ha='right')
    ax.set_yticks(range(len(methods))); ax.set_yticklabels([n for _, n in methods]); ax.grid(False)
    for a in range(Mx.shape[0]):
        for b in range(Mx.shape[1]):
            ax.text(b, a, f'{100 * Mx[a, b]:.0f}', ha='center', va='center', fontsize=5.5, color='#111111',
                    bbox=dict(boxstyle='square,pad=0.08', fc='#FFFFFF', ec='none', alpha=0.75) if Mx[a, b] >= 0.55 else None)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label('Correct label (%)')
    lab(ax, '(b)', -0.25)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(ROOT, 'figures', 'fig_e2.pdf'), bbox_inches='tight', pad_inches=0.02)
    fig.savefig(os.path.join(ROOT, 'figures', 'fig_e2.png'), dpi=150, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


if __name__ == '__main__':
    S = json.load(open(os.path.join(ROOT, 'results', 'rev1_summary.json')))
    fig_e1(S); fig_e2(S)
