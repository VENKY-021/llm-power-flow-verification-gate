"""Result figures for E1 and E2; values read from results/e1_summary.json, results/e2_summary.json and the
per-record files.  usage: python fig_results.py"""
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
MODELS = ['qwen2.5:1.5b', 'qwen2.5:3b', 'qwen2.5:7b', 'llama3.2:3b']
MN = {'qwen2.5:1.5b': 'Qwen 1.5B', 'qwen2.5:3b': 'Qwen 3B', 'qwen2.5:7b': 'Qwen 7B', 'llama3.2:3b': 'Llama 3B'}
MCOL = {'qwen2.5:1.5b': OKABE[2], 'qwen2.5:3b': OKABE[6], 'qwen2.5:7b': OKABE[0], 'llama3.2:3b': OKABE[5]}
WCOL = {'W1': OKABE[1], 'W2': OKABE[2], 'W3': OKABE[0]}
CASES = ['case14', 'case30', 'case39', 'case118']
NBUS = {'case14': 14, 'case30': 30, 'case39': 39, 'case118': 118}


def lab(ax, s, x=-0.16):
    ax.text(x, 1.03, s, transform=ax.transAxes, fontweight='bold')


def fig_e1():
    S = json.load(open(os.path.join(ROOT, 'results', 'e1_summary.json')))['summary']['cells']
    fig, axs = plt.subplots(1, 3, figsize=(W2IN, 2.6), gridspec_kw={'width_ratios': [1.1, 1.1, 1.0]})
    ax = axs[0]
    ms = [m for m in MODELS if any(f'{m}|{w}' in S for w in ('W1', 'W2', 'W3'))]
    x = np.arange(len(ms)); w = 0.26
    for j, wf in enumerate(('W1', 'W2', 'W3')):
        v, xs = [], []
        for i, m in enumerate(ms):
            c = S.get(f'{m}|{wf}')
            if c is None:
                continue
            xs.append(i + (j - 1) * w); v.append(100 * float(np.mean(list(c['field_acc'].values()))))
        ax.bar(xs, v, w, color=WCOL[wf], label=wf)
    ax.set_xticks(x); ax.set_xticklabels([MN[m].replace(' ', '\n') for m in ms])
    ax.set_ylabel('Reported quantities correct (%)'); ax.set_ylim(0, 105)
    ax.legend(frameon=False, loc='upper left', ncol=3)
    lab(ax, '(a)')
    ax = axs[1]
    for i, m in enumerate(ms):
        for j, wf in enumerate(('W2', 'W3')):
            c = S.get(f'{m}|{wf}')
            if c is None:
                continue
            xx = i + (j - 0.5) * 0.36
            cr, se = 100 * c['correct_rate'], 100 * c['silent_error_rate']
            nd = 100 - cr - se
            ax.bar(xx, cr, 0.34, color=OKABE[3], label='Correct' if i == 0 and j == 0 else None)
            ax.bar(xx, se, 0.34, bottom=cr, color=OKABE[4], label='Silent error' if i == 0 and j == 0 else None)
            ax.bar(xx, nd, 0.34, bottom=cr + se, color='#CCCCCC', label='No answer / escalated' if i == 0 and j == 0 else None)
            ax.text(xx, 101, wf[1], ha='center', va='bottom', fontsize=6)
    ax.set_xticks(np.arange(len(ms))); ax.set_xticklabels([MN[m].replace(' ', '\n') for m in ms])
    ax.text(0.99, 0.995, 'bar label: workflow W2 or W3', transform=ax.transAxes, ha='right', va='top', fontsize=5.8)
    ax.set_ylabel('Share of tasks (%)'); ax.set_ylim(0, 118)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=6.5)
    lab(ax, '(b)')
    ax = axs[2]
    for m in ms:
        for wf, ls in (('W2', '--'), ('W3', '-')):
            c = S.get(f'{m}|{wf}')
            if c is None:
                continue
            xs = [NBUS[k] for k in CASES if c['silent_by_case'].get(k) is not None]
            ys = [100 * c['silent_by_case'][k] for k in CASES if c['silent_by_case'].get(k) is not None]
            ax.plot(xs, ys, ls, color=MCOL[m], marker='o' if wf == 'W3' else 's', ms=3,
                    label=f'{MN[m]} {wf}')
    ax.set_xscale('log'); ax.set_xticks([14, 30, 39, 118]); ax.set_xticklabels(['14', '30', '39', '118'])
    ax.minorticks_off()
    ax.set_xlabel('Test system size (buses)'); ax.set_ylabel('Silent errors (% of tasks)'); ax.set_ylim(-5, 105)
    ax.legend(frameon=False, fontsize=6, loc='center left', bbox_to_anchor=(1.0, 0.5))
    lab(ax, '(c)')
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(ROOT, 'figures', 'fig_e1.pdf'), bbox_inches='tight', pad_inches=0.02)
    fig.savefig(os.path.join(ROOT, 'figures', 'fig_e1.png'), dpi=150, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def fig_e2():
    import e2_llm
    from e2_sim import SUB
    S = json.load(open(os.path.join(ROOT, 'results', 'e2_summary.json')))['summary']
    data = {json.loads(l)['id']: json.loads(l) for l in open(os.path.join(ROOT, 'data', 'e2_case14.jsonl'), encoding='utf-8')}
    preds = {json.loads(l)['id']: json.loads(l) for l in open(os.path.join(ROOT, 'results', 'e2', 'pred_case14.jsonl'))}
    ids = sorted(i for i, r in data.items() if r['rep'] in e2_llm.REPS)
    methods = [('D1_rule', 'D1 rule (SE)'), ('D3_rf_raw', 'D3 RF raw'), ('D4_mlp_raw', 'D4 MLP raw'), ('D5_gb_phys', 'D5 GB physics')]
    pr = {k: {i: preds[i][k] for i in ids} for k, _ in methods}
    for m in MODELS:
        for wf in ('W1', 'W2', 'W3'):
            f = os.path.join(ROOT, 'results', 'e2', f'llm_case14_{m.replace(":", "_")}__{wf}.jsonl')
            if os.path.exists(f):
                rows = {json.loads(l)['id']: json.loads(l) for l in open(f, encoding='utf-8')}
                if all(i in rows for i in ids):
                    k = f'{m}|{wf}'
                    methods.append((k, f'{MN[m]} {wf}'))
                    pr[k] = {i: rows[i]['pred'] or 'NONE' for i in ids}
    fig, axs = plt.subplots(1, 2, figsize=(W2IN, 3.0), gridspec_kw={'width_ratios': [0.8, 1.6]})
    ax = axs[0]
    f1 = []
    for k, n in methods:
        f1.append(S['llm'][k]['macro_f1'] if k in S['llm'] else np.nan)
    cols = ['#555555' if k == 'D1_rule' else '#AAAAAA' if k.startswith('D') else WCOL[k.split('|')[1]] for k, _ in methods]
    ax.barh(range(len(methods)), f1, color=cols, height=0.65)
    ax.set_yticks(range(len(methods))); ax.set_yticklabels([n for _, n in methods]); ax.invert_yaxis()
    ax.set_xlabel('Macro-F1 (40 records, IEEE 14-bus)'); ax.set_xlim(0, 1)
    lab(ax, '(a)', -0.55)
    ax = axs[1]
    M = np.array([[np.mean([pr[k][i] == data[i]['label'] for i in ids if data[i]['sub'] == s]) for s in SUB] for k, _ in methods])
    im = ax.imshow(M * 100, cmap='Greys', vmin=0, vmax=100, aspect='auto')
    ax.set_xticks(range(len(SUB))); ax.set_xticklabels([s.replace('_', ' ') for s in SUB], rotation=35, ha='right')
    ax.set_yticks(range(len(methods))); ax.set_yticklabels([n for _, n in methods])
    ax.grid(False)
    for a in range(M.shape[0]):
        for b in range(M.shape[1]):
            ax.text(b, a, f'{100 * M[a, b]:.0f}', ha='center', va='center', fontsize=6,
                    color='#111111' if M[a, b] < 0.55 else '#F2F2F2' if False else '#111111',
                    bbox=dict(boxstyle='square,pad=0.1', fc='#FFFFFF', ec='none', alpha=0.75) if M[a, b] >= 0.55 else None)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label('Correct label (%)')
    lab(ax, '(b)', -0.30)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(ROOT, 'figures', 'fig_e2.pdf'), bbox_inches='tight', pad_inches=0.02)
    fig.savefig(os.path.join(ROOT, 'figures', 'fig_e2.png'), dpi=150, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


if __name__ == '__main__':
    fig_e1(); fig_e2()
