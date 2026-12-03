"""Evidence-map figure: technology labels per year, records per application, appraisal shares.
All values from results/lit_summary.json.  usage: python fig_lit.py"""
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'pdf.fonttype': 42, 'axes.grid': True, 'grid.alpha': 0.3, 'axes.axisbelow': True})
OKABE = ['#000000', '#E69F00', '#56B4E9', '#009E73', '#D55E00', '#CC79A7', '#0072B2']
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W2 = 190 / 25.4


def main():
    S = json.load(open(os.path.join(ROOT, 'results', 'lit_summary.json')))
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.7), gridspec_kw={'width_ratios': [0.95, 1.15, 0.95]})
    years = [y for y in S['by_year'] if int(y) >= 2023]
    techs = ['LLM (prompting / fine-tuning)', 'Agent / agentic', 'Retrieval-augmented', 'Foundation / time-series model',
             'Generative (GAN/VAE/diffusion)']
    short = ['LLM', 'Agent', 'RAG', 'Foundation', 'GAN/VAE/diff.']
    cols = [OKABE[6], OKABE[1], OKABE[3], OKABE[4], OKABE[5]]
    ax = axs[0]
    x = np.arange(len(years)); bottom = np.zeros(len(years))
    for i, t in enumerate(techs):
        v = np.array([S['tech_by_year'][t].get(y, 0) for y in years])
        ax.bar(x, v, 0.6, bottom=bottom, color=cols[i], label=short[i])
        bottom += v
    ax.set_xticks(x); ax.set_xticklabels([y if y != '2026' else '2026*' for y in years])
    ax.set_xlabel('Year (* to 30 Nov)')
    ax.set_ylabel('Technology labels\n(records may carry several)')
    ax.legend(frameon=False, loc='upper left', ncol=2, fontsize=6.5, columnspacing=0.8, handlelength=1.2); ax.set_ylim(0, 1850)
    ax.text(-0.30, 1.02, '(a)', transform=ax.transAxes, fontweight='bold')
    ax = axs[1]
    apps = [(k, v) for k, v in S['app'].items() if k != 'Other'][::-1]
    ax.barh(range(len(apps)), [v for _, v in apps], color=OKABE[2], height=0.65)
    SHORT = {'Operation / dispatch / OPF': 'Operation, OPF', 'Planning / design': 'Planning, design',
             'Knowledge / documents / QA': 'Knowledge, QA', 'Simulation / code generation': 'Simulation, code',
             'Maintenance / asset monitoring': 'Maintenance', 'Forecasting': 'Forecasting',
             'Fault diagnosis / protection': 'Fault, protection', 'Cybersecurity': 'Cybersecurity',
             'Markets / customers': 'Markets, customers', 'EV / storage / microgrid': 'EV, storage, microgrid'}
    ax.set_yticks(range(len(apps))); ax.set_yticklabels([SHORT.get(k, k) for k, _ in apps])
    ax.set_xlabel('Included records')
    ax.text(-0.45, 1.02, '(b)', transform=ax.transAxes, fontweight='bold')
    ax = axs[2]
    crit = [('baseline', 'Baseline'), ('physical', 'Solver\ncheck'), ('repro', 'Code or\ndata')]
    # revision: the 100-record full-text/abstract appraisal (results/appraisal2.json); both raters once rater B is in
    P = json.load(open(os.path.join(ROOT, 'results', 'appraisal2.json')))
    x = np.arange(3); w = 0.26
    for j, (b, name, col) in enumerate((('F', 'Full text', OKABE[0]), ('A', 'Abstract', OKABE[2]))):
        Q = P[f'basis_{b}']
        m = np.array([100 * Q[k]['share2'] for k, _ in crit])
        lo = np.array([100 * Q[k]['ci'][0] for k, _ in crit]); hi = np.array([100 * Q[k]['ci'][1] for k, _ in crit])
        ax.bar(x + (j - 1) * w, m, w, color=col, label=f'{name} (n = {Q["n"]})',
               yerr=[m - lo, hi - m], capsize=2, error_kw={'lw': 0.8, 'ecolor': '#444444'})
    a = [100 * S[f'core_auto_{k}_2'] for k, _ in crit]
    ax.bar(x + w, a, w, color=OKABE[1], label=f'Scripted (n = {S["n_core"]})')
    ax.set_xticks(x); ax.set_xticklabels([c for _, c in crit])
    ax.set_ylabel('Share of core studies (%)'); ax.set_ylim(0, 132); ax.set_yticks(range(0, 101, 20))
    ax.legend(frameon=False, loc='upper right', fontsize=6.5)
    ax.text(-0.30, 1.02, '(c)', transform=ax.transAxes, fontweight='bold')
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(ROOT, 'figures', 'fig_lit.pdf'), bbox_inches='tight', pad_inches=0.02)
    fig.savefig(os.path.join(ROOT, 'figures', 'fig_lit.png'), dpi=150, bbox_inches='tight', pad_inches=0.02)


if __name__ == '__main__':
    main()
