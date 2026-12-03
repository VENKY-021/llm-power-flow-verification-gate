"""Conceptual figures: taxonomy, workflow framework and PRISMA flow (counts read from results/lit_prisma.json).
usage: python fig_diagrams.py"""
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

mpl.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42})
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, 'figures')
W2 = 190 / 25.4
TINT = {'base': '#E8E8E8', 'pred': '#DCEBF7', 'phys': '#DFF0E6', 'gen': '#FCEBD5', 'agent': '#F6DDE9', 'gate': '#FFF4C2',
        'human': '#E6E1F2', 'sup': '#F2F2F2'}


def box(ax, x, y, w, h, text, fc, ec='#333333', fs=7.5, bold=False, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.004,rounding_size=0.01', fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal',
            color='#111111', linespacing=1.15)


def arrow(ax, p, q, color='#333333', style='-|>', lw=0.9, ls='-', rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=8, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.pdf'), bbox_inches='tight', pad_inches=0.02)
    fig.savefig(os.path.join(FIG, name + '.png'), dpi=150, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def taxonomy():
    fig, ax = plt.subplots(figsize=(W2, 3.5))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    L = [('Conventional numerical engineering\npower flow, OPF, state estimation, stability, protection\n(MATPOWER, pandapower, PSS/E, PowerFactory)', 'base'),
         ('Predictive machine and deep learning\nforecasting, classification, condition monitoring,\nreinforcement learning for control', 'pred'),
         ('Physics-informed learning\nequation residuals in training, physics-guided features,\nconstrained optimisation', 'phys'),
         ('Generative models and large language models\ntext and code generation, retrieval-augmented generation,\ntime-series foundation models', 'gen'),
         ('Intelligent agents\nplanning, tool calling, multi-step execution,\nmulti-agent coordination', 'agent')]
    x0, w, h, gap, y = 0.01, 0.58, 0.16, 0.03, 0.02
    ys = []
    for t, c in L:
        box(ax, x0, y, w, h, t, TINT[c])
        ys.append(y)
        y += h + gap
    for i in range(len(ys) - 1):
        arrow(ax, (x0 + w / 2, ys[i] + h), (x0 + w / 2, ys[i + 1]), style='<|-|>', lw=0.7)
    gx, gw = 0.64, 0.17
    box(ax, gx, ys[3], gw, ys[4] + h - ys[3], 'Physical\nverification gate\n(re-solve, limits,\nbalance)', TINT['gate'])
    box(ax, gx, ys[1], gw, ys[2] + h - ys[1], 'Engineer\n(approval,\naccountability)', TINT['human'])
    box(ax, gx, ys[0], gw, h, 'Independent\nre-computation', TINT['base'])
    arrow(ax, (x0 + w, ys[4] + h / 2), (gx, ys[4] + h / 2))
    arrow(ax, (x0 + w, ys[3] + h / 2), (gx, ys[3] + h / 2))
    arrow(ax, (gx + gw / 2, ys[3]), (gx + gw / 2, ys[2] + h))
    arrow(ax, (x0 + w, ys[0] + h / 2), (gx, ys[0] + h / 2), ls='--')
    sx, sw = 0.85, 0.14
    box(ax, sx, ys[0], sw, ys[4] + h - ys[0], 'Supporting\ntechnologies\n\ndigital twins\n\nedge and cloud\ncomputing\n\nGPUs\n\nsecure data\ninfrastructure', TINT['sup'])
    save(fig, 'fig_taxonomy')


def framework():
    fig, ax = plt.subplots(figsize=(W2, 3.6))
    ax.set_xlim(0, 1); ax.set_ylim(-0.10, 1); ax.axis('off')
    box(ax, 0.0, 0.36, 0.13, 0.28, 'Engineering\ntask\n(network data,\nmodifications\nor measure-\nments)', TINT['base'])
    rows = [(0.82, 'W0  Conventional\nscript', TINT['base']), (0.60, 'W1  LLM alone', TINT['gen']),
            (0.36, 'W2  LLM + tools', TINT['agent']), (0.10, 'W3  LLM + tools\n+ gate', TINT['agent'])]
    for y, t, c in rows:
        box(ax, 0.175, y, 0.16, 0.12, t, c, bold=True, fs=7)
        arrow(ax, (0.13, 0.50), (0.18, y + 0.06))
    box(ax, 0.38, 0.82, 0.25, 0.12, 'Solver run and fixed rules\n(pandapower, state estimation)', TINT['base'])
    arrow(ax, (0.33, 0.88), (0.38, 0.88)); arrow(ax, (0.63, 0.88), (0.80, 0.88))
    box(ax, 0.38, 0.60, 0.25, 0.12, 'Answer from reasoning\non data in the prompt', TINT['gen'])
    arrow(ax, (0.33, 0.66), (0.38, 0.66)); arrow(ax, (0.63, 0.66), (0.80, 0.66))
    box(ax, 0.38, 0.36, 0.25, 0.12, 'Code or tool call (Python\nsandbox or residual tests)', TINT['agent'])
    arrow(ax, (0.33, 0.42), (0.38, 0.42)); arrow(ax, (0.63, 0.42), (0.80, 0.42))
    arrow(ax, (0.47, 0.36), (0.27, 0.36), ls='--', rad=-0.45)
    ax.text(0.50, 0.29, 'execution error fed back', fontsize=7, ha='left', color='#333333')
    box(ax, 0.38, 0.08, 0.11, 0.16, 'Code or\ntool call', TINT['agent'])
    box(ax, 0.53, 0.05, 0.15, 0.22, 'Gate:\nconvergence,\nspecification,\nlimits, balance,\nconsistency', TINT['gate'])
    arrow(ax, (0.33, 0.16), (0.38, 0.16)); arrow(ax, (0.49, 0.16), (0.53, 0.16))
    arrow(ax, (0.68, 0.22), (0.80, 0.22)); ax.text(0.74, 0.235, 'pass', fontsize=7, ha='center')
    arrow(ax, (0.60, 0.05), (0.435, 0.08), ls='--', rad=-0.55)
    ax.text(0.515, -0.09, 'violations fed back (same call budget)', fontsize=7, ha='center', color='#333333')
    arrow(ax, (0.68, 0.09), (0.80, 0.09)); ax.text(0.74, 0.105, 'budget spent', fontsize=7, ha='center')
    box(ax, 0.80, 0.01, 0.19, 0.15, 'Escalated to the\nengineer (no answer\ndelivered)', TINT['human'])
    box(ax, 0.80, 0.19, 0.19, 0.77, 'Delivered answer\n\ngraded against the\nW0 reference:\n\ncorrect, or\nsilent error', '#FAFAFA')
    save(fig, 'fig_framework')


def prisma():
    P = json.load(open(os.path.join(ROOT, 'results', 'lit_prisma.json')))
    C = json.load(open(os.path.join(ROOT, 'results', 'lit_screen_check.json')))
    A2 = json.load(open(os.path.join(ROOT, 'results', 'appraisal2.json')))
    ex = P['excluded_screening']
    off = [v for k, v in ex.items() if k.startswith('off-scope')][0]
    f = lambda n: f'{n:,}'
    fig, ax = plt.subplots(figsize=(W2 * 0.85, 3.7))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    X, Wm, H = 0.02, 0.50, 0.13
    main = [(0.86, f'Records identified in OpenAlex\n(title and abstract query, 2019 to Nov 2026)\nn = {f(P["identified"])}'),
            (0.665, f'Records after duplicate removal\nn = {f(P["identified"] - P["duplicates_removed"])}'),
            (0.47, f'Records screened (title and abstract)\nn = {f(P["screened"])}'),
            (0.275, f'Records included in the evidence map\nn = {f(P["included"])}'),
            (0.06, f'Empirical core set (generative or agentic AI\nin the title, evaluation reported) n = {f(C["core_n"])};\ntwo-rater appraisal sample n = {A2["n"]}')]
    for y, t in main:
        box(ax, X, y, Wm, H, t, '#F4F4F4')
    for i in range(len(main) - 1):
        arrow(ax, (X + Wm / 2, main[i][0]), (X + Wm / 2, main[i + 1][0] + H))
    SX, SW = 0.565, 0.43
    side = [(0.665, f'Duplicates removed\nn = {P["duplicates_removed"]}'),
            (0.47, f'Removed before screening (retracted,\nnon-article, non-English, no abstract)\nn = {list(P["removed_before_screening"].values())[0]}'),
            (0.275, f'Excluded at screening:\nnot an electric power application, n = {ex.get("not an electric power system application", 0)}\n'
                    f'off-scope use of "power", n = {off}\nAI technology not central, n = {ex.get("generative/LLM/agent technology not central", 0)}')]
    for y, t in side:
        hh = 0.17 if 'Excluded' in t else H
        yy = y - (hh - H) / 2
        box(ax, SX, yy, SW, hh, t, '#FFFFFF')
        arrow(ax, (X + Wm, y + H / 2), (SX, y + H / 2))
    save(fig, 'fig_prisma')


def band(ax, y, h, label, head, body, items, lw_lab=0.135, item_fc='#FFFFFF', arrows=False):
    """Full-width band: tinted label block on the left, cards to the right (dark text only)."""
    ax.add_patch(FancyBboxPatch((0.005, y), 0.99, h, boxstyle='round,pad=0.003,rounding_size=0.008', fc=body, ec='#666666', lw=0.8))
    ax.add_patch(FancyBboxPatch((0.005, y), lw_lab, h, boxstyle='round,pad=0.003,rounding_size=0.008', fc=head, ec='#666666', lw=0.8))
    ax.text(0.005 + lw_lab / 2, y + h / 2, label, ha='center', va='center', fontsize=7.6, fontweight='bold', linespacing=1.15)
    n = len(items)
    x0, gap = 0.005 + lw_lab + 0.010, 0.010 if not arrows else 0.020
    cw = (0.995 - 0.008 - x0 - gap * (n - 1)) / n
    for i, it in enumerate(items):
        h1, h2 = it[0], it[1]
        fc = it[2] if len(it) > 2 else item_fc
        cx = x0 + i * (cw + gap)
        ax.add_patch(FancyBboxPatch((cx, y + 0.008), cw, h - 0.016, boxstyle='round,pad=0.002,rounding_size=0.006',
                                    fc=fc, ec='#999999', lw=0.6))
        ax.text(cx + cw / 2, y + h * 0.68, h1, ha='center', va='center', fontsize=6.9, fontweight='bold', linespacing=1.05)
        ax.text(cx + cw / 2, y + h * 0.33, h2, ha='center', va='center', fontsize=6.3, color='#222222', linespacing=1.1)
        if arrows and i < n - 1:
            arrow(ax, (cx + cw + 0.002, y + h / 2), (cx + cw + gap - 0.002, y + h / 2), lw=0.8)


def overview():
    fig, ax = plt.subplots(figsize=(W2, 7.5))
    ax.set_xlim(0, 1); ax.set_ylim(0.105, 1); ax.axis('off')
    box(ax, 0.03, 0.955, 0.94, 0.042, 'Overall research framework: systematic review and controlled comparative assessment of generative AI,\n'
        'intelligent agents and computational tools for power system engineering', '#D9E2F3', fs=7.8, bold=True)
    H = 0.095
    ys = [0.845, 0.735, 0.540, 0.430, 0.320]
    band(ax, ys[0], H, 'Research\ninputs', '#D9E2F3', '#F3F6FB',
         [('Literature', 'OpenAlex, 2019 to Nov 2026;\n3,347 records, PRISMA 2020'),
          ('Power-system models', 'IEEE 14-, 30-, 39- and\n118-bus pandapower cases'),
          ('Measurements', 'simulated PMU and\nSCADA snapshots'),
          ('Standards and incidents', 'NERC CIP, IEC 62443,\nIEC 62351, NIST')])
    band(ax, ys[1], H, 'AI and\ncomputational\ntechnologies', '#E4DCF2', '#F7F4FB',
         [('Machine and deep\nlearning', 'random forest, MLP,\ngradient boosting'),
          ('Physics-informed AI', 'network equations and\nresidual features'),
          ('Generative AI (LLMs)', 'Qwen2.5 1.5B, 3B, 7B;\nLlama 3.2 3B (local)'),
          ('Intelligent agents', 'tool calling, code\nexecution, correction'),
          ('Solvers', 'pandapower power\nflow, WLS estimation')])
    # applications band (two rows of tiles) and cyber-physical environment
    ya, ha = 0.555 + 0.085, 0.19
    ya = ys[1] - 0.01 - ha
    ax.add_patch(FancyBboxPatch((0.005, ya), 0.99, ha, boxstyle='round,pad=0.003,rounding_size=0.008', fc='#F3F6FB', ec='#666666', lw=0.8))
    ax.add_patch(FancyBboxPatch((0.005, ya), 0.135, ha, boxstyle='round,pad=0.003,rounding_size=0.008', fc='#D9E2F3', ec='#666666', lw=0.8))
    ax.text(0.0725, ya + ha / 2, 'Applications\nand cyber-\nphysical\nenvironment', ha='center', va='center', fontsize=7.6, fontweight='bold', linespacing=1.15)
    tiles = [('Renewable\ngeneration', 'solar, wind,\nhydro, storage', '#DFF0E6'),
             ('Conventional\ngeneration', 'coal, gas,\nnuclear', '#FCEBD5'),
             ('Transmission,\ndistribution', 'power flow, state\nestimation', '#DCEBF7'),
             ('Faults and\nprotection', 'detection,\nlocation', '#F9DEDC'),
             ('Cyber-physical\nsecurity', 'attack detection,\ndual use of AI', '#E6E1F2'),
             ('Engineering\nautomation', 'code, simulation,\ndocumentation', '#DDF1F5')]
    x0 = 0.15; tw = (0.987 - x0 - 5 * 0.008) / 6
    for i, (h1, h2, c) in enumerate(tiles):
        tx = x0 + i * (tw + 0.008)
        ax.add_patch(FancyBboxPatch((tx, ya + 0.098), tw, 0.083, boxstyle='round,pad=0.002,rounding_size=0.006', fc=c, ec='#999999', lw=0.6))
        ax.text(tx + tw / 2, ya + 0.155, h1, ha='center', va='center', fontsize=6.7, fontweight='bold', linespacing=1.05)
        ax.text(tx + tw / 2, ya + 0.117, h2, ha='center', va='center', fontsize=6.2, color='#222222', linespacing=1.05)
    chain = ['Generation', 'Transmission', 'Substation', 'Distribution', 'End users']
    cw = (0.987 - x0 - 4 * 0.02) / 5
    for i, t in enumerate(chain):
        cx = x0 + i * (cw + 0.02)
        ax.add_patch(FancyBboxPatch((cx, ya + 0.052), cw, 0.035, boxstyle='round,pad=0.002,rounding_size=0.005', fc='#FFF4C2', ec='#999999', lw=0.6))
        ax.text(cx + cw / 2, ya + 0.0695, t, ha='center', va='center', fontsize=6.7)
        if i < 4:
            arrow(ax, (cx + cw + 0.002, ya + 0.0695), (cx + cw + 0.018, ya + 0.0695), lw=0.7)
    box(ax, x0, ya + 0.010, 0.987 - x0, 0.033, 'SCADA, EMS, DMS, PMU, IED, PLC, IoT: monitoring, control and data acquisition', '#FFFFFF', fs=6.7)
    band(ax, ys[3] - 0.0, H, 'Evaluation and\ncomparative\nassessment', '#DFF0E6', '#F4FAF6',
         [('Evidence appraisal', 'baselines, solver\nchecks, code release'),
          ('Four workflows', 'W0 script, W1 LLM,\nW2 tools, W3 gate'),
          ('E1 power flow', '24 randomised tasks,\nfour test systems'),
          ('E2 discrimination', 'faults, data problems,\ncyber anomalies'),
          ('Statistics', 'Wilson, McNemar,\npaired bootstrap')])
    band(ax, ys[4], H, 'Research\noutcomes', '#E4DCF2', '#F7F4FB',
         [('Evidence map', 'trends, applications,\nreliability appraisal'),
          ('Comparison', 'effect of tools and\ngate, same tasks'),
          ('Dual use of AI', 'threat evidence,\ndefences, standards'),
          ('Verified workflow', 'physics gate and\nhuman escalation'),
          ('Research road map', 'short-, medium- and\nlong-term directions')])
    band(ax, 0.195, 0.11, 'Research\nmethodology\n(workflow)', '#D9E2F3', '#F3F6FB',
         [('(1) Search', 'OpenAlex query,\n1 Dec 2026'), ('(2) Screening', 'PRISMA 2020,\nmanual check'),
          ('(3) Coding', 'technologies,\napplications'), ('(4) Experiments', 'E1, E2 with\nlocal models'),
          ('(5) Verification', 'physics gate,\nescalation'), ('(6) Synthesis', 'limits and\nroad map')], arrows=True)
    for ya_, yb_ in ((ys[0], ys[1] + H), (ys[1], ya + ha), (ya, ys[3] + H), (ys[3], ys[4] + H), (ys[4], 0.305)):
        arrow(ax, (0.565, ya_), (0.565, yb_), lw=1.0)
    box(ax, 0.30, 0.115, 0.40, 0.045, 'Feedback and continuous improvement', '#E4DCF2', fs=7.6, bold=True)
    arrow(ax, (0.02, 0.195), (0.02, 0.1375), style='-', lw=0.8); arrow(ax, (0.02, 0.1375), (0.30, 0.1375), lw=0.8)
    arrow(ax, (0.98, 0.195), (0.98, 0.1375), style='-', lw=0.8); arrow(ax, (0.98, 0.1375), (0.70, 0.1375), lw=0.8)
    save(fig, 'fig_overview')


if __name__ == '__main__':
    taxonomy(); framework(); prisma()   # Fig. 1 is drawn by fig_overview.py
