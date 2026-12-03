"""Fig. 1: overall research framework with vector icons (drawn with matplotlib patches; no raster images,
no white text). usage: python fig_overview.py"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge, Arc

mpl.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'pdf.fonttype': 42})
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H = 190 / 25.4, 8.75
INK = '#2B2B2B'
C = {'blue': '#D9E2F3', 'blueb': '#F3F6FB', 'purple': '#E4DCF2', 'purpleb': '#F7F4FB', 'green': '#DFF0E6',
     'greenb': '#F4FAF6', 'yellow': '#FFF4C2', 'orange': '#FCEBD5', 'red': '#F9DEDC', 'teal': '#DDF1F5'}
ACC = {'blue': '#3B6FB6', 'purple': '#7A52B3', 'green': '#2E8B57', 'orange': '#D9822B', 'red': '#C0392B', 'teal': '#1F8A9E',
       'gray': '#555555'}


# ------------------------------------------------------------------ icons (drawn in a unit square, equal aspect)
def ic_doc(a, c):
    a.add_patch(Polygon([[.22, .08], [.22, .92], [.62, .92], [.78, .76], [.78, .08]], fc='white', ec=c, lw=1))
    a.add_patch(Polygon([[.62, .92], [.62, .76], [.78, .76]], fc=c, ec=c, lw=.8))
    for y in (.62, .5, .38, .26):
        a.plot([.32, .68], [y, y], color=c, lw=1)


def ic_db(a, c):
    for y in (.18, .42, .66):
        a.add_patch(Rectangle((.2, y), .6, .2, fc='white', ec=c, lw=1))
        a.add_patch(Arc((.5, y + .2), .6, .16, theta1=0, theta2=360, ec=c, lw=1))
    a.add_patch(Arc((.5, .18), .6, .16, theta1=180, theta2=360, ec=c, lw=1))


def ic_gear(a, c):
    for k in range(8):
        t = k * np.pi / 4
        a.add_patch(Rectangle((.5 + .33 * np.cos(t) - .07, .5 + .33 * np.sin(t) - .07), .14, .14, angle=np.degrees(t),
                              rotation_point='center', fc=c, ec=c))
    a.add_patch(Circle((.5, .5), .3, fc='white', ec=c, lw=1.4))
    a.add_patch(Circle((.5, .5), .11, fc='white', ec=c, lw=1.2))


def ic_book(a, c):
    a.add_patch(Rectangle((.22, .1), .56, .8, fc='white', ec=c, lw=1))
    a.add_patch(Rectangle((.22, .1), .1, .8, fc=c, ec=c, lw=.8))
    for y in (.68, .55, .42):
        a.plot([.4, .7], [y, y], color=c, lw=1)


def ic_network(a, c):
    P = [(.5, .82), (.2, .5), (.8, .5), (.35, .18), (.65, .18)]
    for i, j in ((0, 1), (0, 2), (1, 3), (2, 4), (1, 2), (3, 4)):
        a.plot([P[i][0], P[j][0]], [P[i][1], P[j][1]], color=c, lw=1)
    for p in P:
        a.add_patch(Circle(p, .08, fc='white', ec=c, lw=1.2))


def ic_atom(a, c):
    for ang in (0, 60, 120):
        a.add_patch(mpl.patches.Ellipse((.5, .5), .86, .3, angle=ang, fc='none', ec=c, lw=1))
    a.add_patch(Circle((.5, .5), .08, fc=c, ec=c))


def ic_chat(a, c):
    a.add_patch(FancyBboxPatch((.12, .3), .76, .52, boxstyle='round,pad=0,rounding_size=.12', fc='white', ec=c, lw=1.2))
    a.add_patch(Polygon([[.28, .3], [.24, .12], [.44, .3]], fc='white', ec=c, lw=1.2))
    a.plot([.29, .44], [.3, .3], color='white', lw=1.6)
    for x in (.32, .5, .68):
        a.add_patch(Circle((x, .56), .05, fc=c, ec=c))


def ic_robot(a, c):
    a.add_patch(FancyBboxPatch((.2, .18), .6, .5, boxstyle='round,pad=0,rounding_size=.1', fc='white', ec=c, lw=1.2))
    a.add_patch(Circle((.38, .45), .07, fc=c)); a.add_patch(Circle((.62, .45), .07, fc=c))
    a.plot([.4, .6], [.28, .28], color=c, lw=1.2)
    a.plot([.5, .5], [.68, .82], color=c, lw=1.2); a.add_patch(Circle((.5, .85), .05, fc=c))


def ic_cube(a, c):
    a.add_patch(Polygon([[.5, .9], [.85, .7], [.5, .5], [.15, .7]], fc='white', ec=c, lw=1.1))
    a.add_patch(Polygon([[.15, .7], [.5, .5], [.5, .1], [.15, .3]], fc='white', ec=c, lw=1.1))
    a.add_patch(Polygon([[.85, .7], [.5, .5], [.5, .1], [.85, .3]], fc='white', ec=c, lw=1.1))


def ic_wind(a, c):
    a.plot([.42, .42], [.08, .62], color=c, lw=1.6)
    for t in (90, 210, 330):
        r = np.radians(t)
        a.add_patch(Polygon([[.42, .62], [.42 + .32 * np.cos(r - .15), .62 + .32 * np.sin(r - .15)],
                             [.42 + .32 * np.cos(r + .08), .62 + .32 * np.sin(r + .08)]], fc=c, ec=c, lw=.6))
    a.add_patch(Circle((.42, .62), .04, fc='white', ec=c))
    a.add_patch(Polygon([[.55, .08], [.62, .32], [.95, .32], [.88, .08]], fc='white', ec=c, lw=1))
    a.plot([.715, .785], [.08, .32], color=c, lw=.8); a.plot([.585, .915], [.2, .2], color=c, lw=.8)


def ic_factory(a, c):
    a.add_patch(Polygon([[.1, .1], [.1, .5], [.35, .35], [.35, .5], [.6, .35], [.6, .5], [.9, .5], [.9, .1]], fc='white', ec=c, lw=1.1))
    a.add_patch(Rectangle((.7, .5), .1, .3, fc='white', ec=c, lw=1.1))
    for k, y in enumerate((.86, .93)):
        a.add_patch(Circle((.75 + .04 * k, y), .045, fc=c, ec=c, alpha=.5))


def ic_tower(a, c):
    a.plot([.5, .25], [.92, .08], color=c, lw=1.2); a.plot([.5, .75], [.92, .08], color=c, lw=1.2)
    for y, w in ((.72, .34), (.52, .42)):
        a.plot([.5 - w, .5 + w], [y, y], color=c, lw=1.2)
    a.plot([.32, .68], [.3, .3], color=c, lw=1); a.plot([.32, .62], [.3, .55], color=c, lw=.7); a.plot([.68, .38], [.3, .55], color=c, lw=.7)


def ic_bolt(a, c):
    a.add_patch(Polygon([[.5, .92], [.06, .12], [.94, .12]], fc='white', ec=c, lw=1.2, joinstyle='round'))
    a.add_patch(Polygon([[.54, .74], [.38, .44], [.5, .44], [.44, .22], [.62, .52], [.5, .52]], fc=c, ec=c, lw=.5))


def ic_shield(a, c):
    a.add_patch(Polygon([[.5, .92], [.86, .78], [.8, .38], [.5, .08], [.2, .38], [.14, .78]], fc='white', ec=c, lw=1.2))
    a.add_patch(Rectangle((.37, .3), .26, .2, fc=c, ec=c))
    a.add_patch(Arc((.5, .5), .18, .22, theta1=0, theta2=180, ec=c, lw=1.4))


def ic_monitor(a, c):
    a.add_patch(Rectangle((.12, .32), .76, .52, fc='white', ec=c, lw=1.2))
    a.plot([.5, .5], [.32, .18], color=c, lw=1.2); a.plot([.32, .68], [.16, .16], color=c, lw=1.4)
    ic_gear_small(a, c, .5, .58, .12)


def ic_gear_small(a, c, x, y, r):
    for k in range(8):
        t = k * np.pi / 4
        a.add_patch(Circle((x + r * np.cos(t), y + r * np.sin(t)), r * .32, fc=c, ec=c))
    a.add_patch(Circle((x, y), r * .9, fc='white', ec=c, lw=1))


def ic_bars(a, c):
    for i, h in enumerate((.3, .5, .72)):
        a.add_patch(Rectangle((.18 + i * .24, .12), .16, h, fc='white', ec=c, lw=1.2))
    a.plot([.1, .9], [.12, .12], color=c, lw=1.2)


def ic_scales(a, c):
    a.plot([.5, .5], [.12, .82], color=c, lw=1.3); a.plot([.18, .82], [.72, .72], color=c, lw=1.3)
    a.plot([.32, .68], [.12, .12], color=c, lw=1.4)
    for x in (.18, .82):
        a.plot([x, x - .12], [.72, .42], color=c, lw=.8); a.plot([x, x + .12], [.72, .42], color=c, lw=.8)
        a.add_patch(Wedge((x, .42), .14, 180, 360, fc=c, ec=c))


def ic_checkshield(a, c):
    ic_shield_outline(a, c)
    a.plot([.32, .46, .7], [.5, .34, .66], color=c, lw=1.8)


def ic_shield_outline(a, c):
    a.add_patch(Polygon([[.5, .92], [.86, .78], [.8, .38], [.5, .08], [.2, .38], [.14, .78]], fc='white', ec=c, lw=1.2))


def ic_clipboard(a, c):
    a.add_patch(Rectangle((.22, .08), .56, .78, fc='white', ec=c, lw=1.2))
    a.add_patch(Rectangle((.38, .8), .24, .1, fc=c, ec=c))
    for y in (.62, .46, .3):
        a.add_patch(Rectangle((.3, y - .04), .08, .08, fc='none', ec=c, lw=.8)); a.plot([.44, .7], [y, y], color=c, lw=1)


def ic_target(a, c):
    for r in (.4, .27, .14):
        a.add_patch(Circle((.46, .46), r, fc='white', ec=c, lw=1.1))
    a.add_patch(FancyArrowPatch((.9, .9), (.48, .48), arrowstyle='-|>', mutation_scale=7, color=c, lw=1.2))


def ic_layers(a, c):
    for k, y in enumerate((.18, .38, .58)):
        a.add_patch(Polygon([[.5, y + .28], [.9, y + .14], [.5, y], [.1, y + .14]], fc='white', ec=c, lw=1.1))


def ic_hier(a, c):
    a.add_patch(Rectangle((.38, .66), .24, .2, fc='white', ec=c, lw=1.1))
    for x in (.1, .38, .66):
        a.add_patch(Rectangle((x, .12), .24, .2, fc='white', ec=c, lw=1.1))
    a.plot([.5, .5], [.66, .46], color=c, lw=1); a.plot([.22, .78], [.46, .46], color=c, lw=1)
    for x in (.22, .5, .78):
        a.plot([x, x], [.46, .32], color=c, lw=1)


def ic_bulb(a, c):
    a.add_patch(Circle((.5, .58), .26, fc='white', ec=c, lw=1.2))
    a.add_patch(Rectangle((.4, .14), .2, .18, fc=c, ec=c))
    for t in (30, 90, 150):
        r = np.radians(t)
        a.plot([.5 + .33 * np.cos(r), .5 + .44 * np.cos(r)], [.58 + .33 * np.sin(r), .58 + .44 * np.sin(r)], color=c, lw=1)


def ic_search(a, c):
    a.add_patch(Circle((.42, .58), .26, fc='white', ec=c, lw=1.4)); a.plot([.6, .86], [.4, .14], color=c, lw=2.2)


def ic_tag(a, c):
    a.add_patch(Polygon([[.12, .52], [.48, .88], [.88, .88], [.88, .48], [.52, .12]], fc='white', ec=c, lw=1.2))
    a.add_patch(Circle((.72, .72), .06, fc=c))


def ic_flask(a, c):
    a.add_patch(Polygon([[.4, .9], [.4, .55], [.15, .12], [.85, .12], [.6, .55], [.6, .9]], fc='white', ec=c, lw=1.2))
    a.add_patch(Polygon([[.27, .32], [.73, .32], [.85, .12], [.15, .12]], fc=c, ec=c, alpha=.6))


def ic_grid(a, c):
    ic_tower(a, c)


def ic_house(a, c):
    a.add_patch(Polygon([[.15, .5], [.5, .85], [.85, .5]], fc='white', ec=c, lw=1.1))
    a.add_patch(Rectangle((.25, .12), .5, .38, fc='white', ec=c, lw=1.1)); a.add_patch(Rectangle((.44, .12), .12, .2, fc=c))


def ic_substation(a, c):
    for x in (.18, .5, .82):
        a.add_patch(Rectangle((x - .1, .12), .2, .45, fc='white', ec=c, lw=1))
        a.plot([x, x], [.57, .8], color=c, lw=1)
    a.plot([.08, .92], [.8, .8], color=c, lw=1.2)


def ic_gauge(a, c):
    a.add_patch(Wedge((.5, .32), .4, 0, 180, fc='white', ec=c, lw=1.2))
    a.plot([.5, .74], [.32, .58], color=c, lw=1.6); a.add_patch(Circle((.5, .32), .05, fc=c))


ICON = {k[3:]: v for k, v in globals().items() if k.startswith('ic_')}


def icon(fig, axd, name, x, y, size, color):
    """Place an icon centred at data point (x, y) of the main axes; size in inches."""
    disp = axd.transData.transform((x, y))
    fx, fy = fig.transFigure.inverted().transform(disp)
    w = size / W; h = size / H
    a = fig.add_axes([fx - w / 2, fy - h / 2, w, h])
    a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect('equal'); a.axis('off')
    ICON[name](a, color)


def rbox(ax, x, y, w, h, fc, ec='#777777', lw=0.7, r=0.008):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0.002,rounding_size={r}', fc=fc, ec=ec, lw=lw))


def arrow(ax, p, q, lw=0.9, style='-|>', color=INK, ms=8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, shrinkA=0, shrinkB=0))


def band(fig, ax, y, h, label, lab_icon, tint, body, acc, items, arrows=False):
    rbox(ax, 0.005, y, 0.99, h, body, ec='#666666', lw=0.8)
    rbox(ax, 0.005, y, 0.13, h, tint, ec='#666666', lw=0.8)
    icon(fig, ax, lab_icon, 0.07, y + h * 0.70, 0.30, acc)
    ax.text(0.07, y + h * 0.30, label, ha='center', va='center', fontsize=7.4, fontweight='bold', linespacing=1.1, color='#111111')
    n = len(items); x0 = 0.145; gap = 0.02 if arrows else 0.009
    cw = (0.988 - x0 - gap * (n - 1)) / n
    for i, it in enumerate(items):
        name, h1, h2 = it[:3]
        fc = it[3] if len(it) > 3 else 'white'
        cx = x0 + i * (cw + gap)
        rbox(ax, cx, y + 0.006, cw, h - 0.012, fc)
        icon(fig, ax, name, cx + cw / 2, y + h * 0.76, 0.26, acc)
        ax.text(cx + cw / 2, y + h * 0.47, h1, ha='center', va='center', fontsize=6.9, fontweight='bold', color='#111111', linespacing=1.0)
        ax.text(cx + cw / 2, y + h * 0.20, h2, ha='center', va='center', fontsize=6.2, color='#222222', linespacing=1.08)
        if arrows and i < n - 1:
            arrow(ax, (cx + cw + 0.002, y + h * 0.5), (cx + cw + gap - 0.002, y + h * 0.5), lw=0.8)


def main():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0.028, 1); ax.axis('off')
    rbox(ax, 0.03, 0.948, 0.94, 0.046, C['blue'], ec='#555555', lw=0.9)
    ax.text(0.5, 0.971, 'Overall research framework: systematic review and controlled comparative assessment of generative AI,\n'
            'intelligent agents and computational tools for power system engineering', ha='center', va='center',
            fontsize=7.9, fontweight='bold', color='#111111')
    Hb = 0.097
    G = 0.026                                              # gap between bands, holds the connecting arrows
    y1 = 0.835
    band(fig, ax, y1, Hb, 'Research\ninputs', 'doc', C['blue'], C['blueb'], ACC['blue'],
         [('doc', 'Literature', 'OpenAlex, 2019 to Nov 2026;\n3,347 records, PRISMA 2020'),
          ('db', 'Power-system models', 'IEEE 14-, 30-, 39- and\n118-bus pandapower cases'),
          ('gauge', 'Measurements', 'simulated PMU and\nSCADA snapshots'),
          ('book', 'Standards and incidents', 'NERC CIP, IEC 62443,\nIEC 62351, NIST')])
    y2 = y1 - G - Hb
    band(fig, ax, y2, Hb, 'AI and\ncomputational\ntechnologies', 'network', C['purple'], C['purpleb'], ACC['purple'],
         [('network', 'Machine and\ndeep learning', 'random forest, MLP,\ngradient boosting'),
          ('atom', 'Physics-informed AI', 'network equations,\nresidual features'),
          ('chat', 'Generative AI (LLMs)', 'Qwen2.5 1.5B, 3B, 7B;\nLlama 3.2 3B (local)'),
          ('robot', 'Intelligent agents', 'tool calling, code\nexecution, correction'),
          ('cube', 'Solvers', 'pandapower power\nflow, WLS estimation')])
    # applications and cyber-physical environment
    ha = 0.225; ya = y2 - G - ha
    rbox(ax, 0.005, ya, 0.99, ha, C['blueb'], ec='#666666', lw=0.8)
    rbox(ax, 0.005, ya, 0.13, ha, C['blue'], ec='#666666', lw=0.8)
    icon(fig, ax, 'tower', 0.07, ya + ha * 0.70, 0.32, ACC['blue'])
    ax.text(0.07, ya + ha * 0.34, 'Applications\nand cyber-\nphysical\nenvironment', ha='center', va='center', fontsize=7.4,
            fontweight='bold', linespacing=1.1, color='#111111')
    tiles = [('wind', 'Renewable\ngeneration', 'solar, wind,\nhydro, storage', C['green'], ACC['green']),
             ('factory', 'Conventional\ngeneration', 'coal, gas,\nnuclear', C['orange'], ACC['orange']),
             ('tower', 'Transmission,\ndistribution', 'power flow, state\nestimation', C['blue'], ACC['blue']),
             ('bolt', 'Faults and\nprotection', 'detection,\nlocation', C['red'], ACC['red']),
             ('shield', 'Cyber-physical\nsecurity', 'attack detection,\ndual use of AI', C['purple'], ACC['purple']),
             ('monitor', 'Engineering\nautomation', 'code, simulation,\ndocumentation', C['teal'], ACC['teal'])]
    x0 = 0.145; tw = (0.988 - x0 - 5 * 0.009) / 6; th = 0.105
    for i, (nm, h1, h2, fc, ac) in enumerate(tiles):
        tx = x0 + i * (tw + 0.009); ty = ya + ha - 0.006 - th
        rbox(ax, tx, ty, tw, th, fc)
        icon(fig, ax, nm, tx + tw / 2, ty + th * 0.77, 0.30, ac)
        ax.text(tx + tw / 2, ty + th * 0.45, h1, ha='center', va='center', fontsize=6.8, fontweight='bold', color='#111111', linespacing=1.0)
        ax.text(tx + tw / 2, ty + th * 0.15, h2, ha='center', va='center', fontsize=6.1, color='#222222', linespacing=1.05)
    chain = [('wind', 'Generation'), ('tower', 'Transmission'), ('substation', 'Substation'), ('network', 'Distribution'), ('house', 'End users')]
    cw = (0.988 - x0 - 4 * 0.02) / 5; cy = ya + 0.050; chh = 0.052
    for i, (nm, t) in enumerate(chain):
        cx = x0 + i * (cw + 0.02)
        rbox(ax, cx, cy, cw, chh, C['yellow'])
        icon(fig, ax, nm, cx + 0.028, cy + chh / 2, 0.24, ACC['orange'])
        ax.text(cx + 0.056, cy + chh / 2, t, ha='left', va='center', fontsize=6.8, color='#111111')
        if i < 4:
            arrow(ax, (cx + cw + 0.002, cy + chh / 2), (cx + cw + 0.018, cy + chh / 2), lw=0.7)
    rbox(ax, x0, ya + 0.008, 0.988 - x0, 0.036, 'white')
    icon(fig, ax, 'monitor', x0 + 0.03, ya + 0.026, 0.22, ACC['gray'])
    ax.text(x0 + 0.06, ya + 0.026, 'SCADA, EMS, DMS, PMU, IED, PLC, IoT: monitoring, control and data acquisition', ha='left',
            va='center', fontsize=6.8, color='#111111')
    y4 = ya - G - Hb
    band(fig, ax, y4, Hb, 'Evaluation and\ncomparative\nassessment', 'scales', C['green'], C['greenb'], ACC['green'],
         [('clipboard', 'Evidence appraisal', 'baselines, solver\nchecks, code release'),
          ('scales', 'Four workflows', 'W0 script, W1 LLM,\nW2 tools, W3 gate'),
          ('flask', 'E1 power flow', '24 randomised tasks,\nfour test systems'),
          ('checkshield', 'E2 discrimination', 'faults, data problems,\ncyber anomalies'),
          ('bars', 'Statistics', 'Wilson, McNemar,\npaired bootstrap')])
    y5 = y4 - G - Hb
    band(fig, ax, y5, Hb, 'Research\noutcomes', 'target', C['purple'], C['purpleb'], ACC['purple'],
         [('target', 'Evidence map', 'trends, applications,\nreliability appraisal'),
          ('layers', 'Comparison', 'effect of tools and\ngate, same tasks'),
          ('shield', 'Dual use of AI', 'threat evidence,\ndefences, standards'),
          ('hier', 'Verified workflow', 'physics gate and\nhuman escalation'),
          ('bulb', 'Research road map', 'short-, medium- and\nlong-term directions')])
    y6 = y5 - G - Hb
    band(fig, ax, y6, Hb, 'Research\nmethodology', 'gear', C['blue'], C['blueb'], ACC['blue'],
         [('search', '(1) Search', 'OpenAlex query,\n1 Dec 2026'), ('db', '(2) Screening', 'PRISMA 2020,\nmanual check'),
          ('tag', '(3) Coding', 'technologies,\napplications'), ('flask', '(4) Experiments', 'E1, E2 with\nlocal models'),
          ('gear', '(5) Verification', 'physics gate,\nescalation'), ('bars', '(6) Synthesis', 'limits and\nroad map')], arrows=True)
    for a_, b_ in ((y1, y2 + Hb), (y2, ya + ha), (ya, y4 + Hb), (y4, y5 + Hb), (y5, y6 + Hb)):
        arrow(ax, (0.566, a_ - 0.002), (0.566, b_ + 0.002), lw=1.4, ms=11)
    fb_y = y6 - 0.052
    rbox(ax, 0.30, fb_y, 0.40, 0.038, C['purple'], ec='#555555', lw=0.9)
    ax.text(0.5, fb_y + 0.019, 'Feedback and continuous improvement', ha='center', va='center', fontsize=7.6, fontweight='bold')
    arrow(ax, (0.02, y6), (0.02, fb_y + 0.019), style='-', lw=0.8); arrow(ax, (0.02, fb_y + 0.019), (0.30, fb_y + 0.019), lw=0.8)
    arrow(ax, (0.98, y6), (0.98, fb_y + 0.019), style='-', lw=0.8); arrow(ax, (0.98, fb_y + 0.019), (0.70, fb_y + 0.019), lw=0.8)
    fig.savefig(os.path.join(ROOT, 'figures', 'fig_overview.pdf'), bbox_inches='tight', pad_inches=0.02)
    fig.savefig(os.path.join(ROOT, 'figures', 'fig_overview.png'), dpi=150, bbox_inches='tight', pad_inches=0.02)


if __name__ == '__main__':
    main()
