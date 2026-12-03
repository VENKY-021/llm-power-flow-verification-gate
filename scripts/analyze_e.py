"""Aggregate E1 and E2 results: rates with Wilson intervals, exact McNemar tests, paired bootstrap of macro-F1,
post-hoc gate audit of W2 answers (E2), LaTeX macros and table bodies.
Writes results/e1_summary.json, results/e2_summary.json, latex/tab_e1_body.tex, latex/tab_e2_body.tex.
usage: python analyze_e.py"""
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ['NORMAL', 'PHYSICAL_EVENT', 'DATA_QUALITY', 'CYBER']
MODELS = ['qwen2.5:1.5b', 'qwen2.5:3b', 'qwen2.5:7b', 'llama3.2:3b']
MNAME = {'qwen2.5:1.5b': 'Qwen2.5 1.5B', 'qwen2.5:3b': 'Qwen2.5 3B', 'qwen2.5:7b': 'Qwen2.5 7B', 'llama3.2:3b': 'Llama 3.2 3B'}
MKEY = {'qwen2.5:1.5b': 'QOne', 'qwen2.5:3b': 'QThree', 'qwen2.5:7b': 'QSeven', 'llama3.2:3b': 'LThree'}
WKEY = {'W1': 'WOne', 'W2': 'WTwo', 'W3': 'WThree'}
CASES = ['case14', 'case30', 'case39', 'case118']
CKEY = {'case14': 'Fourteen', 'case30': 'Thirty', 'case39': 'ThirtyNine', 'case118': 'OneEighteen'}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar(a, b):
    """a, b: dicts id -> bool (correct). Exact two-sided test on discordant pairs."""
    ids = sorted(set(a) & set(b))
    n01 = sum((not a[i]) and b[i] for i in ids); n10 = sum(a[i] and (not b[i]) for i in ids)
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {'n': len(ids), 'b_only': n01, 'a_only': n10, 'p': float(p)}


def P(x, d=0):
    return f'{100 * x:.{d}f}'


def load(pattern):
    out = {}
    for f in glob.glob(pattern):
        rows = [json.loads(l) for l in open(f, encoding='utf-8')]
        if rows:
            out[(rows[0]['model'], rows[0]['wf'])] = rows
    return out


def e1():
    R = load(os.path.join(ROOT, 'results', 'e1', '*.jsonl'))
    tasks = json.load(open(os.path.join(ROOT, 'data', 'e1_tasks.json')))
    S, M = {'cells': {}}, {}
    M['EOneTasks'] = str(len(tasks))
    M['EAttempts'] = '3'
    for (m, w), rows in sorted(R.items()):
        n = len(rows)
        k = sum(r['correct'] for r in rows)
        dl = sum(r['delivered'] for r in rows)
        silent = sum(r['delivered'] and not r['correct'] for r in rows)
        esc = sum(r.get('escalated', False) for r in rows)
        field = {f: float(np.mean([r['field_ok'][f] for r in rows])) for f in rows[0]['field_ok']}
        rel = defaultdict(list)
        for r in rows:
            if r['delivered'] and r['rel_err_pct']:
                for f, v in r['rel_err_pct'].items():
                    if v is not None:
                        rel[f].append(v)
        cell = {'n': n, 'correct': k, 'correct_rate': k / n, 'ci': wilson(k, n), 'delivered_rate': dl / n,
                'silent_error_rate': silent / n, 'escalation_rate': esc / n, 'field_acc': field,
                'median_rel_err': {f: float(np.median(v)) for f, v in rel.items()},
                'mean_calls': float(np.mean([len(r['calls']) for r in rows])),
                'median_wall_s': float(np.median([r['wall_s'] for r in rows])),
                'exec_error_rate': float(np.mean([r.get('exec_errors', 0) > 0 for r in rows])),
                'gate_reject_rate': float(np.mean([r.get('gate_rejections', 0) > 0 for r in rows])),
                'by_case': {c: float(np.mean([r['correct'] for r in rows if r['case'] == c])) if any(r['case'] == c for r in rows) else None for c in CASES},
                'silent_by_case': {c: float(np.mean([r['delivered'] and not r['correct'] for r in rows if r['case'] == c]))
                                   if any(r['case'] == c for r in rows) else None for c in CASES},
                'complete': n == len(tasks)}
        S['cells'][f'{m}|{w}'] = cell
        key = MKEY[m] + WKEY[w]
        M[f'EOne{key}Corr'] = P(cell['correct_rate'])
        M[f'EOne{key}CorrCI'] = f'{P(cell["ci"][0])}--{P(cell["ci"][1])}'
        M[f'EOne{key}Silent'] = P(cell['silent_error_rate'])
        M[f'EOne{key}Esc'] = P(cell['escalation_rate'])
        M[f'EOne{key}Time'] = f'{cell["median_wall_s"]:.0f}'
        M[f'EOne{key}Calls'] = f'{cell["mean_calls"]:.1f}'
        M[f'EOne{key}Deliv'] = P(cell['delivered_rate'])
        for c in CASES:
            if cell['by_case'][c] is not None:
                M[f'EOne{key}{CKEY[c]}'] = P(cell['by_case'][c])
    # W2 versus W3 per model and pooled
    S['mcnemar'] = {}
    pa, pb = {}, {}
    for m in MODELS:
        if (m, 'W2') in R and (m, 'W3') in R:
            a = {r['id']: r['correct'] for r in R[(m, 'W2')]}; b = {r['id']: r['correct'] for r in R[(m, 'W3')]}
            S['mcnemar'][m] = mcnemar(a, b)
            M[f'EOne{MKEY[m]}McP'] = ('=' + f'{S["mcnemar"][m]["p"]:.3f}') if S['mcnemar'][m]['p'] >= 0.001 else '<0.001'
            pa.update({(m, i): v for i, v in a.items()}); pb.update({(m, i): v for i, v in b.items()})
            # silent errors W2 vs W3 (delivered and wrong)
            sa = {r['id']: r['delivered'] and not r['correct'] for r in R[(m, 'W2')]}
            sb = {r['id']: r['delivered'] and not r['correct'] for r in R[(m, 'W3')]}
            S['mcnemar'][m + '|silent'] = mcnemar({i: not v for i, v in sa.items()}, {i: not v for i, v in sb.items()})
            ps = S['mcnemar'][m + '|silent']['p']
            M[f'EOne{MKEY[m]}SilentMcP'] = ('=' + f'{ps:.3f}') if ps >= 0.001 else '<0.001'
            fa = S['cells'][f'{m}|W2']['field_acc']
            M[f'EOne{MKEY[m]}WTwoFlowAcc'] = P(fa['max_flow_mw'])
            M[f'EOne{MKEY[m]}WTwoOtherAcc'] = P(np.mean([v for k, v in fa.items() if k != 'max_flow_mw']))
    sa_all, sb_all = {}, {}
    for m in MODELS:
        if (m, 'W2') in R and (m, 'W3') in R:
            sa_all.update({(m, r['id']): not (r['delivered'] and not r['correct']) for r in R[(m, 'W2')]})
            sb_all.update({(m, r['id']): not (r['delivered'] and not r['correct']) for r in R[(m, 'W3')]})
    if sa_all:
        S['mcnemar']['pooled|silent'] = mcnemar(sa_all, sb_all)
        ps = S['mcnemar']['pooled|silent']['p']
        M['EOnePooledSilentMcP'] = ('=' + f'{ps:.3f}') if ps >= 0.001 else '<0.001'
        M['EOnePooledSilentN'] = str(S['mcnemar']['pooled|silent']['n'])
    if pa:
        S['mcnemar']['pooled'] = mcnemar(pa, pb)
        mp = S['mcnemar']['pooled']
        M['EOnePooledMcP'] = ('=' + f'{mp["p"]:.3f}') if mp['p'] >= 0.001 else '<0.001'
        M['EOnePooledWThreeOnly'] = str(mp['b_only']); M['EOnePooledWTwoOnly'] = str(mp['a_only']); M['EOnePooledN'] = str(mp['n'])
        w2 = [S['cells'][f'{m}|W2'] for m in MODELS if f'{m}|W2' in S['cells']]
        w3 = [S['cells'][f'{m}|W3'] for m in MODELS if f'{m}|W3' in S['cells']]
        M['EOnePooledWTwoSilent'] = P(np.mean([c['silent_error_rate'] for c in w2]))
        M['EOnePooledWThreeSilent'] = P(np.mean([c['silent_error_rate'] for c in w3]))
        M['EOnePooledWTwoCorr'] = P(np.mean([c['correct_rate'] for c in w2]))
        M['EOnePooledWThreeCorr'] = P(np.mean([c['correct_rate'] for c in w3]))
        M['EOnePooledWThreeEsc'] = P(np.mean([c['escalation_rate'] for c in w3]))
    # gate message categories (W3)
    cats = defaultdict(int); nrej = 0
    for (m, w), rows in R.items():
        if w != 'W3':
            continue
        for r in rows:
            for msgs in r.get('gate_msgs', []):
                nrej += 1
                for v in msgs:
                    key = 'inconsistent answer' if 'inconsistent' in v else 'load specification' if 'load is' in v else \
                        'line status' if 'line' in v and ('service' in v) else 'missing keys or state' if ('keys' in v or 'saved' in v) else \
                        'non-convergence' if 'converge' in v else 'power balance or voltage range'
                    cats[key] += 1
    S['gate_categories'] = dict(cats); S['gate_rejections'] = nrej
    # table body
    L = []
    for m in MODELS:
        first = True
        for w in ('W1', 'W2', 'W3'):
            c = S['cells'].get(f'{m}|{w}')
            if c is None:
                continue
            if first and L:
                L.append('\\midrule')
            esc = P(c['escalation_rate']) if w == 'W3' else '--'
            bc = ' & '.join(P(c['by_case'][x]) if c['by_case'][x] is not None else '--' for x in CASES)
            L.append(f'{MNAME[m] if first else ""} & {w} & {P(c["correct_rate"])} '
                     f'({P(c["ci"][0])}--{P(c["ci"][1])}) & {P(c["silent_error_rate"])} & {esc} & {bc} & '
                     f'{c["mean_calls"]:.1f} & {c["median_wall_s"]:.0f} \\\\')
            first = False
    open(os.path.join(ROOT, 'latex', 'tab_e1_body.tex'), 'w').write('\n'.join(L) + '\n')
    return S, M


def boot_f1(y, pa, pb, B=2000, seed=0):
    rng = np.random.default_rng(seed); y, pa, pb = map(np.array, (y, pa, pb)); n = len(y); d = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        d.append(f1_score(y[i], pa[i], labels=CLASSES, average='macro', zero_division=0) -
                 f1_score(y[i], pb[i], labels=CLASSES, average='macro', zero_division=0))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def e2():
    import e2_llm
    S, M = {}, {}
    for case in ('case14', 'case39'):
        f = os.path.join(ROOT, 'results', 'e2', f'detect_{case}.json')
        if os.path.exists(f):
            S[f'detect_{case}'] = json.load(open(f))
    d14 = S.get('detect_case14')
    if d14:
        M['ETwoTrainPerCase'] = str(d14['n_train']); M['ETwoTestPerCase'] = str(d14['n_test'])
        for k, n in (('D1_rule', 'DOne'), ('D3_rf_raw', 'DThree'), ('D4_mlp_raw', 'DFour'), ('D5_gb_phys', 'DFive')):
            v = d14[k]
            M[f'ETwo{n}FOne'] = f'{v["macro_f1"]:.2f}'; M[f'ETwo{n}Acc'] = P(v['acc'])
            M[f'ETwo{n}CyR'] = P(v['cyber']['recall']); M[f'ETwo{n}CyFA'] = P(v['cyber']['false_alarm'])
            M[f'ETwo{n}FPR'] = P(v['binary']['fpr']); M[f'ETwo{n}Stealth'] = P(v['by_sub']['fdi_stealthy'])
        M['ETwoDTwoRecall'] = P(d14['D2_stat']['binary']['recall']); M['ETwoDTwoFPR'] = P(d14['D2_stat']['binary']['fpr'])
    S['boot_full'] = {}
    for case, tag in (('case14', ''), ('case39', 'Nine')):
        pf = os.path.join(ROOT, 'results', 'e2', f'pred_{case}.jsonl')
        if not os.path.exists(pf):
            continue
        rows = [json.loads(l) for l in open(pf)]
        y = [r['label'] for r in rows]
        for other, n in (('D5_gb_phys', 'DFive'), ('D3_rf_raw', 'DThree'), ('D4_mlp_raw', 'DFour')):
            lo, hi = boot_f1(y, [r['D1_rule'] for r in rows], [r[other] for r in rows])
            S['boot_full'][f'{case}|D1-{other}'] = [lo, hi]
            M[f'ETwo{tag}DOneMinus{n}CI'] = f'{lo:+.2f} to {hi:+.2f}'
    T = []
    for k, name in (('D1_rule', 'D1 rule-based state-estimation logic'), ('D3_rf_raw', 'D3 random forest, raw measurements'),
                    ('D4_mlp_raw', 'D4 MLP, raw measurements'), ('D5_gb_phys', 'D5 gradient boosting, physics features'),
                    ('D5_gb_phys_transfer', 'D5 trained on 14-bus, tested on 39-bus')):
        cells = []
        for case in ('case14', 'case39'):
            v = S.get(f'detect_{case}', {}).get(k)
            if v is None:
                cells.append('-- & -- & -- & --')
            else:
                cells.append(f'{v["macro_f1"]:.2f} & {P(v["cyber"]["recall"])} & {P(v["binary"]["fpr"])} & {P(v["by_sub"]["fdi_stealthy"])}')
        T.append(f'{name} & ' + ' & '.join(cells) + ' \\\\')
    d2 = S.get('detect_case14', {}).get('D2_stat'); d2b = S.get('detect_case39', {}).get('D2_stat')
    if d2 and d2b:
        T.append(f'D2 statistical change detector (binary) & -- & {P(d2["binary"]["recall"])}$^a$ & {P(d2["binary"]["fpr"])} & -- & '
                 f'-- & {P(d2b["binary"]["recall"])}$^a$ & {P(d2b["binary"]["fpr"])} & -- \\\\')
    open(os.path.join(ROOT, 'latex', 'tab_e2det_body.tex'), 'w').write('\n'.join(T) + '\n')
    d39 = S.get('detect_case39')
    if d39:
        for k, n in (('D1_rule', 'DOne'), ('D3_rf_raw', 'DThree'), ('D4_mlp_raw', 'DFour'), ('D5_gb_phys', 'DFive'),
                     ('D5_gb_phys_transfer', 'DFiveTr')):
            if k in d39:
                M[f'ETwoNine{n}FOne'] = f'{d39[k]["macro_f1"]:.2f}'
    nrec = sum(1 for c in ('case14', 'case39') if os.path.exists(os.path.join(ROOT, 'data', f'e2_{c}.jsonl'))
               for _ in open(os.path.join(ROOT, 'data', f'e2_{c}.jsonl')))
    M['ETwoRecords'] = f'{nrec:,}'.replace(',', '{,}')
    # LLM workflows on the 14-bus subset
    R = load(os.path.join(ROOT, 'results', 'e2', 'llm_case14_*.jsonl'))
    data = {json.loads(l)['id']: json.loads(l) for l in open(os.path.join(ROOT, 'data', 'e2_case14.jsonl'), encoding='utf-8')}
    preds = {json.loads(l)['id']: json.loads(l) for l in open(os.path.join(ROOT, 'results', 'e2', 'pred_case14.jsonl'))}
    sub_ids = sorted(i for i, r in data.items() if r['rep'] in e2_llm.REPS)
    M['ETwoLLMN'] = str(len(sub_ids))
    S['llm'] = {}
    y = [data[i]['label'] for i in sub_ids]
    for det in ('D1_rule', 'D3_rf_raw', 'D4_mlp_raw', 'D5_gb_phys'):
        p = [preds[i][det] for i in sub_ids]
        S['llm'][det] = {'macro_f1': float(f1_score(y, p, labels=CLASSES, average='macro', zero_division=0)),
                         'acc': float(np.mean([a == b for a, b in zip(y, p)]))}
        M[f'ETwoSub{det.split("_")[0].replace("D1", "DOne").replace("D3", "DThree").replace("D4", "DFour").replace("D5", "DFive")}FOne'] = f'{S["llm"][det]["macro_f1"]:.2f}'
    L = []
    for m in MODELS:
        first = True
        for w in ('W1', 'W2', 'W3'):
            rows = R.get((m, w))
            if not rows:
                continue
            if first and L and L[-1] != '\\midrule':
                L.append('\\midrule')
            got = {r['id']: r for r in rows}
            ids = [i for i in sub_ids if i in got]
            yy = [data[i]['label'] for i in ids]
            pp = [got[i]['pred'] or 'NONE' for i in ids]
            n = len(ids); k = sum(a == b for a, b in zip(yy, pp))
            esc = sum(got[i].get('escalated', False) for i in ids)
            cyy = [a == 'CYBER' for a in yy]; cpp = [b == 'CYBER' for b in pp]
            cell = {'n': n, 'acc': k / n, 'ci': wilson(k, n), 'macro_f1': float(f1_score(yy, pp, labels=CLASSES, average='macro', zero_division=0)),
                    'escalation_rate': esc / n,
                    'cyber_recall': sum(a and b for a, b in zip(cyy, cpp)) / max(sum(cyy), 1),
                    'cyber_false_alarm': sum((not a) and b for a, b in zip(cyy, cpp)) / max(sum(not a for a in cyy), 1),
                    'silent_error_rate': sum((b != 'NONE') and a != b for a, b in zip(yy, pp)) / n,
                    'median_wall_s': float(np.median([got[i]['wall_s'] for i in ids])),
                    'mean_calls': float(np.mean([len(got[i]['calls']) for i in ids])),
                    'stealth_correct': float(np.mean([got[i]['correct'] for i in ids if data[i]['sub'] == 'fdi_stealthy'] or [np.nan])),
                    'complete': n == len(sub_ids)}
            if w in ('W2', 'W3'):                          # post-hoc audit with the gate rules
                hal = 0; phys = 0; nans = 0
                for i in ids:
                    a = got[i]['answer']
                    if not a:
                        continue
                    nans += 1
                    v = e2_llm.gate(a, data[i]['evidence'])
                    hal += any(('cited' in x) for x in v)
                    phys += any(('cited' not in x) for x in v)
                cell['unsupported_citation_rate'] = hal / max(nans, 1)
                cell['physics_violation_rate'] = phys / max(nans, 1)
            if (m, 'W2') in R and w == 'W3':
                g2 = {r['id']: r['correct'] for r in R[(m, 'W2')]}
                cell['mcnemar_vs_W2'] = mcnemar(g2, {i: got[i]['correct'] for i in ids})
            if w in ('W2', 'W3') and len(ids) == len(sub_ids):
                cell['f1_minus_D1_ci'] = boot_f1(yy, pp, [preds[i]['D1_rule'] for i in ids])
            S['llm'][f'{m}|{w}'] = cell
            key = MKEY[m] + WKEY[w]
            M[f'ETwo{key}Acc'] = P(cell['acc']); M[f'ETwo{key}FOne'] = f'{cell["macro_f1"]:.2f}'
            M[f'ETwo{key}Esc'] = P(cell['escalation_rate']); M[f'ETwo{key}Silent'] = P(cell['silent_error_rate'])
            M[f'ETwo{key}CyR'] = P(cell['cyber_recall']); M[f'ETwo{key}CyFA'] = P(cell['cyber_false_alarm'])
            M[f'ETwo{key}Time'] = f'{cell["median_wall_s"]:.0f}'
            if 'unsupported_citation_rate' in cell:
                M[f'ETwo{key}Hal'] = P(cell['unsupported_citation_rate']); M[f'ETwo{key}Phys'] = P(cell['physics_violation_rate'])
            if 'f1_minus_D1_ci' in cell:
                lo, hi = cell['f1_minus_D1_ci']; M[f'ETwo{key}VsDOneCI'] = f'{lo:+.2f} to {hi:+.2f}'
            if 'mcnemar_vs_W2' in cell:
                p = cell['mcnemar_vs_W2']['p']; M[f'ETwo{key}McP'] = ('=' + f'{p:.3f}') if p >= 0.001 else '<0.001'
            esc = P(cell['escalation_rate']) if w == 'W3' else '--'
            hal = P(cell['unsupported_citation_rate']) if 'unsupported_citation_rate' in cell else '--'
            ph = P(cell['physics_violation_rate']) if 'physics_violation_rate' in cell else '--'
            L.append(f'{MNAME[m] if first else ""} & {w} & {P(cell["acc"])} & {cell["macro_f1"]:.2f} & {P(cell["cyber_recall"])} & '
                     f'{P(cell["cyber_false_alarm"])} & {P(cell["silent_error_rate"])} & {esc} & {hal} & {ph} & {cell["median_wall_s"]:.0f} \\\\')
            first = False
    if L:
        L.append('\\midrule')
    for det, name in (('D1_rule', 'D1 rule-based (SE)'), ('D3_rf_raw', 'D3 random forest (raw)'), ('D4_mlp_raw', 'D4 MLP (raw)'),
                      ('D5_gb_phys', 'D5 boosting (physics)')):
        p = [preds[i][det] for i in sub_ids]
        cyy = [a == 'CYBER' for a in y]; cpp = [b == 'CYBER' for b in p]
        acc = np.mean([a == b for a, b in zip(y, p)])
        L.append(f'{name} & -- & {P(acc)} & {S["llm"][det]["macro_f1"]:.2f} & {P(sum(a and b for a, b in zip(cyy, cpp)) / max(sum(cyy), 1))} & '
                 f'{P(sum((not a) and b for a, b in zip(cyy, cpp)) / max(sum(not a for a in cyy), 1))} & {P(1 - acc)} & -- & -- & -- & $<$1 \\\\')
    open(os.path.join(ROOT, 'latex', 'tab_e2_body.tex'), 'w').write('\n'.join(L) + '\n')
    return S, M


def main():
    s1, m1 = e1()
    m1['EOllama'] = json.load(open(os.path.join(ROOT, 'results', 'env.json')))['ollama']
    json.dump({'summary': s1, 'macros': m1}, open(os.path.join(ROOT, 'results', 'e1_summary.json'), 'w'), indent=1)
    s2, m2 = e2()
    json.dump({'summary': s2, 'macros': m2}, open(os.path.join(ROOT, 'results', 'e2_summary.json'), 'w'), indent=1)
    for k, v in s1['cells'].items():
        print('E1', k, 'n', v['n'], 'corr', round(v['correct_rate'], 3), 'silent', round(v['silent_error_rate'], 3), 'esc', round(v['escalation_rate'], 3), 'calls', round(v['mean_calls'], 2), 't', round(v['median_wall_s']))
    print('E1 mcnemar', s1['mcnemar'])
    for k, v in s2.get('llm', {}).items():
        print('E2', k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a not in ('ci',)})


if __name__ == '__main__':
    main()
