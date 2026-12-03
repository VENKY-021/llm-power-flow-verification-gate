"""Revision round 1 analysis. Writes results/rev1_summary.json, latex/macros_rev1.tex and table bodies
(latex/tab_r1_e1_body.tex, tab_r1_e2_body.tex, tab_r1_msu_body.tex).
E1: outcomes at attempt budgets A = 1, 3, 5 from the logged attempt sequences (e1_run2.py), the verify-and-correct
gate W3c, gate false rejections and false acceptances, reject-all baseline, prompt variants, engineer-time model.
E2: API models (100 records), local models (40 records), knowledge conditions, tuned ML baselines, public MSU data.
usage: python analyze_rev1.py"""
import glob
import json
import os

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)
API = ['deepseekv4.1-flash-1017', 'glm5.3-flash', 'sarvam-105b']
LOCAL = ['qwen2.5:1.5b', 'qwen2.5:3b', 'qwen2.5:7b']
NAME = {'deepseekv4.1-flash-1017': 'DeepSeek V4.1 Flash', 'glm5.3-flash': 'GLM-5.3 Flash', 'sarvam-105b': 'Sarvam-105B',
        'qwen2.5:1.5b': 'Qwen2.5 1.5B', 'qwen2.5:3b': 'Qwen2.5 3B', 'qwen2.5:7b': 'Qwen2.5 7B', 'llama3.2:3b': 'Llama 3.2 3B'}
KEY = {'deepseekv4.1-flash-1017': 'DS', 'glm5.3-flash': 'GLM', 'sarvam-105b': 'SV', 'qwen2.5:1.5b': 'QOne',
       'qwen2.5:3b': 'QThree', 'qwen2.5:7b': 'QSeven', 'llama3.2:3b': 'LThree'}
CLASSES = ['NORMAL', 'PHYSICAL_EVENT', 'DATA_QUALITY', 'CYBER']
M = {}


def P(x, d=0):
    return f'{100 * x:.{d}f}'


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0, c - h), min(1, c + h))


def jl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8')] if os.path.exists(p) else []


def fn(m):
    return m.replace(':', '_')


# ----------------------------------------------------------------------------------------------- E1
def outcome(rec, wf, A):
    """Outcome of one logged task under workflow wf and budget A: ('correct'|'silent'|'none'|'escalated', calls)."""
    for i, a in enumerate(rec['attempts'][:A]):
        if wf == 'W3c' and a.get('spec_ok'):
            return ('correct' if a.get('own_correct') else 'silent'), i + 1
        if a.get('type') != 'answer':
            continue
        if wf == 'W2' or (wf == 'W3' and a.get('gate_pass')):
            return ('correct' if a.get('cand_correct') else 'silent'), i + 1
    return ('escalated' if wf in ('W3', 'W3c') else 'none'), min(A, len(rec['attempts']))


def old_outcome(r):
    if r['correct']:
        return 'correct'
    if r['delivered']:
        return 'silent'
    return 'escalated' if r.get('escalated') else 'none'


def e1():
    S = {}
    rows = []
    for m in API + LOCAL:
        for wf in ('W2', 'W3', 'W3c'):
            src = 'W3' if wf == 'W3c' else wf
            logs = {r['id']: r for r in jl(R('results', 'e1v2', f'{fn(m)}__{src}_A5_v1.jsonl'))}
            old = {r['id']: r for r in jl(R('results', 'e1', f'{fn(m)}__{src}.jsonl'))} if m in ('qwen2.5:1.5b', 'qwen2.5:3b') else {}
            if not logs and not (old and wf != 'W3c'):
                continue
            cell = {}
            for A in (1, 3, 5):
                o = {i: outcome(r, wf, A)[0] for i, r in logs.items()}
                calls = [outcome(r, wf, A)[1] for r in logs.values()]
                if A == 3 and wf != 'W3c':
                    for i, r in old.items():           # small models: first-round runs (budget 3) for the original tasks
                        if i not in o:
                            o[i] = old_outcome(r); calls.append(len(r['calls']) if isinstance(r.get('calls'), list) else 3)
                if not o:
                    continue
                n = len(o); k = sum(v == 'correct' for v in o.values())
                cell[A] = {'n': n, 'correct': k / n, 'ci': wilson(k, n), 'silent': sum(v == 'silent' for v in o.values()) / n,
                           'escalated': sum(v == 'escalated' for v in o.values()) / n, 'none': sum(v == 'none' for v in o.values()) / n,
                           'mean_calls': float(np.mean(calls)), 'ids': o}
            S[f'{m}|{wf}'] = cell
    # gate false rejections / false acceptances over all logged W3 attempts with an answer
    fr = {}
    for m in API + LOCAL:
        att = [a for r in jl(R('results', 'e1v2', f'{fn(m)}__W3_A5_v1.jsonl')) for a in r['attempts'] if a.get('type') == 'answer']
        if not att:
            continue
        rej = [a for a in att if not a['gate_pass']]; acc = [a for a in att if a['gate_pass']]
        fr[m] = {'answers': len(att), 'rejected': len(rej), 'false_reject': sum(a['cand_correct'] for a in rej),
                 'accepted': len(acc), 'false_accept': sum(not a['cand_correct'] for a in acc)}
    S['gate_errors'] = fr
    tot = {k: sum(v[k] for v in fr.values()) for k in ('answers', 'rejected', 'false_reject', 'accepted', 'false_accept')}
    S['gate_errors_total'] = tot
    M['ROneGateAnswers'] = str(tot['answers']); M['ROneGateRejected'] = str(tot['rejected'])
    M['ROneGateFalseReject'] = str(tot['false_reject']); M['ROneGateFalseAccept'] = str(tot['false_accept'])
    M['ROneGateAccepted'] = str(tot['accepted'])
    # macros for the main budget A = 3
    for key, cell in S.items():
        if '|' not in key:
            continue
        m, wf = key.split('|')
        for A in (1, 3, 5):
            if A not in cell:
                continue
            c = cell[A]; t = f'ROne{KEY[m]}{wf.replace("3c", "ThreeC").replace("2", "Two").replace("3", "Three")}A{"One" if A == 1 else "Three" if A == 3 else "Five"}'
            M[t + 'Corr'] = P(c['correct']); M[t + 'Silent'] = P(c['silent']); M[t + 'Esc'] = P(c['escalated'])
            M[t + 'N'] = str(c['n']); M[t + 'Calls'] = f'{c["mean_calls"]:.1f}'
    # McNemar W2 vs W3 and W3 vs W3c (A=3) on paired logged tasks
    mc = {}
    for m in API + LOCAL:
        a, b, c = (S.get(f'{m}|{w}', {}).get(3, {}).get('ids') for w in ('W2', 'W3', 'W3c'))
        if a and b:
            ids = sorted(set(a) & set(b))
            s01 = sum(a[i] == 'silent' and b[i] != 'silent' for i in ids); s10 = sum(a[i] != 'silent' and b[i] == 'silent' for i in ids)
            mc[f'{m}|silent_W2_W3'] = {'n': len(ids), 'removed': s01, 'added': s10,
                                       'p': float(binomtest(s01, s01 + s10).pvalue) if s01 + s10 else 1.0}
        if b and c:
            ids = sorted(set(b) & set(c))
            k01 = sum(b[i] != 'correct' and c[i] == 'correct' for i in ids); k10 = sum(b[i] == 'correct' and c[i] != 'correct' for i in ids)
            mc[f'{m}|correct_W3_W3c'] = {'n': len(ids), 'gained': k01, 'lost': k10,
                                         'p': float(binomtest(k01, k01 + k10).pvalue) if k01 + k10 else 1.0}
    S['mcnemar'] = mc
    for k, v in mc.items():
        m, t = k.split('|')
        p = v['p']; M[f'ROne{KEY[m]}{"SilentP" if t.startswith("silent") else "CorrCP"}'] = ('=' + f'{p:.3f}') if p >= 0.001 else '<0.001'
    # 7B gated answers: network built to specification vs numbers read correctly
    at = [a for r in jl(R('results', 'e1v2', 'qwen2.5_7b__W3_A5_v1.jsonl')) for a in r['attempts'] if a.get('type') == 'answer']
    if at:
        M['ROneQSevenGAnswers'] = str(len(at)); M['ROneQSevenGSpecOK'] = str(sum(bool(a['spec_ok']) for a in at))
        M['ROneQSevenGCandOK'] = str(sum(bool(a['cand_correct']) for a in at))
    # first calls without code (API models: mostly the output-token limit reached inside the reasoning)
    for m in API:
        rs = jl(R('results', 'e1v2', f'{fn(m)}__W2_A5_v1.jsonl'))
        if rs:
            M[f'ROne{KEY[m]}FirstNoCode'] = str(sum(r['attempts'][0]['type'] == 'no_code' for r in rs))
    # prompt variants (7B, W2, budget 3, first-round 14- and 39-bus tasks); v1 = the same tasks from the main W2 log
    pv = {}
    v1logs = {r['id']: r for r in jl(R('results', 'e1v2', 'qwen2.5_7b__W2_A5_v1.jsonl'))}

    def pv_stats(rs):
        o = [outcome(r, 'W2', 3)[0] for r in rs]
        first = [next((a for a in r['attempts'][:3] if a.get('type') == 'answer'), None) for r in rs]
        dl = [a for a in first if a]
        flow_only = sum(1 for a in dl if not a['cand_correct']
                        and [k for k, ok in a['cand_field_ok'].items() if not ok] == ['max_flow_mw'])
        return {'n': len(o), 'correct': sum(x == 'correct' for x in o) / len(o), 'silent': sum(x == 'silent' for x in o) / len(o),
                'delivered': len(dl), 'flow_only_wrong': flow_only}
    ids_v = None
    for v in ('v2', 'v3'):
        rs = jl(R('results', 'e1v2', f'qwen2.5_7b__W2_A3_{v}.jsonl'))
        if rs:
            pv[v] = pv_stats(rs)
            ids_v = {r['id'] for r in rs} if ids_v is None else ids_v & {r['id'] for r in rs}
    if ids_v:
        pv['v1'] = pv_stats([v1logs[i] for i in sorted(ids_v) if i in v1logs])
    S['prompt_variants'] = pv
    VN = {'v1': 'VOne', 'v2': 'VTwo', 'v3': 'VThree'}
    for v, d in pv.items():
        M[f'ROnePV{VN[v]}Corr'] = P(d['correct']); M[f'ROnePV{VN[v]}Silent'] = P(d['silent']); M[f'ROnePV{VN[v]}N'] = str(d['n'])
        M[f'ROnePV{VN[v]}Deliv'] = str(d['delivered']); M[f'ROnePV{VN[v]}FlowOnly'] = str(d['flow_only_wrong'])
    # engineer-time model (stated assumptions, sensitivity reported)
    et = {}
    for Tconv in (15, 30, 60):
        for m in API + LOCAL:
            for wf in ('W3', 'W3c'):
                c = S.get(f'{m}|{wf}', {}).get(3)
                if not c:
                    continue
                Tcheck = 2.0
                deliv = c['correct'] + c['silent']
                exp_min = deliv * Tcheck + c['escalated'] * (Tcheck + Tconv)
                et[f'{m}|{wf}|{Tconv}'] = {'expected_min': exp_min, 'saved_frac': 1 - exp_min / Tconv}
    S['engineer_time'] = et
    for m in API + LOCAL:
        for wf in ('W3', 'W3c'):
            d = et.get(f'{m}|{wf}|30')
            if d:
                M[f'ROne{KEY[m]}{wf.replace("3c", "ThreeC").replace("3", "Three")}Saved'] = P(d['saved_frac'])
    # W1 (no tools) and first-round Llama rows
    w1 = {}
    for m in API + LOCAL:
        rs = jl(R('results', 'e1', f'{fn(m)}__W1.jsonl'))
        if rs:
            k = sum(r['correct'] for r in rs)
            dl = [r for r in rs if r.get('answer')]
            w1[m] = {'n': len(rs), 'correct': k / len(rs), 'ci': wilson(k, len(rs)),
                     'silent': sum(not r['correct'] for r in dl) / len(rs), 'delivered': len(dl),
                     'calls': float(np.mean([len(r['calls']) for r in rs])),
                     'fields': float(np.mean([np.mean(list(r['field_ok'].values())) for r in dl])) if dl else 0.0}
            M[f'ROne{KEY[m]}WOneCorr'] = P(w1[m]['correct']); M[f'ROne{KEY[m]}WOneN'] = str(len(rs))
            M[f'ROne{KEY[m]}WOneDeliv'] = str(len(dl)); M[f'ROne{KEY[m]}WOneSilent'] = P(w1[m]['silent'])
            M[f'ROne{KEY[m]}WOneFields'] = P(w1[m]['fields'])
    S['W1'] = w1
    lla = {}
    for wf in ('W2', 'W3'):
        rs = jl(R('results', 'e1', f'llama3.2_3b__{wf}.jsonl'))
        if rs:
            o = [old_outcome(r) for r in rs]; k = o.count('correct')
            lla[wf] = {'n': len(o), 'correct': k / len(o), 'ci': wilson(k, len(o)), 'silent': o.count('silent') / len(o),
                       'escalated': o.count('escalated') / len(o)}
    S['llama_first_round'] = lla
    # partial errors: delivered W2 answers (budget 3) wrong only in the line-flow quantity
    pf = {}
    for m in API + LOCAL:
        logs = jl(R('results', 'e1v2', f'{fn(m)}__W2_A5_v1.jsonl'))
        dl = []
        for r in logs:
            for a in r['attempts'][:3]:
                if a.get('type') == 'answer':
                    dl.append(a); break
        wrong = [a for a in dl if not a['cand_correct']]
        if dl:
            only_flow = sum(1 for a in wrong if [k for k, v in a['cand_field_ok'].items() if not v] == ['max_flow_mw'])
            pf[m] = {'delivered': len(dl), 'wrong': len(wrong), 'only_flow_wrong': only_flow}
            M[f'ROne{KEY[m]}OnlyFlow'] = str(only_flow); M[f'ROne{KEY[m]}WrongDeliv'] = str(len(wrong))
            M[f'ROne{KEY[m]}Deliv'] = str(len(dl))
    S['partial_errors'] = pf
    # table body: budget 3, plus budget 1/5 correct
    L = []
    for m in API + LOCAL:
        first = True
        if m in w1:
            a = w1[m]
            L.append(f'{NAME[m]} & W1 & {a["n"]} & {P(a["correct"])} ({P(a["ci"][0])}--{P(a["ci"][1])}) & {P(a["silent"])} & -- & -- & -- & {a.get("calls", 1.0):.1f} \\\\')
            first = False
        for wf in ('W2', 'W3', 'W3c'):
            c = S.get(f'{m}|{wf}')
            if not c:
                continue
            a = c[3]
            same = 1 in c and 5 in c and c[1]['n'] == a['n']
            L.append(f'{NAME[m] if first else ""} & {wf} & {a["n"]} & {P(a["correct"])} ({P(a["ci"][0])}--{P(a["ci"][1])}) & '
                     f'{P(a["silent"])} & {P(a["escalated"]) if wf != "W2" else "--"} & {P(c[1]["correct"]) if same else "--"} & '
                     f'{P(c[5]["correct"]) if same else "--"} & {a["mean_calls"]:.1f} \\\\')
            first = False
        L.append('\\midrule')
    for wf, a in lla.items():
        L.append(f'{"Llama 3.2 3B$^a$" if wf == "W2" else ""} & {wf} & {a["n"]} & {P(a["correct"])} ({P(a["ci"][0])}--{P(a["ci"][1])}) & '
                 f'{P(a["silent"])} & {P(a["escalated"]) if wf == "W3" else "--"} & -- & -- & -- \\\\')
    if L and L[-1] == '\\midrule':
        L.pop()
    open(R('latex', 'tab_r1_e1_body.tex'), 'w').write('\n'.join(L) + '\n')
    for k in list(S):
        if '|' in k:
            for A in S[k]:
                S[k][A].pop('ids', None)
    return S


# ----------------------------------------------------------------------------------------------- E2
def boot_f1(y, pa, pb, B=2000, seed=0):  # noqa
    rng = np.random.default_rng(seed); y, pa, pb = map(np.array, (y, pa, pb)); n = len(y); d = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        d.append(f1_score(y[i], pa[i], labels=CLASSES, average='macro', zero_division=0) -
                 f1_score(y[i], pb[i], labels=CLASSES, average='macro', zero_division=0))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def e2():
    S = {}
    data = {json.loads(l)['id']: json.loads(l) for l in open(R('data', 'e2_case14.jsonl'), encoding='utf-8')}
    preds = {json.loads(l)['id']: json.loads(l) for l in open(R('results', 'e2', 'pred_case14.jsonl'))}
    ids100 = sorted(i for i, r in data.items() if 70 <= r['rep'] < 80)
    ids40 = sorted(i for i, r in data.items() if 70 <= r['rep'] < 74)
    tuned = json.load(open(R('results', 'e2', 'ml_tuned.json'))) if os.path.exists(R('results', 'e2', 'ml_tuned.json')) else {}
    S['tuned'] = {k: {m: {kk: vv for kk, vv in v.items() if kk != 'best_params'} for m, v in d.items()}
                  for k, d in tuned.items() if k.startswith('synthetic')}
    for case in ('case14', 'case39'):
        for mname, v in (tuned.get(f'synthetic_{case}') or {}).items():
            tag = ('Nine' if case == 'case39' else '') + mname.split('_')[0]
            M[f'ROneTuned{tag}FOne'] = f'{v["macro_f1"]:.2f}'; M[f'ROneTuned{tag}FPR'] = P(v['fpr_normal'])
            M[f'ROneTuned{tag}Stealth'] = P(v['stealth_cyber'])
    Lt = []
    for mname, label in (('RF_tuned', 'Random forest, tuned'), ('XGB_tuned', 'XGBoost, tuned'), ('MLP_tuned', 'MLP, tuned')):
        cells = []
        for case in ('case14', 'case39'):
            v = (tuned.get(f'synthetic_{case}') or {}).get(mname)
            cells.append('-- & -- & -- & --' if v is None else
                         f'{v["macro_f1"]:.2f} & {P(v["cyber_recall"])} & {P(v["fpr_normal"])} & {P(v["stealth_cyber"])}')
        Lt.append(f'{label} & ' + ' & '.join(cells) + ' \\\\')
    open(R('latex', 'tab_r1_tuned_body.tex'), 'w').write('\n'.join(Lt) + '\n')
    if 'd1_sensitivity_case14' in tuned:
        f = [d['train_macro_f1'] for d in tuned['d1_sensitivity_case14']]
        chosen = [d for d in tuned['d1_sensitivity_case14'] if d['chi2_level'] == 0.99 and d['missing_thr'] == 0.10 and d['df_thr'] == 0.05][0]
        M['ROneDOneSensMin'] = f'{min(f):.2f}'; M['ROneDOneSensMax'] = f'{max(f):.2f}'; M['ROneDOneSensChosen'] = f'{chosen["train_macro_f1"]:.2f}'
        S['d1_sensitivity'] = tuned['d1_sensitivity_case14']

    def cell(rows, ids):
        got = {r['id']: r for r in rows}
        ids = [i for i in ids if i in got]
        y = [data[i]['label'] for i in ids]; p = [got[i]['pred'] or 'NONE' for i in ids]
        cy = np.array([a == 'CYBER' for a in y]); cp = np.array([b == 'CYBER' for b in p])
        return {'n': len(ids), 'acc': float(np.mean([a == b for a, b in zip(y, p)])),
                'macro_f1': float(f1_score(y, p, labels=CLASSES, average='macro', zero_division=0)),
                'cyber_recall': float((cy & cp).sum() / max(cy.sum(), 1)), 'cyber_fa': float((~cy & cp).sum() / max((~cy).sum(), 1)),
                'escalated': float(np.mean([got[i].get('escalated', False) for i in ids])),
                'stealth': float(np.mean([got[i]['correct'] for i in ids if data[i]['sub'] == 'fdi_stealthy'] or [0])),
                'y': y, 'p': p, 'ids': ids}
    L = []
    for m in API + ['qwen2.5:7b', 'qwen2.5:3b', 'qwen2.5:1.5b']:
        first = True
        for wf in ('W1', 'W2', 'W3', 'W2K', 'W3K'):
            rows = jl(R('results', 'e2', f'llm_case14_{fn(m)}__{wf}.jsonl'))
            if not rows:
                continue
            ids = ids100 if m in API else ids40
            c = cell(rows, ids)
            if c['n'] < len(ids):
                continue
            d1 = [preds[i]['D1_rule'] for i in c['ids']]
            c['f1_minus_d1'] = boot_f1(c['y'], c['p'], d1)
            S[f'{m}|{wf}'] = {k: v for k, v in c.items() if k not in ('y', 'p', 'ids')}
            t = f'ROneE{KEY[m]}{wf.replace("2", "Two").replace("3", "Three").replace("1", "One")}'
            M[t + 'FOne'] = f'{c["macro_f1"]:.2f}'; M[t + 'Acc'] = P(c['acc']); M[t + 'CyR'] = P(c['cyber_recall'])
            M[t + 'CyFA'] = P(c['cyber_fa']); M[t + 'N'] = str(c['n'])
            lo, hi = c['f1_minus_d1']; M[t + 'VsDOneCI'] = f'{lo:+.2f} to {hi:+.2f}'
            L.append(f'{NAME[m] if first else ""} & {wf} & {c["n"]} & {P(c["acc"])} & {c["macro_f1"]:.2f} & {P(c["cyber_recall"])} & '
                     f'{P(c["cyber_fa"])} & {P(c["stealth"])} & {P(c["escalated"]) if wf.startswith("W3") else "--"} & {lo:+.2f} to {hi:+.2f} \\\\')
            first = False
        if L and L[-1] != '\\midrule':
            L.append('\\midrule')
    for det, name in (('D1_rule', 'D1 rule-based (SE)'), ('D5_gb_phys', 'D5 boosting (physics)')):
        y = [data[i]['label'] for i in ids100]; p = [preds[i][det] for i in ids100]
        cy = np.array([a == 'CYBER' for a in y]); cp = np.array([b == 'CYBER' for b in p])
        st = float(np.mean([p[k] == y[k] for k, i in enumerate(ids100) if data[i]['sub'] == 'fdi_stealthy']))
        f1 = f1_score(y, p, labels=CLASSES, average='macro', zero_division=0)
        M[f'ROneE{det.split("_")[0].replace("D1", "DOne").replace("D5", "DFive")}FOne'] = f'{f1:.2f}'
        L.append(f'{name} & -- & {len(ids100)} & {P(np.mean([a == b for a, b in zip(y, p)]))} & {f1:.2f} & {P((cy & cp).sum() / cy.sum())} & '
                 f'{P((~cy & cp).sum() / (~cy).sum())} & {P(st)} & -- & -- \\\\')
    open(R('latex', 'tab_r1_e2_body.tex'), 'w').write('\n'.join(L) + '\n')
    # public MSU dataset
    if 'msu' in tuned:
        ms = tuned['msu']; S['msu'] = ms
        M['ROneMsuTrain'] = f'{ms["info"]["n_train"]:,}'.replace(',', '{,}'); M['ROneMsuTest'] = f'{ms["info"]["n_test"]:,}'.replace(',', '{,}')
        Lm = []
        for k, v in ms['models'].items():
            M[f'ROneMsu{k.split("_")[0]}FOne'] = f'{v["macro_f1"]:.2f}'
            r = v['per_class_recall']
            Lm.append(f'{k.replace("_tuned", "")} (tuned) & {ms["info"]["n_test"]:,} & {v["macro_f1"]:.2f} & {P(r["NORMAL"])} & {P(r["PHYSICAL_EVENT"])} & {P(r["CYBER"])} \\\\')
        for m in API:
            rows = jl(R('results', 'e2', f'msu_llm_{m}.jsonl'))
            if len(rows) < 60:
                continue
            labs = ['NORMAL', 'PHYSICAL_EVENT', 'CYBER']
            y = [r['label'] for r in rows]; p = [r['pred'] or 'NONE' for r in rows]
            f1 = f1_score(y, p, labels=labs, average='macro', zero_division=0)
            rec = {c: float(np.mean([b == c for a, b in zip(y, p) if a == c])) for c in labs}
            S[f'msu|{m}'] = {'macro_f1': float(f1), 'recall': rec}
            M[f'ROneMsu{KEY[m]}FOne'] = f'{f1:.2f}'
            Lm.append(f'{NAME[m]} (LLM, raw record) & 60 & {f1:.2f} & {P(rec["NORMAL"])} & {P(rec["PHYSICAL_EVENT"])} & {P(rec["CYBER"])} \\\\')
        open(R('latex', 'tab_r1_msu_body.tex'), 'w').write('\n'.join(Lm) + '\n')
    return S


def cost():
    import sys
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    import sarvam_llm
    t, per = sarvam_llm.spent()
    M['ROneApiSpentINR'] = f'{t:.0f}'
    for m, v in per.items():
        M[f'ROneApiSpent{KEY.get(m, "X")}'] = f'{v:.0f}'
    return {'total_inr': t, 'per_model_inr': per}


def main():
    S = {'e1': e1(), 'e2': e2(), 'api_cost': cost()}
    json.dump(S, open(R('results', 'rev1_summary.json'), 'w'), indent=1, default=str)
    with open(R('latex', 'macros_rev1.tex'), 'w') as f:
        f.write('% generated by scripts/analyze_rev1.py -- do not edit\n')
        for k in sorted(M):
            f.write(f'\\newcommand{{\\{k}}}{{{M[k]}}}\n')
    print(len(M), 'macros')


if __name__ == '__main__':
    main()
