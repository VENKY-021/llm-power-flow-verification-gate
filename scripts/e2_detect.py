"""E2 non-LLM detectors on the generated scenarios.
D1 rule-based state-estimation bad-data logic with breaker status (conventional engineering practice);
D2 statistical change detector (binary only);  D3 random forest on raw measurements;  D4 multilayer perceptron on raw
measurements;  D5 gradient boosting on physics evidence features (physics-informed).
Split: reps 0-69 train, reps 70-99 test (scenario-disjoint). Transfer: physics models trained on case14, tested on case39.
Writes results/e2/detect_<case>.json and results/e2/pred_<case>.jsonl.  usage: python e2_detect.py"""
import json
import os
import time

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from e2_sim import CLASSES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT = 70
DF_THR = 0.05      # Hz, frequency deviation treated as a real power imbalance
MISS_THR = 0.10


def load(case):
    return [json.loads(l) for l in open(os.path.join(ROOT, 'data', f'e2_{case}.jsonl'), encoding='utf-8')]


def rule(ev):
    if ev['missing_fraction'] > MISS_THR:
        return 'DATA_QUALITY'
    if not ev.get('se_converged', False):
        return 'CYBER'
    st = bool(ev['status_changes'])
    if st:
        return 'PHYSICAL_EVENT' if ev['chi2_pass'] else 'CYBER'
    if ev['chi2_pass']:
        return 'PHYSICAL_EVENT' if abs(ev['freq_dev_hz']) > DF_THR else 'NORMAL'
    return 'DATA_QUALITY' if ev['chi2_pass_after_removing_largest'] else 'CYBER'


def phys_feat(ev):
    st = ev['status_changes']
    thr = ev.get('chi2_threshold', 1.0) or 1.0
    return [ev['missing_fraction'], sum(k.startswith('line') for k in st), sum(k.startswith('gen') for k in st),
            abs(ev['freq_dev_hz']), float(ev.get('se_converged', False)), ev.get('chi2_J', 10 * thr) / thr,
            float(ev.get('chi2_pass', False)), ev.get('largest_residual', 50.0), ev.get('n_residuals_gt3', 50),
            float(ev.get('chi2_pass_after_removing_largest', False)),
            (ev.get('chi2_J_after_removing_largest', 10 * thr) or 10 * thr) / thr, ev['max_voltage_change_pu']]


def raw_feat(r):
    z = np.array([np.nan if v is None else v for v in r['z']], float)
    zp = np.array(r['z_prev'], float)
    sd = np.array(r['sd'], float)
    miss = np.isnan(z)
    d = np.where(miss, 0.0, (z - zp) / sd)
    st = r['evidence']['status_changes']
    return np.concatenate([np.where(miss, 0.0, z), d, miss.astype(float),
                           [sum(k.startswith('line') for k in st), sum(k.startswith('gen') for k in st), r['evidence']['freq_dev_hz']]])


def stat_score(r):
    z = np.array([np.nan if v is None else v for v in r['z']], float)
    d = np.abs((z - np.array(r['z_prev'])) / (np.array(r['sd']) * np.sqrt(2)))
    return float(np.nanmax(d)) if np.isfinite(d).any() else 99.0


def metrics(y, p):
    y, p = np.array(y), np.array(p)
    out = {'n': int(len(y)), 'acc': float((y == p).mean()), 'macro_f1': float(f1_score(y, p, labels=CLASSES, average='macro', zero_division=0))}
    out['recall'] = {c: float((p[y == c] == c).mean()) if (y == c).any() else None for c in CLASSES}
    out['precision'] = {c: float((y[p == c] == c).mean()) if (p == c).any() else None for c in CLASSES}
    an_y, an_p = y != 'NORMAL', p != 'NORMAL'
    out['binary'] = {'precision': float((an_y & an_p).sum() / max(an_p.sum(), 1)), 'recall': float((an_y & an_p).sum() / max(an_y.sum(), 1)),
                     'fpr': float((~an_y & an_p).sum() / max((~an_y).sum(), 1)), 'fnr': float((an_y & ~an_p).sum() / max(an_y.sum(), 1))}
    cy_y, cy_p = y == 'CYBER', p == 'CYBER'
    out['cyber'] = {'recall': float((cy_y & cy_p).sum() / max(cy_y.sum(), 1)),
                    'false_alarm': float((~cy_y & cy_p).sum() / max((~cy_y).sum(), 1))}
    return out


def by_sub(rows, p):
    out = {}
    for s in sorted({r['sub'] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r['sub'] == s]
        out[s] = float(np.mean([p[i] == rows[i]['label'] for i in idx]))
    return out


def run_case(case, phys_model_src=None):
    rows = load(case)
    tr = [r for r in rows if r['rep'] < SPLIT]
    te = [r for r in rows if r['rep'] >= SPLIT]
    ytr = [r['label'] for r in tr]
    yte = [r['label'] for r in te]
    res, preds = {'case': case, 'n_train': len(tr), 'n_test': len(te)}, {r['id']: {'sub': r['sub'], 'label': r['label']} for r in te}
    t0 = time.time(); p = [rule(r['evidence']) for r in te]; dt = (time.time() - t0) / len(te)
    res['D1_rule'] = {**metrics(yte, p), 'by_sub': by_sub(te, p), 'infer_ms': dt * 1e3}
    for r, q in zip(te, p):
        preds[r['id']]['D1_rule'] = q
    # D2: threshold = 99th percentile of the normal training snapshots
    thr = float(np.percentile([stat_score(r) for r in tr if r['label'] == 'NORMAL'], 99))
    sc = [stat_score(r) for r in te]
    an = np.array([s > thr for s in sc]); yb = np.array([y != 'NORMAL' for y in yte])
    res['D2_stat'] = {'threshold': thr, 'binary': {'precision': float((an & yb).sum() / max(an.sum(), 1)), 'recall': float((an & yb).sum() / max(yb.sum(), 1)),
                                                   'fpr': float((an & ~yb).sum() / max((~yb).sum(), 1)), 'fnr': float((~an & yb).sum() / max(yb.sum(), 1))}}
    Xr_tr = np.array([raw_feat(r) for r in tr]); Xr_te = np.array([raw_feat(r) for r in te])
    rf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=2).fit(Xr_tr, ytr)
    t0 = time.time(); p = list(rf.predict(Xr_te)); dt = (time.time() - t0) / len(te)
    res['D3_rf_raw'] = {**metrics(yte, p), 'by_sub': by_sub(te, p), 'infer_ms': dt * 1e3}
    for r, q in zip(te, p):
        preds[r['id']]['D3_rf_raw'] = q
    scl = StandardScaler().fit(Xr_tr)
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600, random_state=0, early_stopping=True).fit(scl.transform(Xr_tr), ytr)
    t0 = time.time(); p = list(mlp.predict(scl.transform(Xr_te))); dt = (time.time() - t0) / len(te)
    res['D4_mlp_raw'] = {**metrics(yte, p), 'by_sub': by_sub(te, p), 'infer_ms': dt * 1e3}
    for r, q in zip(te, p):
        preds[r['id']]['D4_mlp_raw'] = q
    Xp_tr = np.array([phys_feat(r['evidence']) for r in tr]); Xp_te = np.array([phys_feat(r['evidence']) for r in te])
    gb = GradientBoostingClassifier(random_state=0).fit(Xp_tr, ytr)
    t0 = time.time(); p = list(gb.predict(Xp_te)); dt = (time.time() - t0) / len(te)
    res['D5_gb_phys'] = {**metrics(yte, p), 'by_sub': by_sub(te, p), 'infer_ms': dt * 1e3}
    for r, q in zip(te, p):
        preds[r['id']]['D5_gb_phys'] = q
    if phys_model_src is not None:                          # cross-system transfer of the physics-feature model
        src = [r for r in load(phys_model_src)]
        gb2 = GradientBoostingClassifier(random_state=0).fit(np.array([phys_feat(r['evidence']) for r in src]), [r['label'] for r in src])
        p = list(gb2.predict(Xp_te))
        res['D5_gb_phys_transfer'] = {**metrics(yte, p), 'by_sub': by_sub(te, p), 'trained_on': phys_model_src}
    # SE evidence cost (time per scenario is measured in the generator log; here the tool call count is reported)
    os.makedirs(os.path.join(ROOT, 'results', 'e2'), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, 'results', 'e2', f'detect_{case}.json'), 'w'), indent=1)
    with open(os.path.join(ROOT, 'results', 'e2', f'pred_{case}.jsonl'), 'w') as f:
        for k, v in preds.items():
            f.write(json.dumps({'id': k, **v}) + '\n')
    print(case, {k: round(v['macro_f1'], 3) for k, v in res.items() if isinstance(v, dict) and 'macro_f1' in v})
    print(case, 'by_sub rule', res['D1_rule']['by_sub'])
    return res


def main():
    run_case('case14')
    if os.path.exists(os.path.join(ROOT, 'data', 'e2_case39.jsonl')):
        run_case('case39', phys_model_src='case14')


if __name__ == '__main__':
    main()
