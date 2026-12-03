"""Revision round 1 (reviewer comments 6, 7, 9).
(a) Tuned machine-learning baselines on the synthetic E2 data: random forest, gradient-boosted trees (XGBoost) and MLP
    on raw measurements, snapshot differences and per-channel normalised-change statistics, with class weighting and
    hyper-parameters chosen by grouped cross-validation on the training repetitions only.
(b) Sensitivity of the rule-based detector D1 to its three thresholds, evaluated on the TRAINING repetitions only.
(c) Public Mississippi State / ORNL power-system attack dataset ('triple': NoEvents / Natural / Attack, 4 relays with
    PMU measurements, relay and Snort logs): the same detector families, split by scenario file (files 1-10 train,
    11-15 test) so that no scenario appears in both sets.
Writes results/e2/ml_tuned.json.  usage: python e2_ml_tuned.py"""
import glob
import json
import os
import time

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from e2_detect import SPLIT, load, raw_feat, rule
from e2_sim import CLASSES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def feats(r):
    """Raw measurements and differences (as D3/D4) plus normalised-change statistics."""
    base = raw_feat(r)
    z = np.array([np.nan if v is None else v for v in r['z']], float)
    d = np.abs((z - np.array(r['z_prev'])) / np.array(r['sd']))
    d = d[np.isfinite(d)]
    extra = [d.max() if d.size else 0, d.mean() if d.size else 0, (d > 3).sum(), (d > 6).sum(), np.isnan(z).mean()]
    return np.concatenate([base, extra])


def tuned_models():
    return {
        'RF_tuned': (RandomForestClassifier(random_state=0, n_jobs=2, class_weight='balanced'),
                     {'n_estimators': [300, 600], 'max_depth': [None, 20], 'min_samples_leaf': [1, 3]}),
        'XGB_tuned': (XGBClassifier(random_state=0, n_jobs=2, tree_method='hist', eval_metric='mlogloss'),
                      {'n_estimators': [300, 600], 'max_depth': [4, 8], 'learning_rate': [0.05, 0.1]}),
        'MLP_tuned': (make_pipeline(StandardScaler(), MLPClassifier(max_iter=800, early_stopping=True, random_state=0)),
                      {'mlpclassifier__hidden_layer_sizes': [(256, 128), (128,)], 'mlpclassifier__alpha': [1e-4, 1e-2]}),
    }


# Hyper-parameters selected by the full grid search of the first complete run (log of 2 Dec 2026, notes/logs/
# ml_tuned.log). With FIXED=1 the models are refitted once with these values, which reproduces the refit of
# GridSearchCV exactly (same data, same random_state). The MSU MLP grid did not finish within the compute budget;
# it uses the setting selected on both synthetic systems.
BEST = {
    'case14': {'RF_tuned': {'max_depth': 20, 'min_samples_leaf': 1, 'n_estimators': 300},
               'XGB_tuned': {'learning_rate': 0.05, 'max_depth': 4, 'n_estimators': 300},
               'MLP_tuned': {'mlpclassifier__alpha': 0.0001, 'mlpclassifier__hidden_layer_sizes': (128,)}},
    'case39': {'RF_tuned': {'max_depth': 20, 'min_samples_leaf': 3, 'n_estimators': 600},
               'XGB_tuned': {'learning_rate': 0.05, 'max_depth': 4, 'n_estimators': 300},
               'MLP_tuned': {'mlpclassifier__alpha': 0.0001, 'mlpclassifier__hidden_layer_sizes': (128,)}},
    'msu': {'RF_tuned': {'max_depth': 20, 'min_samples_leaf': 3, 'n_estimators': 300},
            'XGB_tuned': {'learning_rate': 0.05, 'max_depth': 4, 'n_estimators': 300},
            'MLP_tuned': {'mlpclassifier__alpha': 0.0001, 'mlpclassifier__hidden_layer_sizes': (128,)}},
}
FIXED = os.environ.get('FIXED') == '1'


class _Fixed:
    """Stand-in for GridSearchCV that fits one fixed parameter set."""

    def __init__(self, est, params):
        self.est = est.set_params(**params); self.best_params_ = params; self.best_score_ = float('nan')

    def fit(self, X, y, groups=None, **kw):
        self.est.fit(X, y, **kw); return self

    def predict(self, X):
        return self.est.predict(X)


def fit_eval(Xtr, ytr, gtr, Xte, yte, labels, ctx=None):
    enc = LabelEncoder().fit(labels)
    out = {}
    for name, (est, grid) in tuned_models().items():
        t0 = time.time()
        if FIXED and ctx:
            gs = _Fixed(est, BEST[ctx][name])
        else:
            gs = GridSearchCV(est, grid, cv=GroupKFold(n_splits=4), scoring='f1_macro', n_jobs=1)
        kw = {}
        if name == 'XGB_tuned':
            kw = {'sample_weight': compute_sample_weight('balanced', ytr)}
        elif name == 'MLP_tuned':
            kw = {}
        gs.fit(Xtr, enc.transform(ytr), groups=gtr, **kw)
        p = enc.inverse_transform(gs.predict(Xte))
        out[name] = {'macro_f1': float(f1_score(yte, p, labels=labels, average='macro', zero_division=0)),
                     'acc': float(accuracy_score(yte, p)), 'best_params': {k: list(v) if isinstance(v, tuple) else v for k, v in gs.best_params_.items()},
                     'cv_f1': float(gs.best_score_), 'fixed_refit': bool(FIXED and ctx),
                     'fit_s': time.time() - t0, 'pred': list(p)}
        print(name, round(out[name]['macro_f1'], 3), gs.best_params_, flush=True)
    return out


def synthetic(case):
    rows = load(case)
    tr = [r for r in rows if r['rep'] < SPLIT]; te = [r for r in rows if r['rep'] >= SPLIT]
    Xtr = np.array([feats(r) for r in tr]); Xte = np.array([feats(r) for r in te])
    res = fit_eval(Xtr, [r['label'] for r in tr], [r['rep'] % 4 for r in tr], Xte, [r['label'] for r in te], CLASSES, ctx=case)
    for k, v in res.items():
        p = np.array(v.pop('pred')); y = np.array([r['label'] for r in te]); nrm = y == 'NORMAL'
        v['fpr_normal'] = float((p[nrm] != 'NORMAL').mean())
        st = np.array([r['sub'] == 'fdi_stealthy' for r in te])
        v['stealth_cyber'] = float((p[st] == 'CYBER').mean())
        v['cyber_recall'] = float((p[y == 'CYBER'] == 'CYBER').mean())
    return res


def d1_sensitivity(case):
    rows = [r for r in load(case) if r['rep'] < SPLIT]
    y = [r['label'] for r in rows]

    def dof_of(thr):
        return brentq(lambda k: chi2.ppf(0.99, k) - thr, 1, 5000)
    out = []
    for lvl in (0.95, 0.99, 0.999):
        for miss in (0.05, 0.10, 0.20):
            for df in (0.02, 0.05, 0.10):
                p = []
                for r in rows:
                    ev = dict(r['evidence'])
                    if ev.get('se_converged') and 'chi2_threshold' in ev:
                        k = dof_of(ev['chi2_threshold'])
                        t = chi2.ppf(lvl, k)
                        ev['chi2_pass'] = ev['chi2_J'] <= t
                        ev['chi2_pass_after_removing_largest'] = (ev.get('chi2_J_after_removing_largest') or 1e9) <= t
                    p.append(rule_t(ev, miss, df))
                out.append({'chi2_level': lvl, 'missing_thr': miss, 'df_thr': df,
                            'train_macro_f1': float(f1_score(y, p, labels=CLASSES, average='macro', zero_division=0))})
    return out


def rule_t(ev, miss_thr, df_thr):
    if ev['missing_fraction'] > miss_thr:
        return 'DATA_QUALITY'
    if not ev.get('se_converged', False):
        return 'CYBER'
    if ev['status_changes']:
        return 'PHYSICAL_EVENT' if ev['chi2_pass'] else 'CYBER'
    if ev['chi2_pass']:
        return 'PHYSICAL_EVENT' if abs(ev['freq_dev_hz']) > df_thr else 'NORMAL'
    return 'DATA_QUALITY' if ev['chi2_pass_after_removing_largest'] else 'CYBER'


def msu():
    files = sorted(glob.glob(os.path.join(ROOT, 'data', 'msu', 'triple', 'data*.csv')), key=lambda f: int(os.path.basename(f)[4:-4]))
    X, y, g = [], [], []
    m = {'NoEvents': 'NORMAL', 'Natural': 'PHYSICAL_EVENT', 'Attack': 'CYBER'}
    for f in files:
        k = int(os.path.basename(f)[4:-4])
        a = np.genfromtxt(f, delimiter=',', skip_header=1, dtype=str)
        Xf = a[:, :-1].astype(float); Xf[~np.isfinite(Xf)] = 0.0
        X.append(Xf); y += [m[v] for v in a[:, -1]]; g += [k] * len(a)
    X = np.vstack(X); y = np.array(y); g = np.array(g)
    tr = g <= 10; te = g > 10
    labs = ['NORMAL', 'PHYSICAL_EVENT', 'CYBER']
    res = fit_eval(X[tr], list(y[tr]), g[tr] % 4, X[te], list(y[te]), labs, ctx='msu')
    for k, v in res.items():
        p = np.array(v.pop('pred')); yy = y[te]
        v['per_class_recall'] = {c: float((p[yy == c] == c).mean()) for c in labs}
        v['fpr_normal'] = float((p[yy == 'NORMAL'] != 'NORMAL').mean())
    info = {'n_train': int(tr.sum()), 'n_test': int(te.sum()), 'test_counts': {c: int((y[te] == c).sum()) for c in labs}}
    # a stratified sample of 60 test rows for the LLM workflows (20 per class, fixed seed)
    rng = np.random.default_rng(5)
    idx = np.concatenate([rng.choice(np.where(te & (y == c))[0], 20, replace=False) for c in labs])
    hdr = open(files[0]).readline().strip().split(',')[:-1]
    sample = [{'i': int(i), 'label': str(y[i]), 'file': int(g[i]), 'x': dict(zip(hdr, [float(v) for v in X[i]]))} for i in idx]
    json.dump(sample, open(os.path.join(ROOT, 'data', 'msu_llm_sample60.json'), 'w'))
    return {'info': info, 'models': res}


def main():
    out = {}
    for case in ('case14', 'case39'):
        print('== synthetic', case, flush=True)
        out[f'synthetic_{case}'] = synthetic(case)
    out['d1_sensitivity_case14'] = d1_sensitivity('case14')
    print('== MSU', flush=True)
    out['msu'] = msu()
    json.dump(out, open(os.path.join(ROOT, 'results', 'e2', 'ml_tuned.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
