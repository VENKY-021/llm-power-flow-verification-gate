"""Two-rater appraisal of the 100-record sample (revision round 1).
Rater A: data/rater_A_ratings.csv. Rater B: the filled sheet Rater_sheet_for_Saraswathi.xlsx (paper folder).
Writes results/appraisal2.json and latex/macros_appraisal.tex. If rater B has not filled the sheet, rater A values are
reported and the agreement macros read 'pending' (the round checks flag this).  usage: python lit_appraisal2.py"""
import csv
import json
import os

from openpyxl import load_workbook
from sklearn.metrics import cohen_kappa_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRIT = ['eligible', 'problem', 'method', 'data', 'baseline', 'physical', 'repro', 'limits']


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0, c - h), min(1, c + h))


def as_int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def main():
    A = {int(r['no']): {k: as_int(r[k]) for k in CRIT} | {'basis': r['basis']}
         for r in csv.DictReader(open(os.path.join(ROOT, 'data', 'rater_A_ratings.csv')))}
    B = {}
    pb = os.path.join(ROOT, 'Rater_sheet_for_Saraswathi.xlsx')
    if os.path.exists(pb):
        ws = load_workbook(pb, data_only=True)['Ratings']
        for row in ws.iter_rows(min_row=2, values_only=True):
            if row[0] is None:
                continue
            vals = {k: as_int(v) for k, v in zip(CRIT, row[7:15])}
            if vals['eligible'] is not None:
                B[int(row[0])] = vals | {'basis': row[6]}
    M = {'ApSample': str(len(A)), 'ApFullText': str(sum(a['basis'] == 'F' for a in A.values()))}
    out = {'n': len(A), 'rater_B_complete': len(B) >= 95}
    elA = [n for n, a in A.items() if a['eligible'] == 1]
    M['ApEligA'] = str(len(elA)); out['n_eligible'] = len(elA)
    if out['rater_B_complete']:
        ids = sorted(set(A) & set(B))
        out['kappa_eligible'] = cohen_kappa_score([A[i]['eligible'] for i in ids], [B[i]['eligible'] for i in ids])
        both = [i for i in ids if A[i]['eligible'] == 1 and B[i]['eligible'] == 1]
        out['n_eligible'] = len(both)
        M['ApEligB'] = str(sum(B[i]['eligible'] == 1 for i in ids)); M['ApEligBoth'] = str(len(both))
        M['ApKappaElig'] = f'{out["kappa_eligible"]:.2f}'
        for k, n in (('baseline', 'Base'), ('physical', 'Phys'), ('repro', 'Repro'), ('limits', 'Lim'), ('data', 'Data')):
            a = [A[i][k] or 0 for i in both]; b = [B[i][k] or 0 for i in both]
            kw = cohen_kappa_score(a, b, weights='linear') if len(set(a) | set(b)) > 1 else 1.0
            k2 = sum(x == 2 and y == 2 for x, y in zip(a, b)); ci = wilson(k2, len(both))
            out[k] = {'kappa_w': kw, 'both2': k2 / len(both), 'ci': ci, 'A2': sum(x == 2 for x in a) / len(both),
                      'B2': sum(y == 2 for y in b) / len(both)}
            M[f'ApKappa{n}'] = f'{kw:.2f}'; M[f'Ap{n}'] = f'{100 * k2 / len(both):.0f}'
            M[f'Ap{n}CI'] = f'{100 * ci[0]:.0f}--{100 * ci[1]:.0f}'
            M[f'Ap{n}A'] = f'{100 * out[k]["A2"]:.0f}'; M[f'Ap{n}B'] = f'{100 * out[k]["B2"]:.0f}'
    else:
        for k, n in (('baseline', 'Base'), ('physical', 'Phys'), ('repro', 'Repro'), ('limits', 'Lim'), ('data', 'Data')):
            a = [A[i][k] or 0 for i in elA]; k2 = sum(x == 2 for x in a); ci = wilson(k2, len(elA))
            out[k] = {'A2': k2 / len(elA), 'ci': ci}
            M[f'Ap{n}A'] = f'{100 * k2 / len(elA):.0f}'; M[f'Ap{n}'] = M[f'Ap{n}A']
            M[f'Ap{n}CI'] = f'{100 * ci[0]:.0f}--{100 * ci[1]:.0f}'; M[f'ApKappa{n}'] = 'pending'; M[f'Ap{n}B'] = 'pending'
        M['ApKappaElig'] = 'pending'; M['ApEligB'] = 'pending'; M['ApEligBoth'] = 'pending'
    # split by rating basis (F: open full text, A: abstract only); the abstract basis under-counts what studies do
    pool = sorted(set(A) & set(B)) if out['rater_B_complete'] else sorted(A)
    for basis, tag in (('F', 'FT'), ('A', 'Abs')):
        if out['rater_B_complete']:
            ids = [i for i in pool if A[i]['basis'] == basis and A[i]['eligible'] == 1 and B[i]['eligible'] == 1]
            ok = lambda i, k: (A[i][k] or 0) == 2 and (B[i][k] or 0) == 2
        else:
            ids = [i for i in pool if A[i]['basis'] == basis and A[i]['eligible'] == 1]
            ok = lambda i, k: (A[i][k] or 0) == 2
        out[f'basis_{basis}'] = {'n': len(ids)}
        M[f'Ap{tag}N'] = str(len(ids))
        for k, n in (('baseline', 'Base'), ('physical', 'Phys'), ('repro', 'Repro'), ('limits', 'Lim'), ('data', 'Data')):
            k2 = sum(ok(i, k) for i in ids); ci = wilson(k2, len(ids))
            out[f'basis_{basis}'][k] = {'share2': k2 / max(1, len(ids)), 'ci': ci}
            M[f'Ap{tag}{n}'] = f'{100 * k2 / max(1, len(ids)):.0f}'
            M[f'Ap{tag}{n}CI'] = f'{100 * ci[0]:.0f}--{100 * ci[1]:.0f}'
    json.dump(out, open(os.path.join(ROOT, 'results', 'appraisal2.json'), 'w'), indent=1)
    with open(os.path.join(ROOT, 'latex', 'macros_appraisal.tex'), 'w') as f:
        f.write('% generated by scripts/lit_appraisal2.py -- do not edit\n')
        for k in sorted(M):
            f.write(f'\\newcommand{{\\{k}}}{{{M[k]}}}\n')
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if not isinstance(v, dict)}),
          {k: M[k] for k in M if k.startswith('Ap')})


if __name__ == '__main__':
    main()
