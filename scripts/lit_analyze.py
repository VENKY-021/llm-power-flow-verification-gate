"""Evidence map of the included records: publication trend, technologies, applications, generation context,
venue type and abstract-level appraisal indicators. Writes results/lit_summary.json.
usage: python lit_analyze.py"""
import json
import os
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def wilson(k, n, z=1.96):
    if n == 0:
        return [0, 0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [c - h, c + h]


def main():
    inc = [json.loads(l) for l in open(os.path.join(ROOT, 'data', 'lit_included.jsonl'), encoding='utf-8')]
    core = [json.loads(l) for l in open(os.path.join(ROOT, 'data', 'lit_core.jsonl'), encoding='utf-8')]
    S = {'n_included': len(inc), 'n_core': len(core)}
    yr = Counter(r['year'] for r in inc)
    S['by_year'] = {str(y): yr[y] for y in sorted(yr)}
    ty = defaultdict(Counter)
    for r in inc:
        for t in r['tech']:
            ty[t][r['year']] += 1
    S['tech_by_year'] = {t: {str(y): c[y] for y in sorted(yr)} for t, c in ty.items()}
    S['tech'] = dict(Counter(t for r in inc for t in r['tech']).most_common())
    S['app'] = dict(Counter(a for r in inc for a in r['app']).most_common())
    S['gen'] = dict(Counter(g for r in inc for g in r['gen']))
    S['kind'] = dict(Counter(r['kind'] for r in inc))
    S['core_kind'] = dict(Counter(r['kind'] for r in core))
    for k in ('baseline', 'physical', 'repro', 'limits', 'data'):
        n2 = sum(r['q'][k] == 2 for r in core)
        S[f'core_auto_{k}_2'] = n2 / len(core)
    S['core_qsum_mean'] = sum(r['qsum'] for r in core) / len(core)
    # manual sample proportions with Wilson intervals
    chk = json.load(open(os.path.join(ROOT, 'results', 'lit_screen_check.json')))
    m = chk['core_manual']
    S['manual'] = {k: {'share2': m[k]['manual_score2_share'], 'ci2': wilson(round(m[k]['manual_score2_share'] * m['eligible']), m['eligible']),
                       'share_ge1': m[k]['manual_ge1_share']} for k in ('baseline', 'physical', 'repro')}
    S['manual']['n'] = m['eligible']
    # share of 2025-2026 records and of agentic records by year
    S['share_2025_26'] = (yr[2025] + yr[2026]) / len(inc)
    json.dump(S, open(os.path.join(ROOT, 'results', 'lit_summary.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in S.items() if k not in ('tech_by_year',)}, indent=1))


if __name__ == '__main__':
    main()
