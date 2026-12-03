"""Generate the E2 dataset for one case: N scenarios per subclass, evidence from the physics tools and raw measurements.
usage: python e2_data.py <case> [N]   -> data/e2_<case>.jsonl"""
import json
import os
import sys
import time

import numpy as np

import e2_sim as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    case = sys.argv[1]
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    net = S.base(case)
    lines = S.safe_lines(net)
    out = os.path.join(ROOT, 'data', f'e2_{case}.jsonl')
    done = sum(1 for _ in open(out, encoding='utf-8')) if os.path.exists(out) else 0
    rng = np.random.default_rng({'case14': 2014, 'case39': 2039, 'case118': 2118}[case])
    k, t0 = 0, time.time()
    with open(out, 'a', encoding='utf-8') as f:
        for rep in range(N):
            for sub in S.SUB:
                for _try in range(20):                          # redraw if a disturbed operating point does not converge
                    try:
                        sc = S.scenario(case, net, lines, sub, rng)
                        break
                    except Exception:                           # noqa: BLE001
                        continue
                if k < done:
                    k += 1
                    continue
                ev = S.evidence(sc)
                rec = {'id': f'{case}-{k}', 'case': case, 'rep': rep, 'sub': sub, 'label': sc['label'], 'evidence': ev,
                       'info': {a: (b if not isinstance(b, np.integer) else int(b)) for a, b in sc['info'].items()},
                       'keys': sc['keys'], 'z': [None if np.isnan(v) else round(float(v), 4) for v in sc['z']],
                       'z_prev': [round(float(v), 4) for v in sc['z_prev']], 'sd': [round(float(m[6]), 4) for m in sc['M']]}
                f.write(json.dumps(rec) + '\n')
                f.flush()
                k += 1
                if k % 50 == 0:
                    print(case, k, f'{time.time() - t0:.0f}s', flush=True)
    print(case, 'done', k)


if __name__ == '__main__':
    main()
