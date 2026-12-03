"""E1 revision runner (reviewer round 1). Same tasks, tools and gate as e1_run.py, plus:
- attempt budget A (default 5); outcomes for A = 1, 3 are obtained by truncating the logged attempt sequence,
  which is identical up to that point because decoding is deterministic (temperature 0, fixed seed);
- every attempt is logged with the candidate answer graded against the reference, so the gate's false-rejection
  rate can be measured;
- for every attempt the gate also records whether the model's network satisfies the specification and the values
  recomputed from that network, graded against the reference; this defines the verify-and-correct gate W3c offline
  (W3c returns the recomputed values at the first attempt whose network passes the specification checks);
- prompt variants v1 (original wording), v2 (flow defined as a formula), v3 (reworded task, bullet list).
usage: python e1_run2.py <model> <W2|W3> [A] [variant] [cases]"""
import json
import os
import sys
import tempfile
import warnings

import numpy as np
import pandapower as pp

import llm
from e1_run import JSON_FMT, KEYS, QUESTION, SYS_TOOL, code_of, grade, parse_json, run_code, tol_ok
from e1_tasks import VHI, VLO

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = {'v1': QUESTION,
     'v2': QUESTION.replace('the index of the line with the largest active power flow magnitude (larger of the two line ends)',
                            'the index of the line with the largest value of max(|p_from_mw|, |p_to_mw|) (the larger of the '
                            'two line-end flows, not their difference or sum)'),
     'v3': ('Solve the AC power flow of the modified network and report six quantities:\n'
            '- v_min_pu: lowest bus voltage magnitude (p.u.)\n- v_min_bus: index of that bus\n'
            '- p_loss_mw: total active losses of all lines and transformers (MW)\n'
            '- max_flow_line: index of the most loaded line, where the loading of a line is the larger of its two end '
            'active power flows in absolute value\n- max_flow_mw: that larger end flow (MW)\n'
            f'- n_v_viol: number of buses with voltage below {VLO} or above {VHI} p.u.')}


def gate(ans, spec, net_path):
    """Returns (violations, spec_ok, own): spec_ok means the model's network converges, matches the task
    specification and is physically plausible; own are the six quantities recomputed from that network."""
    if net_path is None:
        return ['the network state could not be saved after your code; do not delete or re-create `net`'], False, None
    net = pp.from_json(net_path)
    try:
        pp.runpp(net, numba=False)
    except Exception:                                          # noqa: BLE001
        return ['the modified network does not converge in an AC power flow'], False, None
    v = []
    lp = float(net.load.p_mw[net.load.in_service].sum()); lq = float(net.load.q_mvar[net.load.in_service].sum())
    if abs(lp - spec['expected_load_p_mw']) > 1e-3 * spec['expected_load_p_mw']:
        v.append(f'total active load is {lp:.2f} MW but the stated modifications give {spec["expected_load_p_mw"]:.2f} MW')
    if abs(lq - spec['expected_load_q_mvar']) > 1e-3 * abs(spec['expected_load_q_mvar']) + 1e-3:
        v.append(f'total reactive load is {lq:.2f} Mvar but the stated modifications give {spec["expected_load_q_mvar"]:.2f} Mvar')
    nl = int(net.line.in_service.sum())
    if nl != spec['n_lines_in_service']:
        v.append(f'{nl} lines are in service but the task requires {spec["n_lines_in_service"]}')
    if spec['kind'] == 'line_out' and bool(net.line.in_service[spec['line']]):
        v.append(f'line {spec["line"]} is still in service')
    vm = net.res_bus.vm_pu.dropna()
    if (vm < 0.8).any() or (vm > 1.2).any():
        v.append('bus voltages outside 0.8-1.2 p.u.: physically implausible operating point')
    pg = float(net.res_ext_grid.p_mw.sum() + net.res_gen.p_mw.sum() + (net.res_sgen.p_mw.sum() if len(net.sgen) else 0))
    pl = float(net.res_load.p_mw.sum() + (net.res_shunt.p_mw.sum() if len(net.shunt) else 0))
    loss = float(net.res_line.pl_mw.sum() + (net.res_trafo.pl_mw.sum() if len(net.trafo) else 0))
    if abs(pg - pl - loss) > 1e-3 * pg:
        v.append(f'active power balance residual {pg - pl - loss:.3f} MW')
    spec_ok = not v
    flow = np.maximum(net.res_line.p_from_mw.abs(), net.res_line.p_to_mw.abs()).fillna(0)
    own = {'v_min_pu': float(vm.min()), 'v_min_bus': int(vm.idxmin()), 'p_loss_mw': loss, 'max_flow_line': int(flow.idxmax()),
           'max_flow_mw': float(flow.max()), 'n_v_viol': int(((vm < VLO) | (vm > VHI)).sum())}
    if isinstance(ans, dict) and all(k in ans for k in KEYS):
        for k in KEYS:
            if not tol_ok(k, ans.get(k), own[k]):
                v.append(f'reported {k} = {ans.get(k)} is inconsistent with the solved network ({own[k]:.4g})')
    else:
        v.append('the printed JSON does not contain all six keys')
    return v, spec_ok, own


def run_task(model, wf, t, workdir, A, variant):
    rec = {'id': t['id'], 'case': t['case'], 'n_bus': t['n_bus'], 'model': model, 'wf': wf, 'A': A, 'variant': variant,
           'attempts': [], 'calls': []}
    msgs = [{'role': 'system', 'content': SYS_TOOL.replace('{case}', t['case'])},
            {'role': 'user', 'content': f'Modifications: {t["text"]}\n\n{Q[variant]}'}]
    for a in range(A):
        r = llm.chat(model, msgs)
        call = {k: r[k] for k in ('wall_s', 'prompt_tokens', 'gen_tokens')}
        msgs.append({'role': 'assistant', 'content': r['text']})
        att = {'k': a + 1}
        code = code_of(r['text'])
        if code is None:
            att['type'] = 'no_code'
            rec['attempts'].append(att); rec['calls'].append(call)
            msgs.append({'role': 'user', 'content': 'No ```python code block was found. Reply with one code block.'})
            continue
        out, err, dt, netp = run_code(code, t['case'], workdir)
        call['exec_s'] = dt
        rec['calls'].append(call)
        cand = parse_json(out)
        viol, spec_ok, own = gate(cand, t['spec'], netp)
        att.update({'spec_ok': spec_ok, 'own_correct': bool(own is not None and all(grade(own, t['ref'])[0].values()))})
        if cand is None:
            att['type'] = 'exec_error'
            rec['attempts'].append(att)
            tail = (err or out or 'no output').strip().splitlines()[-6:]
            msgs.append({'role': 'user', 'content': 'The code failed or printed no JSON. Output:\n' + '\n'.join(tail) + '\nFix the code.'})
            continue
        ok, _ = grade(cand, t['ref'])
        att.update({'type': 'answer', 'cand': cand, 'cand_field_ok': ok, 'cand_correct': all(ok.values()), 'gate_pass': not viol,
                    'viol': viol})
        rec['attempts'].append(att)
        if wf == 'W2' or not viol:
            break
        msgs.append({'role': 'user', 'content': 'Verification failed: ' + '; '.join(viol) + '. Correct the code.'})
    rec['raw'] = msgs[-1]['content'][-1200:]
    return rec


def main():
    model, wf = sys.argv[1], sys.argv[2]
    A = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    variant = sys.argv[4] if len(sys.argv) > 4 else 'v1'
    cases = sys.argv[5].split(',') if len(sys.argv) > 5 else None
    tasks = json.load(open(os.path.join(ROOT, 'data', 'e1_tasks.json')))
    if cases == ['new']:                                     # the 24 tasks added in the revision (index 6-11 per system)
        tasks = [t for t in tasks if int(t['id'].rsplit('-', 1)[1]) >= 6]
    elif cases == ['orig']:                                  # the 24 first-round tasks (index 0-5 per system)
        tasks = [t for t in tasks if int(t['id'].rsplit('-', 1)[1]) < 6]
    elif cases and cases[0].startswith('orig:'):             # first-round tasks of the listed systems
        cs = cases[0][5:].split('+') if len(cases) == 1 else [cases[0][5:]] + cases[1:]
        tasks = [t for t in tasks if int(t['id'].rsplit('-', 1)[1]) < 6 and t['case'] in cs]
    elif cases:
        tasks = [t for t in tasks if t['case'] in cases]
    os.makedirs(os.path.join(ROOT, 'results', 'e1v2'), exist_ok=True)
    out = os.path.join(ROOT, 'results', 'e1v2', f'{model.replace(":", "_")}__{wf}_A{A}_{variant}.jsonl')
    done = {json.loads(l)['id'] for l in open(out, encoding='utf-8')} if os.path.exists(out) else set()
    wd = tempfile.mkdtemp(prefix='e1v2_')
    for t in tasks:
        if t['id'] in done:
            continue
        rec = run_task(model, wf, t, wd, A, variant)
        with open(out, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
        last = rec['attempts'][-1] if rec['attempts'] else {}
        print(model, wf, variant, t['id'], len(rec['attempts']), last.get('type'), last.get('cand_correct'),
              last.get('gate_pass'), flush=True)


if __name__ == '__main__':
    main()
