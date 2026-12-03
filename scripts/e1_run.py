"""Run E1 for one model and one workflow over all tasks (resumable).
W1 = LLM alone (network data in the prompt, answer from reasoning);
W2 = LLM + Python/pandapower execution tool, error feedback, at most 3 attempts;
W3 = W2 + physics and specification verification gate (no access to the reference), same 3-attempt budget;
     answers that still fail the gate are withheld and escalated to the engineer.
usage: python e1_run.py <model> <W1|W2|W3>"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np
import pandapower as pp

import llm
from e1_tasks import VHI, VLO

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
KEYS = ['v_min_pu', 'v_min_bus', 'p_loss_mw', 'max_flow_line', 'max_flow_mw', 'n_v_viol']
MAX_ATT = 3
QUESTION = ('Report, after solving the AC power flow of the modified network: (1) v_min_pu, the minimum bus voltage '
            'magnitude in p.u.; (2) v_min_bus, the bus index where it occurs; (3) p_loss_mw, the total active power losses '
            'of all lines and transformers in MW; (4) max_flow_line, the index of the line with the largest active power '
            'flow magnitude (larger of the two line ends); (5) max_flow_mw, that flow in MW; (6) n_v_viol, the number of '
            f'buses with voltage outside [{VLO}, {VHI}] p.u.')
JSON_FMT = '{"v_min_pu": float, "v_min_bus": int, "p_loss_mw": float, "max_flow_line": int, "max_flow_mw": float, "n_v_viol": int}'


def tol_ok(k, a, r):
    try:
        a = float(a)
    except (TypeError, ValueError):
        return False
    if k in ('v_min_bus', 'max_flow_line', 'n_v_viol'):
        return int(round(a)) == int(r)
    if k == 'v_min_pu':
        return abs(a - r) <= 0.002
    return abs(a - r) <= max(1.0 if k == 'max_flow_mw' else 0.5, 0.02 * abs(r))


def grade(ans, ref):
    if not isinstance(ans, dict):
        return {k: False for k in KEYS}, None
    ok = {k: tol_ok(k, ans.get(k), ref[k]) for k in KEYS}
    rel = {}
    for k in ('v_min_pu', 'p_loss_mw', 'max_flow_mw'):
        try:
            rel[k] = abs(float(ans.get(k)) - ref[k]) / max(abs(ref[k]), 1e-6) * 100
        except (TypeError, ValueError):
            rel[k] = None
    return ok, rel


def parse_json(s):
    m = re.findall(r'\{[^{}]*\}', s or '', re.S)
    for c in reversed(m):
        try:
            d = json.loads(c)
            if any(k in d for k in KEYS):
                return d
        except json.JSONDecodeError:
            continue
    return None


def data_tables(case):
    net = pp.from_json(os.path.join(ROOT, 'data', 'e1', case + '.json'))
    L = ['Base power 100 MVA. Bus table (index, nominal kV):']
    L += [f'{i},{r.vn_kv:g}' for i, r in net.bus.iterrows()]
    L.append('Loads (bus, P MW, Q Mvar):')
    L += [f'{int(r.bus)},{r.p_mw:.2f},{r.q_mvar:.2f}' for _, r in net.load.iterrows()]
    L.append('Slack (bus, V p.u.):')
    L += [f'{int(r.bus)},{r.vm_pu:.4f}' for _, r in net.ext_grid.iterrows()]
    L.append('Generators PV (bus, P MW, V p.u.):')
    L += [f'{int(r.bus)},{r.p_mw:.2f},{r.vm_pu:.4f}' for _, r in net.gen.iterrows()]
    L.append('Lines (index, from bus, to bus, R ohm, X ohm, B uS total):')
    L += [f'{i},{int(r.from_bus)},{int(r.to_bus)},{r.r_ohm_per_km*r.length_km:.3f},{r.x_ohm_per_km*r.length_km:.3f},'
          f'{2*np.pi*50*r.c_nf_per_km*r.length_km*1e-3:.2f}' for i, r in net.line.iterrows()]
    if len(net.trafo):
        L.append('Transformers (hv bus, lv bus, rating MVA, vk %, vkr %, tap ratio):')
        L += [f'{int(r.hv_bus)},{int(r.lv_bus)},{r.sn_mva:g},{r.vk_percent:.3f},{r.vkr_percent:.3f},'
              f'{1 + (r.tap_pos - r.tap_neutral) * r.tap_step_percent / 100 if r.tap_step_percent == r.tap_step_percent else 1:.4f}'
              for _, r in net.trafo.iterrows()]
    if len(net.shunt):
        L.append('Shunts (bus, Q Mvar at 1 p.u., negative = capacitive):')
        L += [f'{int(r.bus)},{r.q_mvar:.2f}' for _, r in net.shunt.iterrows()]
    return '\n'.join(L)


SYS_W1 = ('You are a power system engineer. Answer from the data given. Think briefly, then end your reply with one JSON '
          'object exactly in this format: ' + JSON_FMT)
SYS_TOOL = ('You are a power system engineer with a Python tool. A pandapower 3.5 network object named `net` (IEEE {case}, '
            'pandapower indices) is already loaded, and `pp` (pandapower), `np` (numpy) and `json` are imported. '
            'Write ONE ```python code block that applies the stated modifications to `net`, runs pp.runpp(net), computes '
            'the requested quantities and prints exactly one line: json.dumps(result) with keys ' + JSON_FMT + '. '
            'Useful tables: net.load (bus, p_mw, q_mvar), net.line (in_service), pp.create_load(net, bus, p_mw, q_mvar), '
            'net.res_bus.vm_pu, net.res_line (pl_mw, p_from_mw, p_to_mw), net.res_trafo.pl_mw. Do not re-create `net`.')

PRE = ('import json, warnings\nwarnings.filterwarnings("ignore")\nimport numpy as np\nimport pandapower as pp\n'
       'net = pp.from_json(r"{base}")\n')
POST = '\npp.to_json(net, r"{out}")\n'


def run_code(code, case, workdir):
    base = os.path.join(ROOT, 'data', 'e1', case + '.json')
    out = os.path.join(workdir, 'net_out.json')
    if os.path.exists(out):
        os.remove(out)
    src = PRE.format(base=base) + code + POST.format(out=out)
    f = os.path.join(workdir, 'job.py')
    open(f, 'w', encoding='utf-8').write(src)
    t0 = time.time()
    try:
        p = subprocess.run([PY, '-I', f], capture_output=True, text=True, timeout=120, cwd=workdir)
        return p.stdout, p.stderr, time.time() - t0, (out if os.path.exists(out) else None)
    except subprocess.TimeoutExpired:
        return '', 'TimeoutExpired: code ran longer than 120 s', time.time() - t0, None


def verify(ans, spec, net_path):
    """Physics and specification gate. Uses the task statement and the model's own solved network, never the reference."""
    v = []
    if not isinstance(ans, dict) or not all(k in ans for k in KEYS):
        return ['the printed JSON does not contain all six keys']
    if net_path is None:
        return ['the network state could not be saved after your code; do not delete or re-create `net`']
    net = pp.from_json(net_path)
    try:
        pp.runpp(net, numba=False)                          # re-solve the network exactly as the model left it
    except Exception:                                      # noqa: BLE001
        return ['the modified network does not converge in an AC power flow']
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
    flow = np.maximum(net.res_line.p_from_mw.abs(), net.res_line.p_to_mw.abs()).fillna(0)
    own = {'v_min_pu': float(vm.min()), 'v_min_bus': int(vm.idxmin()), 'p_loss_mw': loss, 'max_flow_line': int(flow.idxmax()),
           'max_flow_mw': float(flow.max()), 'n_v_viol': int(((vm < VLO) | (vm > VHI)).sum())}
    for k in KEYS:
        if not tol_ok(k, ans.get(k), own[k]):
            v.append(f'reported {k} = {ans.get(k)} is inconsistent with the solved network ({own[k]:.4g})')
    return v


def code_of(s):
    m = re.findall(r'```(?:python)?\s*\n(.*?)```', s or '', re.S)
    return m[-1] if m else None


def run_task(model, wf, t, workdir):
    rec = {'id': t['id'], 'case': t['case'], 'n_bus': t['n_bus'], 'model': model, 'wf': wf, 'calls': [], 'attempts': 0,
           'exec_errors': 0, 'gate_rejections': 0, 'gate_msgs': [], 'escalated': False}
    if wf == 'W1':
        msgs = [{'role': 'system', 'content': SYS_W1},
                {'role': 'user', 'content': f'IEEE {t["case"]} network data:\n{data_tables(t["case"])}\n\nModifications: {t["text"]}\n\n{QUESTION}'}]
        ans = None
        for a in range(MAX_ATT):                              # retries only for unparsable replies
            r = llm.chat(model, msgs, num_ctx=16384)
            rec['calls'].append({k: r[k] for k in ('wall_s', 'prompt_tokens', 'gen_tokens')})
            rec['attempts'] = a + 1
            ans = parse_json(r['text'])
            rec['raw'] = r['text'][-1500:]
            if ans is not None:
                break
            msgs += [{'role': 'assistant', 'content': r['text']},
                     {'role': 'user', 'content': 'End your reply with the JSON object in the required format.'}]
    else:
        msgs = [{'role': 'system', 'content': SYS_TOOL.replace('{case}', t['case'])},
                {'role': 'user', 'content': f'Modifications: {t["text"]}\n\n{QUESTION}'}]
        ans = None
        for a in range(MAX_ATT):
            rec['attempts'] = a + 1
            r = llm.chat(model, msgs)
            rec['calls'].append({k: r[k] for k in ('wall_s', 'prompt_tokens', 'gen_tokens')})
            msgs.append({'role': 'assistant', 'content': r['text']})
            code = code_of(r['text'])
            if code is None:
                rec['exec_errors'] += 1
                msgs.append({'role': 'user', 'content': 'No ```python code block was found. Reply with one code block.'})
                continue
            out, err, dt, netp = run_code(code, t['case'], workdir)
            rec['calls'][-1]['exec_s'] = dt
            cand = parse_json(out)
            if cand is None:
                rec['exec_errors'] += 1
                tail = (err or out or 'no output').strip().splitlines()[-6:]
                msgs.append({'role': 'user', 'content': 'The code failed or printed no JSON. Output:\n' + '\n'.join(tail) + '\nFix the code.'})
                continue
            if wf == 'W2':
                ans = cand
                break
            viol = verify(cand, t['spec'], netp)
            if not viol:
                ans = cand
                break
            rec['gate_rejections'] += 1
            rec['gate_msgs'].append(viol)
            msgs.append({'role': 'user', 'content': 'Verification failed: ' + '; '.join(viol) + '. Correct the code.'})
        if wf == 'W3' and ans is None:
            rec['escalated'] = True
        rec['raw'] = msgs[-1]['content'][-1500:] if msgs else ''
    rec['answer'] = ans
    ok, rel = grade(ans, t['ref'])
    rec['field_ok'] = ok
    rec['rel_err_pct'] = rel
    rec['delivered'] = ans is not None
    rec['correct'] = bool(ans is not None and all(ok.values()))
    rec['wall_s'] = sum(c['wall_s'] + c.get('exec_s', 0) for c in rec['calls'])
    return rec


def main():
    model, wf = sys.argv[1], sys.argv[2]
    if model.startswith('llama') and wf == 'W1':            # compute budget: the second model family runs W2/W3 only
        return
    tasks = json.load(open(os.path.join(ROOT, 'data', 'e1_tasks.json')))
    if len(sys.argv) > 3:
        tasks = [t for t in tasks if t['case'] in sys.argv[3].split(',')]
    elif wf == 'W1' or model.startswith('llama'):          # compute budget: W1 and the second family on 14/39-bus only
        tasks = [t for t in tasks if t['case'] in ('case14', 'case39')]
    os.makedirs(os.path.join(ROOT, 'results', 'e1'), exist_ok=True)
    out = os.path.join(ROOT, 'results', 'e1', f'{model.replace(":", "_")}__{wf}.jsonl')
    done = {json.loads(l)['id'] for l in open(out, encoding='utf-8')} if os.path.exists(out) else set()
    wd = tempfile.mkdtemp(prefix='e1_')
    for t in tasks:
        if t['id'] in done:
            continue
        rec = run_task(model, wf, t, wd)
        with open(out, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
        print(model, wf, t['id'], 'correct' if rec['correct'] else ('escalated' if rec['escalated'] else 'wrong/none'),
              f'{rec["wall_s"]:.0f}s', flush=True)


if __name__ == '__main__':
    main()
