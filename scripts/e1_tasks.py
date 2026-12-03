"""Experiment E1: power-flow engineering tasks on pandapower IEEE cases with seeded modifications.
Writes data/e1/<case>.json (base networks) and data/e1_tasks.json (task text, specification, reference answers).
usage: python e1_tasks.py"""
import copy
import json
import os
import warnings

import numpy as np
import pandapower as pp
import pandapower.networks as pn

warnings.filterwarnings('ignore')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = ['case14', 'case30', 'case39', 'case118']
N_PER_CASE = 12
KINDS = ['none', 'line_out', 'load_add']
VLO, VHI = 0.95, 1.05


def apply(net, spec):
    net.load['p_mw'] *= spec['scale']
    net.load['q_mvar'] *= spec['scale']
    if spec['kind'] == 'line_out':
        net.line.loc[spec['line'], 'in_service'] = False
    if spec['kind'] == 'load_add':
        pp.create_load(net, spec['bus'], p_mw=spec['dp_mw'], q_mvar=spec['dq_mvar'], name='added')
    return net


def answers(net):
    vm = net.res_bus.vm_pu.dropna()
    flow = np.maximum(net.res_line.p_from_mw.abs(), net.res_line.p_to_mw.abs()).fillna(0.0)
    loss = float(net.res_line.pl_mw.sum() + (net.res_trafo.pl_mw.sum() if len(net.trafo) else 0.0))
    return {'v_min_pu': float(vm.min()), 'v_min_bus': int(vm.idxmin()), 'p_loss_mw': loss,
            'max_flow_line': int(flow.idxmax()), 'max_flow_mw': float(flow.max()),
            'n_v_viol': int(((vm < VLO) | (vm > VHI)).sum())}


def text(case, spec):
    s = f'All loads (active and reactive) are scaled by a factor of {spec["scale"]:.3f}.'
    if spec['kind'] == 'line_out':
        s += f' Line {spec["line"]} (pandapower line index) is out of service.'
    if spec['kind'] == 'load_add':
        s += f' An additional load of {spec["dp_mw"]:.2f} MW and {spec["dq_mvar"]:.2f} Mvar is connected at bus {spec["bus"]}.'
    return s


def main():
    os.makedirs(os.path.join(ROOT, 'data', 'e1'), exist_ok=True)
    tasks = []
    for ci, case in enumerate(CASES):
        base = getattr(pn, case)()
        pp.to_json(base, os.path.join(ROOT, 'data', 'e1', case + '.json'))
        rng = np.random.default_rng(100 + ci)
        k = 0
        while k < N_PER_CASE:
            spec = {'kind': KINDS[k % 3], 'scale': round(float(rng.uniform(0.85, 1.15)), 3)}
            if spec['kind'] == 'line_out':
                spec['line'] = int(rng.choice(base.line.index))
            if spec['kind'] == 'load_add':
                spec['bus'] = int(rng.choice(base.load.bus.unique()))
                spec['dp_mw'] = round(float(rng.uniform(10, 40)), 2)
                spec['dq_mvar'] = round(spec['dp_mw'] * 0.3, 2)
            net = apply(copy.deepcopy(base), spec)
            try:
                pp.runpp(net, numba=False)
            except Exception:                                  # noqa: BLE001
                continue
            if net.res_bus.vm_pu.isna().any():                 # islanded bus: reject this outage
                continue
            spec['expected_load_p_mw'] = float(net.load.p_mw[net.load.in_service].sum())
            spec['expected_load_q_mvar'] = float(net.load.q_mvar[net.load.in_service].sum())
            spec['n_lines_in_service'] = int(net.line.in_service.sum())
            tasks.append({'id': f'{case}-{k}', 'case': case, 'n_bus': len(base.bus), 'spec': spec,
                          'text': text(case, spec), 'ref': answers(net)})
            k += 1
    json.dump(tasks, open(os.path.join(ROOT, 'data', 'e1_tasks.json'), 'w'), indent=1)
    print(len(tasks), 'tasks')


if __name__ == '__main__':
    main()
