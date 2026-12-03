"""Experiment E2 simulator: measurement snapshots for normal operation, physical events, data-quality problems and
cyber-induced anomalies on pandapower IEEE cases, plus the physics evidence tools (WLS state estimation residuals).
Isolated simulation only; no operational system is touched."""
import copy
import warnings

import numpy as np
import pandapower as pp
import pandapower.networks as pn
from pandapower.estimation import estimate
from scipy.stats import chi2

warnings.filterwarnings('ignore')

SUB = ['normal', 'line_trip', 'gen_trip', 'gross_error', 'comm_loss', 'fdi_random', 'fdi_topology_mask', 'replay_partial',
       'fdi_stealthy', 'trip_plus_fdi']
LABEL = {'normal': 'NORMAL', 'line_trip': 'PHYSICAL_EVENT', 'gen_trip': 'PHYSICAL_EVENT', 'gross_error': 'DATA_QUALITY',
         'comm_loss': 'DATA_QUALITY', 'fdi_random': 'CYBER', 'fdi_topology_mask': 'CYBER', 'replay_partial': 'CYBER',
         'fdi_stealthy': 'CYBER', 'trip_plus_fdi': 'CYBER'}
CLASSES = ['NORMAL', 'PHYSICAL_EVENT', 'DATA_QUALITY', 'CYBER']
F0 = 60.0


def sd_v(x): return 0.002
def sd_a(x): return 0.05
def sd_pq(x): return 0.01 * abs(x) + 0.3


def base(case):
    net = getattr(pn, case)()
    pp.runpp(net, numba=False)
    return net


def safe_lines(net):
    """Lines whose outage keeps the network connected and solvable."""
    out = []
    for l in net.line.index:
        n = copy.deepcopy(net)
        n.line.loc[l, 'in_service'] = False
        try:
            pp.runpp(n, numba=False)
            if not n.res_bus.vm_pu.isna().any() and n.res_bus.vm_pu.min() > 0.85:
                out.append(int(l))
        except Exception:                                        # noqa: BLE001
            pass
    return out


def true_meas(net):
    """Measurement list (key, type, element type, element, side, true value, std) from a solved network."""
    M = []
    sh = set(net.shunt.bus.tolist()) if len(net.shunt) else set()
    for b in net.bus.index:
        M += [(f'V{b}', 'v', 'bus', b, None, net.res_bus.vm_pu[b], sd_v(0)),
              (f'A{b}', 'va', 'bus', b, None, net.res_bus.va_degree[b], sd_a(0))]
        if b not in sh:                     # shunt buses: injection excludes the shunt in the estimator, so not metered
            M += [(f'Pi{b}', 'p', 'bus', b, None, net.res_bus.p_mw[b], sd_pq(net.res_bus.p_mw[b])),
                  (f'Qi{b}', 'q', 'bus', b, None, net.res_bus.q_mvar[b], sd_pq(net.res_bus.q_mvar[b]))]
    for l in net.line.index:
        for s, cp, cq in (('from', 'p_from_mw', 'q_from_mvar'), ('to', 'p_to_mw', 'q_to_mvar')):
            p = net.res_line[cp][l] if net.line.in_service[l] else 0.0
            q = net.res_line[cq][l] if net.line.in_service[l] else 0.0
            M += [(f'Pl{l}{s[0]}', 'p', 'line', l, s, p, sd_pq(p)), (f'Ql{l}{s[0]}', 'q', 'line', l, s, q, sd_pq(q))]
    for t in net.trafo.index:
        for s, cp, cq in (('hv', 'p_hv_mw', 'q_hv_mvar'), ('lv', 'p_lv_mw', 'q_lv_mvar')):
            M += [(f'Pt{t}{s[0]}', 'p', 'trafo', t, s, net.res_trafo[cp][t], sd_pq(net.res_trafo[cp][t])),
                  (f'Qt{t}{s[0]}', 'q', 'trafo', t, s, net.res_trafo[cq][t], sd_pq(net.res_trafo[cq][t]))]
    return M


def state_estimate(topo_net, M, z, drop=()):
    """WLS state estimation with the reported topology; returns chi-square statistics and weighted residuals."""
    n = copy.deepcopy(topo_net)
    n.measurement.drop(n.measurement.index, inplace=True)
    keys = []
    for (k, t, et, el, side, _v, sd), zi in zip(M, z):
        if np.isnan(zi) or k in drop:
            continue
        if et == 'line' and not n.line.in_service[el]:
            continue                                         # flows of a line reported open are not used
        pp.create_measurement(n, t, et, float(zi), float(sd), el, side=side)
        keys.append(k)
    try:
        ok = estimate(n, init='flat', maximum_iterations=30)['success']
    except Exception:                                         # noqa: BLE001
        ok = False
    if not ok:
        return {'converged': False}
    rb, rl, rt = n.res_bus_est, n.res_line_est, n.res_trafo_est
    r, idx = [], []
    for (k, t, et, el, side, _v, sd), zi in zip(M, z):
        if k not in keys:
            continue
        if et == 'bus':
            h = {'v': rb.vm_pu, 'va': rb.va_degree, 'p': rb.p_mw, 'q': rb.q_mvar}[t][el]
        elif et == 'line':
            h = rl[f'{t}_{side}_{"mw" if t == "p" else "mvar"}'][el]
        else:
            h = rt[f'{t}_{side}_{"mw" if t == "p" else "mvar"}'][el]
        r.append((zi - h) / sd)
        idx.append(k)
    r = np.array(r)
    m, nst = len(r), 2 * len(n.bus) - 1
    dof = max(m - nst, 1)
    J = float((r ** 2).sum())
    i = int(np.argmax(np.abs(r)))
    return {'converged': True, 'J': J, 'dof': dof, 'J_thr': float(chi2.ppf(0.99, dof)), 'chi2_pass': J <= chi2.ppf(0.99, dof),
            'r_max': float(abs(r[i])), 'r_max_key': idx[i], 'n_r_gt3': int((np.abs(r) > 3).sum()), 'm': m,
            'top5': [(idx[j], round(float(r[j]), 2)) for j in np.argsort(-np.abs(r))[:5]]}


def scenario(case, net0, lines, sub, rng):
    """One snapshot pair (previous normal snapshot, current snapshot) with status and frequency channels."""
    net = copy.deepcopy(net0)
    s_prev = rng.uniform(0.9, 1.1)
    net.load[['p_mw', 'q_mvar']] *= s_prev
    pp.runpp(net, numba=False)
    M_prev = true_meas(net)
    z_prev = np.array([v + rng.normal(0, sd) for (_k, _t, _e, _el, _s, v, sd) in M_prev])
    drift = rng.uniform(0.98, 1.02)                           # small load drift between snapshots
    cur = copy.deepcopy(net)
    cur.load[['p_mw', 'q_mvar']] *= drift
    status = {}                                               # reported breaker status changes
    dP_gen = 0.0
    info = {}
    if sub in ('line_trip', 'trip_plus_fdi'):
        l = int(rng.choice(lines))
        cur.line.loc[l, 'in_service'] = False
        status[f'line{l}'] = 'open'
        info['line'] = l
    if sub == 'gen_trip':
        g = int(rng.choice(cur.gen.index))
        dP_gen = float(cur.gen.p_mw[g])
        cur.gen.loc[g, 'in_service'] = False
        status[f'gen{g}'] = 'open'
        info['gen'] = g
    pp.runpp(cur, numba=False)
    M = true_meas(cur)
    keys = [m[0] for m in M]
    z = np.array([v + rng.normal(0, sd) for (_k, _t, _e, _el, _s, v, sd) in M])
    sds = np.array([m[6] for m in M])
    beta = cur.gen.sn_mva.fillna(100).sum() / (0.05 * F0) if 'sn_mva' in cur.gen else 1e3
    beta = max(beta, (cur.res_gen.p_mw.abs().sum() + cur.res_ext_grid.p_mw.abs().sum()) / (0.05 * F0))
    df = -dP_gen / beta + rng.normal(0, 0.003)
    flow_idx = [i for i, k in enumerate(keys) if k[:2] in ('Pl', 'Ql', 'Pt', 'Qt', 'Pi', 'Qi')]
    if sub == 'gross_error':
        i = int(rng.choice(flow_idx))
        z[i] += rng.choice([-1, 1]) * rng.uniform(8, 30) * sds[i]
        info['meas'] = keys[i]
    if sub == 'comm_loss':                                     # one or more RTUs silent: channels missing
        bus = rng.choice(cur.bus.index, size=max(2, len(cur.bus) // 5), replace=False)
        for i, k in enumerate(keys):
            el = M[i][3]
            if (M[i][2] == 'bus' and el in bus) or (M[i][2] == 'line' and (cur.line.from_bus[el] in bus)):
                z[i] = np.nan
        info['buses'] = [int(b) for b in bus]
    if sub in ('fdi_random', 'trip_plus_fdi'):
        k = int(rng.integers(3, 7))
        sel = rng.choice(flow_idx, size=k, replace=False)
        for i in sel:
            z[i] += rng.choice([-1, 1]) * rng.uniform(4, 25) * sds[i]
        info['meas'] = [keys[i] for i in sel]
    if sub == 'fdi_topology_mask':                             # falsified 'open' status plus zeroed flows on an intact line
        l = int(rng.choice(lines))
        status[f'line{l}'] = 'open'
        for i, k in enumerate(keys):
            if M[i][2] == 'line' and M[i][3] == l:
                z[i] = rng.normal(0, sds[i] * 0.1)
        info['line'] = l
    if sub == 'replay_partial':                                # SCADA channels of a region replaced by an old snapshot
        old = copy.deepcopy(net0)
        old.load[['p_mw', 'q_mvar']] *= s_prev * rng.choice([rng.uniform(0.80, 0.92), rng.uniform(1.08, 1.20)])
        pp.runpp(old, numba=False)
        Mo = {m[0]: m for m in true_meas(old)}
        bus = set(rng.choice(cur.bus.index, size=max(3, len(cur.bus) // 3), replace=False).tolist())
        for i, k in enumerate(keys):
            et, el = M[i][2], M[i][3]
            region = (et == 'bus' and el in bus) or (et == 'line' and cur.line.from_bus[el] in bus) or \
                     (et == 'trafo' and cur.trafo.hv_bus[el] in bus)
            if region and k[0] in 'PQ':
                z[i] = Mo[k][5] + rng.normal(0, sds[i])
        info['buses'] = sorted(int(b) for b in bus)
    if sub == 'fdi_stealthy':                                  # all measurements consistent with a shifted state
        att = copy.deepcopy(cur)
        b = int(rng.choice(att.load.bus.unique()))
        li = att.load.index[att.load.bus == b][0]
        dp = float(att.load.p_mw[li]) * rng.uniform(0.3, 0.6)
        att.load.loc[li, 'p_mw'] += dp                         # attacker fabricates a consistent load change
        pp.runpp(att, numba=False)
        Ma = true_meas(att)
        z = np.array([v + rng.normal(0, sd) for (_k, _t, _e, _el, _s, v, sd) in Ma])
        info['bus'] = b
    # SE model with the reported topology
    topo = copy.deepcopy(net0)
    for k, v in status.items():
        if k.startswith('line') and v == 'open':
            topo.line.loc[int(k[4:]), 'in_service'] = False
    return {'case': case, 'sub': sub, 'label': LABEL[sub], 'keys': keys, 'M': M, 'z': z, 'z_prev': z_prev,
            'status': status, 'df_hz': float(df), 'topo': topo, 'info': info}


def evidence(sc):
    """Physics evidence tools available to the detectors and the agent."""
    M, z = sc['M'], sc['z']
    se = state_estimate(sc['topo'], M, z)
    miss = float(np.isnan(z).mean())
    ev = {'missing_fraction': round(miss, 3), 'status_changes': sc['status'], 'freq_dev_hz': round(sc['df_hz'], 4),
          'se_converged': se.get('converged', False)}
    if se.get('converged'):
        ev.update({'chi2_J': round(se['J'], 1), 'chi2_threshold': round(se['J_thr'], 1), 'chi2_pass': bool(se['chi2_pass']),
                   'largest_residual': round(se['r_max'], 2), 'largest_residual_meas': se['r_max_key'],
                   'n_residuals_gt3': se['n_r_gt3'], 'top_residuals': se['top5']})
        if not se['chi2_pass']:
            se2 = state_estimate(sc['topo'], M, z, drop=(se['r_max_key'],))
            ev['chi2_pass_after_removing_largest'] = bool(se2.get('chi2_pass', False))
            ev['chi2_J_after_removing_largest'] = round(se2.get('J', float('nan')), 1)
        else:
            ev['chi2_pass_after_removing_largest'] = True
            ev['chi2_J_after_removing_largest'] = ev['chi2_J']
    # change between consecutive snapshots (PMU voltages)
    dv = np.nanmax(np.abs((z - sc['z_prev'])[[i for i, k in enumerate(sc['keys']) if k[0] == 'V']]))
    ev['max_voltage_change_pu'] = round(float(dv), 4)
    return ev
