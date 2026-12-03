"""E2 with local LLMs: classify each snapshot as NORMAL, PHYSICAL_EVENT, DATA_QUALITY or CYBER.
W1 = LLM alone with the raw measurements (current and previous snapshot), breaker status and frequency;
W2 = LLM with the outputs of the physics evidence tools (state estimation, residual tests, status, frequency);
W3 = W2 + a verification gate: cited evidence must match the tool outputs, and the label must satisfy generic physical
     consistency conditions; at most 3 attempts, otherwise the case is escalated to the engineer.
Scenarios: test reps 70-73 of each subclass (40 per case).  usage: python e2_llm.py <model> <W1|W2|W3> [case]"""
import json
import os
import re
import sys

import llm
from e2_detect import DF_THR, MISS_THR
from e2_sim import CLASSES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPS = range(70, 74) if os.environ.get('E2_REPS') == '40' else range(70, 80)   # revision: 100 records (first round 40)
# Revision round 1 (reviewer comment 6): knowledge conditions W2K/W3K give the model the same decision rules that the
# rule-based detector D1 applies, plus four solved examples from the training repetitions.
RULES = ('Decision rules used by protection engineers for these tool outputs (thresholds fixed in advance): '
         '(1) if missing_fraction > 0.10 the snapshot is DATA_QUALITY (communication failure); '
         '(2) if a breaker status change is reported: PHYSICAL_EVENT when chi2_pass is true (the measurements agree with '
         'the new topology), otherwise CYBER (status and measurements contradict each other); '
         '(3) with no status change and chi2_pass true: PHYSICAL_EVENT if |freq_dev_hz| > 0.05, otherwise NORMAL; '
         '(4) with no status change and chi2_pass false: DATA_QUALITY if chi2_pass_after_removing_largest is true (a single '
         'bad meter), otherwise CYBER (several inconsistent measurements). '
         'Note that a manipulation consistent with a valid state cannot be detected from these outputs.')


def fewshot():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, 'data', 'e2_case14.jsonl'), encoding='utf-8')]
    out = []
    for sub in ('normal', 'line_trip', 'gross_error', 'fdi_random'):
        r = next(x for x in rows if x['rep'] == 1 and x['sub'] == sub)
        out.append('Example tool outputs:\n' + json.dumps(r['evidence']) + f'\nCorrect label: {r["label"]}')
    return '\n\n'.join(out)
MAX_ATT = 3
DESC = ('Classes: NORMAL (ordinary operation, only small load drift and noise); PHYSICAL_EVENT (a genuine line or generator '
        'trip: breaker status and the measurements agree); DATA_QUALITY (a benign data problem such as one faulty meter or '
        'missing channels after a communication failure); CYBER (measurements or status manipulated by an attacker, e.g. '
        'coordinated false data, falsified breaker status, or replayed values).')
FMT = '{"label": "NORMAL|PHYSICAL_EVENT|DATA_QUALITY|CYBER", "evidence": {"<evidence name>": <value>, ...}, "reason": "<one sentence>"}'


def parse(s):
    for c in reversed(re.findall(r'\{.*\}', s or '', re.S)):
        try:
            d = json.loads(c)
            if 'label' in d:
                return d
        except json.JSONDecodeError:
            pass
    m = re.search(r'(NORMAL|PHYSICAL_EVENT|DATA_QUALITY|CYBER)', s or '')
    return {'label': m.group(1), 'evidence': {}} if m else None


def raw_prompt(r):
    L = ['channel, previous, current, std (V p.u.; A degrees; P MW; Q Mvar; Pi/Qi bus injection; Pl/Ql line flow with f/t end; '
         'Pt/Qt transformer flow; NA = missing)']
    for k, zp, z, sd in zip(r['keys'], r['z_prev'], r['z'], r['sd']):
        L.append(f'{k},{zp:g},{"NA" if z is None else f"{z:g}"},{sd:g}')
    ev = r['evidence']
    L.append(f'Breaker status changes reported: {ev["status_changes"] or "none"}. System frequency deviation: {ev["freq_dev_hz"]} Hz.')
    return '\n'.join(L)


def tool_prompt(r):
    ev = {k: v for k, v in r['evidence'].items()}
    return ('Outputs of the engineering tools for the current snapshot (weighted least squares state estimation with the '
            'reported topology, chi-square bad-data test at 99 %, largest weighted residual and a re-test without it):\n'
            + json.dumps(ev, indent=0))


def gate(ans, ev):
    """Generic checks that use only the tool outputs (never the true label)."""
    v = []
    lab = ans.get('label')
    if lab not in CLASSES:
        return [f'label must be one of {CLASSES}']
    cited = ans.get('evidence') or {}
    for k, val in cited.items():
        if k in ev and not isinstance(ev[k], (dict, list)):
            ok = (str(val).lower() == str(ev[k]).lower()) if isinstance(ev[k], (bool, str)) else \
                (isinstance(val, (int, float)) and abs(float(val) - float(ev[k])) <= 0.02 * max(abs(float(ev[k])), 1e-3) + 1e-3)
            if not ok:
                v.append(f'cited {k} = {val} but the tool reports {ev[k]}')
        elif k not in ev:
            v.append(f'cited evidence "{k}" does not exist in the tool outputs')
    miss = ev['missing_fraction'] > MISS_THR
    st = bool(ev['status_changes'])
    dfb = abs(ev['freq_dev_hz']) > DF_THR
    chi = ev.get('chi2_pass', False)
    if lab in ('NORMAL', 'PHYSICAL_EVENT') and not chi and not miss:
        v.append('the measurements fail the chi-square test with the reported topology, so they are not consistent with a '
                 'real operating state')
    if lab == 'NORMAL' and (st or dfb):
        v.append('a breaker status change or a frequency deviation is present, so the snapshot is not ordinary operation')
    if lab != 'NORMAL' and not (miss or st or dfb or not chi):
        v.append('no anomaly indicator is present (chi-square passes, no missing data, no status change, no frequency deviation)')
    if lab == 'PHYSICAL_EVENT' and not (st or dfb):
        v.append('a physical event needs a breaker status change or a frequency deviation')
    return v


def run(model, wf, r):
    sys_msg = 'You are a power system protection and cybersecurity engineer. ' + DESC + ' Reply with one JSON object: ' + FMT
    if wf in ('W2K', 'W3K'):
        sys_msg += '\n\n' + RULES + '\n\n' + fewshot()
    if wf == 'W1':
        user = 'Measurement snapshot of the IEEE ' + r['case'] + ' system:\n' + raw_prompt(r) + '\nClassify the current snapshot.'
    else:
        user = tool_prompt(r) + '\nClassify the current snapshot; cite the tool outputs you used under "evidence".'
    msgs = [{'role': 'system', 'content': sys_msg}, {'role': 'user', 'content': user}]
    rec = {'id': r['id'], 'case': r['case'], 'sub': r['sub'], 'label': r['label'], 'model': model, 'wf': wf, 'calls': [],
           'gate_msgs': [], 'escalated': False}
    ans = None
    for a in range(MAX_ATT):                                   # same call budget for every workflow
        out = llm.chat(model, msgs, num_ctx=16384 if wf == 'W1' else 8192, num_predict=400)
        rec['calls'].append({k: out[k] for k in ('wall_s', 'prompt_tokens', 'gen_tokens')})
        cand = parse(out['text'])
        msgs.append({'role': 'assistant', 'content': out['text']})
        if cand is None or cand.get('label') not in CLASSES:   # format failure: ask again (all workflows)
            rec.setdefault('format_retries', 0)
            rec['format_retries'] += 1
            msgs.append({'role': 'user', 'content': 'Reply with one JSON object only, label one of ' + ', '.join(CLASSES) + '.'})
            continue
        if wf not in ('W3', 'W3K'):
            ans = cand
            break
        viol = gate(cand, r['evidence'])
        if not viol:
            ans = cand
            break
        rec['gate_msgs'].append(viol)
        msgs.append({'role': 'user', 'content': 'Verification failed: ' + '; '.join(viol) + '. Re-examine the evidence and answer again.'})
    if wf in ('W3', 'W3K') and ans is None:
        rec['escalated'] = True
    rec['answer'] = ans
    rec['pred'] = ans.get('label') if ans else None
    rec['correct'] = rec['pred'] == r['label']
    rec['wall_s'] = sum(c['wall_s'] for c in rec['calls'])
    rec['raw'] = msgs[-1]['content'][-800:]
    return rec


def main():
    model, wf = sys.argv[1], sys.argv[2]
    if model in ('qwen2.5:1.5b', 'qwen2.5:3b') and wf == 'W1':   # compute budget: raw-data prompts for 7B only
        return
    case = sys.argv[3] if len(sys.argv) > 3 else 'case14'
    rows = [json.loads(l) for l in open(os.path.join(ROOT, 'data', f'e2_{case}.jsonl'), encoding='utf-8')]
    rows = [r for r in rows if r['rep'] in REPS]
    os.makedirs(os.path.join(ROOT, 'results', 'e2'), exist_ok=True)
    out = os.path.join(ROOT, 'results', 'e2', f'llm_{case}_{model.replace(":", "_")}__{wf}.jsonl')
    done = {json.loads(l)['id'] for l in open(out, encoding='utf-8')} if os.path.exists(out) else set()
    for r in rows:
        if r['id'] in done:
            continue
        rec = run(model, wf, r)
        with open(out, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
        print(model, wf, r['id'], r['sub'], rec['pred'], 'ok' if rec['correct'] else 'x', f'{rec["wall_s"]:.0f}s', flush=True)


if __name__ == '__main__':
    main()
