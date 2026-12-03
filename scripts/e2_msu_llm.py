"""Revision round 1 (reviewer comment 9): the three large API models on 60 records of the public Mississippi State /
ORNL power-system attack dataset (20 NoEvents, 20 Natural, 20 Attack test rows from scenario files 11-15).
The model receives one record: synchrophasor measurements of four relays (R1-R4), relay status flags, control-panel,
relay and Snort logs, with a description of the feature names. Writes results/e2/msu_llm_<model>.jsonl.
usage: python e2_msu_llm.py <model>"""
import json
import os
import re
import sys

import llm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESC = ('Each record is one time sample from a transmission test bed with two generators, four breakers and four '
        'protective relays R1-R4 that carry phasor measurement units. Feature names: Rk-PAj = phase angle and Rk-PMj = '
        'magnitude of voltage (V, VH) or current (I, IH) channel j at relay k (channels 1-3 phase voltages, 4-6 phase '
        'currents, 7-12 sequence components); Rk:F frequency, Rk:DF frequency change rate, Rk-PA:Z and Rk-PA:ZH apparent '
        'impedance and angle, Rk:S relay status flag; control_panel_log1-4, relay1_log-relay4_log and snort_log1-4 are '
        'binary log indicators. Classes: NORMAL (no event), PHYSICAL_EVENT (a natural event such as a short-circuit fault '
        'or line maintenance), CYBER (an attack such as data injection, remote tripping command injection, or relay '
        'setting change).')
FMT = '{"label": "NORMAL|PHYSICAL_EVENT|CYBER", "reason": "<one sentence>"}'


def main():
    model = sys.argv[1]
    S = json.load(open(os.path.join(ROOT, 'data', 'msu_llm_sample60.json')))
    out = os.path.join(ROOT, 'results', 'e2', f'msu_llm_{model}.jsonl')
    done = {json.loads(l)['i'] for l in open(out)} if os.path.exists(out) else set()
    for r in S:
        if r['i'] in done:
            continue
        rec_txt = ', '.join(f'{k}={v:g}' for k, v in r['x'].items())
        msgs = [{'role': 'system', 'content': 'You are a power system protection and cybersecurity engineer. ' + DESC +
                 ' Reply with one JSON object: ' + FMT},
                {'role': 'user', 'content': 'Record: ' + rec_txt + '\nClassify this record.'}]
        pred = None
        for _ in range(3):
            o = llm.chat(model, msgs, num_predict=400)
            m = re.search(r'(NORMAL|PHYSICAL_EVENT|CYBER)', o['text'] or '')
            if m:
                pred = m.group(1); break
            msgs += [{'role': 'assistant', 'content': o['text']}, {'role': 'user', 'content': 'Reply with the JSON object only.'}]
        with open(out, 'a') as f:
            f.write(json.dumps({'i': r['i'], 'label': r['label'], 'pred': pred, 'model': model}) + '\n')
        print(model, r['i'], r['label'], pred, flush=True)


if __name__ == '__main__':
    main()
