"""Manual check of the rule-based screening and definition of the core evidence set.
Manual labels (title + abstract read by the reviewer, 1 Dec 2026) for the 80 random records in
data/lit_sample_manual.csv are stored below. Writes results/lit_screen_check.json and data/lit_core.jsonl.
usage: python lit_core.py"""
import csv
import json
import os
import random
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# rows 0-39: auto-included sample; rows 40-79: auto-excluded sample. 1 = eligible (generative/LLM/agent AI applied to
# electric power or energy-system engineering), 0 = not eligible.
MANUAL_EXCL_IN_INC = {3, 6, 8, 10, 22, 24, 31, 33, 38}          # urban/logistics/consumer/RF/no-genAI/off-scope items
MANUAL_INCL_IN_EXC = {55, 59}                                    # generative energy-management framework; power LLM
CORE_AI_TITLE = re.compile(r'large language model|\bLLMs?\b|generative|GPT|ChatGPT|foundation model|agentic|agents?\b|'
                           r'retrieval[- ]augmented|\bRAG\b|language model', re.I)


# Manual appraisal of the 30-record core sample (data/lit_core_sample.csv), read from title and abstract:
# index: (eligible, baseline, physical verification, reproducibility), each criterion scored 0-2 as in lit_screen.Q
CORE_MANUAL = {0: (1, 0, 0, 0), 1: (1, 1, 0, 0), 2: (1, 1, 0, 0), 3: (1, 1, 0, 0), 4: (1, 1, 0, 1), 5: (1, 2, 0, 1),
               6: (0, 0, 0, 0), 7: (1, 1, 1, 0), 8: (1, 0, 0, 0), 9: (1, 2, 2, 1), 10: (1, 2, 0, 0), 11: (0, 0, 0, 0),
               12: (1, 2, 0, 0), 13: (1, 1, 0, 2), 14: (0, 0, 0, 0), 15: (1, 1, 1, 0), 16: (1, 1, 2, 0), 17: (1, 1, 1, 0),
               18: (1, 2, 1, 0), 19: (1, 1, 2, 0), 20: (1, 1, 0, 0), 21: (0, 0, 0, 0), 22: (1, 1, 0, 0), 23: (1, 2, 0, 0),
               24: (1, 1, 0, 0), 25: (1, 1, 2, 0), 26: (0, 0, 0, 0), 27: (1, 0, 1, 0), 28: (1, 1, 2, 2), 29: (1, 0, 0, 0)}


def core_check(root):
    rows = list(csv.DictReader(open(os.path.join(root, 'data', 'lit_core_sample.csv'), encoding='utf-8')))
    el = [i for i in range(len(rows)) if CORE_MANUAL[i][0] == 1]
    out = {'sample': len(rows), 'eligible': len(el), 'precision_core': len(el) / len(rows)}
    for j, k in ((1, 'baseline'), (2, 'physical'), (3, 'repro')):
        man = [CORE_MANUAL[i][j] for i in el]
        aut = [int(rows[i][k]) for i in el]
        out[k] = {'manual_score2_share': sum(m == 2 for m in man) / len(el), 'manual_ge1_share': sum(m >= 1 for m in man) / len(el),
                  'auto_score2_share': sum(a == 2 for a in aut) / len(el),
                  'exact_agreement': sum(m == a for m, a in zip(man, aut)) / len(el),
                  'within_one': sum(abs(m - a) <= 1 for m, a in zip(man, aut)) / len(el)}
    return out


def main():
    rows = list(csv.DictReader(open(os.path.join(ROOT, 'data', 'lit_sample_manual.csv'), encoding='utf-8')))
    auto = [int(r['auto_include']) for r in rows]
    man = [0 if i in MANUAL_EXCL_IN_INC else 1 for i in range(40)] + [1 if i in MANUAL_INCL_IN_EXC else 0 for i in range(40, 80)]
    tp = sum(a == 1 and m == 1 for a, m in zip(auto, man)); fp = sum(a == 1 and m == 0 for a, m in zip(auto, man))
    fn = sum(a == 0 and m == 1 for a, m in zip(auto, man)); tn = sum(a == 0 and m == 0 for a, m in zip(auto, man))
    n = len(man); po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    chk = {'n': n, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'precision_included': tp / (tp + fp), 'npv_excluded': tn / (tn + fn),
           'agreement': po, 'kappa': (po - pe) / (1 - pe)}
    inc = [json.loads(l) for l in open(os.path.join(ROOT, 'data', 'lit_included.jsonl'), encoding='utf-8')]
    core = [r for r in inc if CORE_AI_TITLE.search(r['title']) and r['empirical']]
    chk['core_n'] = len(core)
    with open(os.path.join(ROOT, 'data', 'lit_core.jsonl'), 'w', encoding='utf-8') as f:
        for r in core:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    random.seed(11)
    s = random.sample(core, 30)
    with open(os.path.join(ROOT, 'data', 'lit_core_sample.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'title', 'abstract', 'problem', 'method', 'data', 'baseline', 'physical', 'repro', 'limits'])
        for r in s:
            w.writerow([r['id'], r['title'], r['abstract'][:2500]] + [r['q'][k] for k in
                       ('problem', 'method', 'data', 'baseline', 'physical', 'repro', 'limits')])
    chk['core_manual'] = core_check(ROOT)
    json.dump(chk, open(os.path.join(ROOT, 'results', 'lit_screen_check.json'), 'w'), indent=1)
    print(json.dumps(chk, indent=1))


if __name__ == '__main__':
    main()
