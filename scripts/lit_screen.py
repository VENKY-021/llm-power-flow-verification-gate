"""PRISMA screening, classification and abstract-level quality appraisal of the OpenAlex records.
Inputs data/lit_raw.jsonl; writes data/lit_included.jsonl, data/lit_sample_manual.csv (for the manual check)
and results/lit_prisma.json.  usage: python lit_screen.py"""
import csv
import json
import os
import random
import re
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rx = lambda p: re.compile(p, re.I)

# --- stage 2 rules (title + abstract) -----------------------------------------------------------------------------
AI_CORE = rx(r'large language model|\bLLMs?\b|generative (AI|artificial intelligence|pre-?trained)|ChatGPT|GPT-?[345o]|'
             r'foundation model|agentic|LLM[- ]based agent|AI agents?\b|retrieval[- ]augmented|\bRAG\b|transformer-based language')
POWER = rx(r'power (system|grid|flow|distribution|network|transmission|plant|engineering|quality|electronic)s?|smart grid|'
           r'electric(ity|al)? (grid|network|utility|utilities|power)|distribution (network|system|grid|feeder)|'
           r'transmission (line|network|system)|substation|microgrid|unit commitment|economic dispatch|optimal power flow|'
           r'load forecast|renewable (energy|generation)|photovoltaic|wind (power|turbine|farm|energy)|battery energy storage|'
           r'state of charge|transformer fault|relay|protection system|grid operat|dispatch|demand response|EV charging|'
           r'electric vehicle charging|energy management system|voltage (control|regulation|stability)|frequency (control|regulation)')
# off-scope: AI's own energy use, data-centre load, non-electric "power", education/policy-only text
OFF = rx(r'energy (consumption|footprint|efficien\w*) of (large language|LLM|AI|training|inference)|carbon footprint of|'
         r'(training|inference) energy|data cent(er|re)s? (power|energy) (demand|consumption)|power consumption of (LLM|GPU|AI)|'
         r'green AI|sustainab\w+ (of|for) (AI|LLM)|statistical power|power analysis|empower|power law|computing power|'
         r'power-efficient (accelerator|hardware|chip)|edge device (power|energy)|wireless|6G|5G|satellite|'
         r'battery life of|smartphone|LLM serving|GPU cluster')
BAD_TYPES = {'paratext', 'erratum', 'retraction', 'editorial', 'letter', 'peer-review', 'other', 'supplementary-materials',
             'dataset', 'grant', 'libguides', 'reference-entry'}

# --- classification -----------------------------------------------------------------------------------------------
TECH = [('Agent / agentic', r'agentic|LLM[- ]based agent|AI agents?\b|multi-agent (LLM|framework)|tool[- ](use|calling)|autonomous agent'),
        ('Retrieval-augmented', r'retrieval[- ]augmented|\bRAG\b|knowledge graph'),
        ('Foundation / time-series model', r'foundation model|time[- ]series (foundation|LLM)|pre-?trained (large )?model'),
        ('Generative (GAN/VAE/diffusion)', r'generative adversarial|\bGANs?\b|variational auto|\bVAE\b|diffusion model'),
        ('LLM (prompting / fine-tuning)', r'large language model|\bLLMs?\b|ChatGPT|GPT|fine-?tun|prompt')]
APP = [('Forecasting', r'forecast|predict(ion)? of (load|demand|wind|solar|PV)'),
       ('Fault diagnosis / protection', r'fault|protection|relay|diagnos'),
       ('Cybersecurity', r'cyber|attack|intrusion|false data|anomal'),
       ('Operation / dispatch / OPF', r'dispatch|optimal power flow|\bOPF\b|unit commitment|operation|scheduling|control'),
       ('Simulation / code generation', r'simulat|code generat|programm|script|MATPOWER|pandapower|PSS/?E|power flow (analysis|calculation)'),
       ('Planning / design', r'planning|design|expansion|siting|sizing'),
       ('Maintenance / asset monitoring', r'maintenance|inspection|condition monitoring|transformer|asset|defect'),
       ('Knowledge / documents / QA', r'question[- ]answer|knowledge|document|standard|regulation|chatbot|assistant'),
       ('Markets / customers', r'market|bidding|price|customer|consumer|tariff|demand response'),
       ('EV / storage / microgrid', r'electric vehicle|\bEV\b|battery|storage|microgrid|state of charge')]
GEN = [('Renewable', r'renewable|photovoltaic|\bPV\b|solar|wind'), ('Conventional / thermal / nuclear', r'thermal power|coal|gas turbine|nuclear|hydro|synchronous generator')]

# --- abstract-level quality rubric (0-2 per criterion; 14 max) ----------------------------------------------------
Q = {'problem': [r'(we|this (paper|study|work)) (propose|present|develop|address|investigat|stud)', r'(task|problem|challenge)s? (of|in)'],
     'method': [r'(GPT-?4|GPT-?3\.5|Llama|Qwen|ChatGPT|Claude|Gemini|Mistral|BERT|LLaMA|DeepSeek|GLM)', r'(framework|architecture|model|method|approach)'],
     'data': [r'IEEE \d+[- ]bus|\d+[- ]bus|real[- ]world (data|dataset)|dataset|test (system|case|feeder)', r'(data|case stud)'],
     'baseline': [r'compared (with|to|against)|baseline|outperform|state-of-the-art methods|benchmark(ed)? against', r'comparison|than (traditional|conventional|existing)'],
     'physical': [r'power flow|solver|feasib|constraint (violation|satisf)|simulation (results|platform)|MATPOWER|pandapower|PSCAD|PowerFactory|DIgSILENT|physic', r'simulat|verif|validat'],
     'repro': [r'github|open[- ]source(d)? (code|data|implementation)|publicly available|code (is|and data are) available|release[ds]? (the|our)', r'benchmark|open[- ]source'],
     'limits': [r'limitation|hallucinat|uncertaint|failure|error rate|risk', r'challenge|future (work|research)']}
QC = {k: [rx(a), rx(b)] for k, (a, b) in Q.items()}
EMPIRICAL = rx(r'experiment|case stud|results show|accuracy|test(ed)? on|evaluat|simulation results|benchmark|IEEE \d+|achiev')


def norm(t):
    return re.sub(r'[^a-z0-9]', '', (t or '').lower())


def score(text):
    return {k: (2 if a.search(text) else 1 if b.search(text) else 0) for k, (a, b) in QC.items()}


def main():
    raw = [json.loads(l) for l in open(os.path.join(ROOT, 'data', 'lit_raw.jsonl'), encoding='utf-8')]
    P = {'identified': len(raw)}
    seen, uniq = set(), []
    for r in raw:
        keys = {k for k in (r['doi'], norm(r['title'])[:120]) if k}
        if keys & seen:
            continue
        seen |= keys
        uniq.append(r)
    P['duplicates_removed'] = len(raw) - len(uniq)
    pre = [r for r in uniq if not r['retracted'] and r['type'] not in BAD_TYPES and (r['lang'] in (None, 'en')) and len(r['abstract']) >= 300]
    P['removed_before_screening'] = {'retracted/non-article type/non-English/no abstract': len(uniq) - len(pre)}
    P['screened'] = len(pre)
    inc, excl = [], Counter()
    for r in pre:
        t = r['title'] + '. ' + r['abstract']
        if not AI_CORE.search(t):
            excl['generative/LLM/agent technology not central'] += 1
        elif not POWER.search(t):
            excl['not an electric power system application'] += 1
        elif OFF.search(t) and len(POWER.findall(t)) < 3:
            excl['off-scope use of "power"/AI energy use'] += 1
        else:
            inc.append(r)
    P['excluded_screening'] = dict(excl)
    P['included'] = len(inc)
    for r in inc:
        t = r['title'] + '. ' + r['abstract']
        r['tech'] = [n for n, p in TECH if re.search(p, t, re.I)] or ['Other']
        r['app'] = [n for n, p in APP if re.search(p, t, re.I)] or ['Other']
        r['gen'] = [n for n, p in GEN if re.search(p, t, re.I)]
        r['empirical'] = bool(EMPIRICAL.search(t))
        r['q'] = score(t)
        r['qsum'] = sum(r['q'].values())
        r['kind'] = 'preprint' if (r['venue_type'] == 'repository' or 'arxiv' in r['venue'].lower() or r['type'] == 'preprint') \
            else ('conference' if r['venue_type'] == 'conference' else 'journal' if r['venue_type'] == 'journal' else 'other')
    P['empirical'] = sum(r['empirical'] for r in inc)
    with open(os.path.join(ROOT, 'data', 'lit_included.jsonl'), 'w', encoding='utf-8') as f:
        for r in inc:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    # random sample for the manual check of screening and appraisal (fixed seed)
    random.seed(7)
    samp_inc = random.sample(inc, 40)
    samp_exc = random.sample([r for r in pre if r not in inc], 40)
    with open(os.path.join(ROOT, 'data', 'lit_sample_manual.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'auto_include', 'title', 'abstract'] + list(Q))
        for r in samp_inc + samp_exc:
            q = r.get('q') or score(r['title'] + '. ' + r['abstract'])
            w.writerow([r['id'], int(r in inc), r['title'], r['abstract'][:1500]] + [q[k] for k in Q])
    json.dump(P, open(os.path.join(ROOT, 'results', 'lit_prisma.json'), 'w'), indent=1)
    print(json.dumps(P, indent=1))


if __name__ == '__main__':
    main()
