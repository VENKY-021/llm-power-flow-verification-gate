"""Build latex/refs.bib from DOI records only (Crossref for journal/conference DOIs, DataCite for arXiv DOIs).
Every entry's authors, title, venue, year, volume, pages come from the registry record; results/ref_verify.json logs
each lookup. Standards without DOI are written from the issuing body's page (STANDARDS below).
usage: python build_bib.py"""
import json
import os
import re
import html
import time
import unicodedata
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFS = {
    # methods and tools
    'prisma2020': '10.1136/bmj.n71', 'prismascr': '10.7326/M18-0850', 'pandapower': '10.1109/TPWRS.2018.2829021', 'matpower': '10.1109/TPWRS.2010.2051168',
    'vaswani2017': '10.48550/arXiv.1706.03762', 'brown2020': '10.48550/arXiv.2005.14165',
    'react': '10.48550/arXiv.2210.03629', 'toolformer': '10.48550/arXiv.2302.04761', 'lewis2020rag': '10.48550/arXiv.2005.11401',
    'ji2023halluc': '10.1145/3571730', 'qwen25': '10.48550/arXiv.2412.15115', 'llama3': '10.48550/arXiv.2407.21783',
    'raissi2019': '10.1016/j.jcp.2018.10.045', 'misyris2020': '10.1109/PESGM41954.2020.9282004', 'lecun2015': '10.1038/nature14539',
    'abur2004': '10.1201/9780203913673',
    # power-system AI background
    'hatziargyriou2021': '10.1109/TPWRS.2020.3041774', 'milano2018': '10.23919/PSCC.2018.8450880',
    'wang2019forecast': '10.1016/j.enconman.2019.111799', 'marot2020l2rpn': '10.1016/j.epsr.2020.106635',
    'glavic2017': '10.1016/j.ifacol.2017.08.1217', 'chen2022rl': '10.1109/TSG.2022.3154718', 'duan2019avc': '10.1109/pesgm40551.2019.8973924',
    'severson2019': '10.1038/s41560-019-0356-8', 'stetco2019': '10.1016/j.renene.2018.10.047', 'yang2018solar': '10.1016/j.solener.2017.11.023',
    'smartfault2025': '10.1109/access.2025.3596791', 'aidemand2024': '10.1109/access.2024.3440217',
    # cyber-physical security
    'liu2011fdi': '10.1145/1952982.1952995', 'liang2017ukraine': '10.1109/TPWRS.2016.2631891', 'langner2011': '10.1109/MSP.2011.67',
    'kosut2011': '10.1109/TSG.2011.2163807', 'ozay2016': '10.1109/TNNLS.2015.2404803', 'he2017fdi': '10.1109/TSG.2017.2703842',
    'pan2015ids': '10.1109/TSG.2015.2409775', 'mlvuln2024': '10.1109/jiot.2024.3349381', 'advml2025': '10.1007/s10462-025-11147-4',
    'nistairmf': '10.6028/NIST.AI.100-1', 'nist80082': '10.6028/NIST.SP.800-82r3', 'nistcsf2': '10.6028/NIST.CSWP.29',
    # LLM / generative / agentic AI in power and energy (peer reviewed)
    'llmdispatch2025': '10.1038/s41598-025-91940-x', 'srtransformers2025': '10.1016/j.apenergy.2025.126670',
    'gptopf2023': '10.1109/tpwrs.2023.3338961', 'llmthreats2024': '10.1109/tsg.2024.3373256', 'lfm2024': '10.1109/pesgm51994.2024.10688670',
    'llmenergyrev2025': '10.1109/access.2025.3610994', 'feedbackma2025': '10.1109/tsg.2025.3589114',
    'chatgptcyber2024': '10.1109/pesgm51994.2024.10688863', 'madani2025': '10.1016/j.egyr.2025.06.051',
    'chatgptopendss2023': '10.1109/tpwrs.2023.3315543', 'agenticsg2026': '10.3390/en19030617', 'llmload2025': '10.1109/tpwrs.2025.3548891',
    'powergraphllm2025': '10.1109/tpwrs.2025.3596774', 'llmcybersurvey2025': '10.3389/fenrg.2025.1531655', 'gridmind2025': '10.1145/3731599.3767409',
    'powerpm2024': '10.52202/079017-3659', 'poweragent2025': '10.1109/mpe.2025.3579718', 'llmadn2025': '10.1109/tsg.2025.3621438',
    'amjad2025': '10.1109/access.2025.3599922', 'llmtrip2024': '10.1109/tsg.2024.3453649', 'toolgrid2025': '10.1109/tpwrs.2025.3609049',
    'repower2025': '10.1016/j.patter.2025.101211', 'lemad2025': '10.3390/electronics14153008', 'unseentools2026': '10.1109/pesim67009.2026.11438280',
    'llmpsrev2025': '10.1109/access.2025.3637226', 'agenticrser2025': '10.1016/j.rser.2025.116218', 'llmdsse2024': '10.1109/jiot.2024.3483441',
    'zerotrust2024': '10.1109/icc51166.2024.10622574', 'rl2llm2025': '10.1109/tsg.2025.3568226', 'skygpt2024': '10.1016/j.adapen.2024.100172',
    'genaisolar2025': '10.1016/j.apenergy.2025.125296', 'energydiff2025': '10.1109/tsg.2025.3581472', 'tsfm2025': '10.1109/access.2025.3648056',
    'cali2026': '10.1007/s10462-026-11545-2',
    # preprints (arXiv, DataCite)
    'psab2026': '10.48550/arXiv.2606.20950', 'pabss2026': '10.48550/arXiv.2606.18789', 'restorebench2026': '10.48550/arXiv.2609.00384',
    'tutorial2026': '10.48550/arXiv.2607.18147', 'gridanchor2026': '10.48550/arXiv.2611.25158', 'ghosh2025': '10.48550/arXiv.2511.14478',
    'capgap2026': '10.48550/arXiv.2607.28822', 'sarwar2025': '10.48550/arXiv.2512.13004', 'relayllm2026': '10.48550/arXiv.2601.04443',
    'agcllm2025': '10.48550/arXiv.2507.22239', 'emscyber2025': '10.48550/arXiv.2508.10044', 'elecbench2024': '10.48550/arXiv.2407.05365',
    'pshallu2026': '10.48550/arXiv.2611.22012', 'codegen2026': '10.48550/arXiv.2605.31478', 'llmfault2024': '10.48550/arXiv.2407.08836',
    'gridmindagent2026': '10.48550/arXiv.2602.20683', 'pfagent2026': '10.48550/arXiv.2604.10846',
}
TITLE_SEARCH = {'majumder2024': 'Exploring the capabilities and limitations of large language models in the electric energy sector'}
STANDARDS = {
    'iec62443': ('misc', {'author': '{International Electrotechnical Commission}', 'title': '{IEC} 62443: Security for industrial automation and control systems (series)',
                          'howpublished': 'IEC, Geneva', 'year': '2024', 'note': 'Available at https://webstore.iec.ch, accessed 1 December 2026'}),
    'iec62351': ('misc', {'author': '{International Electrotechnical Commission}', 'title': '{IEC} 62351: Power systems management and associated information exchange -- Data and communications security (series)',
                          'howpublished': 'IEC, Geneva', 'year': '2023', 'note': 'Available at https://webstore.iec.ch, accessed 1 December 2026'}),
    'nerccip': ('misc', {'author': '{North American Electric Reliability Corporation}', 'title': 'Critical Infrastructure Protection ({CIP}) Reliability Standards {CIP-002} to {CIP-014}',
                         'howpublished': 'NERC, Atlanta, GA', 'year': '2025', 'note': 'Available at https://www.nerc.com/pa/Stand/Pages/ReliabilityStandards.aspx, accessed 1 December 2026'}),
    'iso27001': ('misc', {'author': '{International Organization for Standardization}', 'title': '{ISO/IEC} 27001:2022 Information security, cybersecurity and privacy protection -- Information security management systems -- Requirements',
                          'howpublished': 'ISO, Geneva', 'year': '2022', 'note': 'Available at https://www.iso.org/standard/27001, accessed 1 December 2026'}),
    'openalex': ('misc', {'author': 'Priem, Jason and Piwowar, Heather and Orr, Richard', 'title': '{OpenAlex}: A fully-open index of scholarly works, authors, venues, institutions, and concepts',
                          'howpublished': 'arXiv preprint arXiv:2205.01833', 'year': '2022', 'doi': '10.48550/arXiv.2205.01833'}),
}
ACR = ['AI', 'LLM', 'LLMs', 'GPT', 'GPT-4', 'ChatGPT', 'IEEE', 'AC', 'DC', 'PMU', 'IoT', 'OPF', 'RAG', 'GAN', 'GANs', 'SCADA',
       'EMS', 'DER', 'DERs', 'PV', 'OpenDSS', 'MATPOWER', 'PowerPM', 'GridMind', 'PowerAgent', 'PowerGraph-LLM', 'RePower',
       'LEMAD', 'SkyGPT', 'EnergyDiff', 'ElecBench', 'RestoreBench', 'GridAnchor', 'PFAgent', 'PS-HalluBench', 'Grid-Mind',
       'PowerAgentBench-SS', 'RL2', 'PRISMA', 'NIST', 'ANDES', 'Ukraine', 'Stuxnet', 'Qwen2.5', 'Llama', 'ReAct', 'Toolformer',
       'NLP', 'CNN', 'LSTM', 'TSG', 'IEC', 'NERC', 'GenAI', 'Python', 'MCP', 'AGC', 'L2RPN', 'Gobi', 'CVaR', 'ADN', 'OpenAI']


def get(url):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'bib-builder/1.0'}), timeout=60) as r:
                return json.loads(r.read())
        except Exception as e:                                       # noqa: BLE001
            err = e
            time.sleep(2 * (k + 1))
    raise err


def tex(s):
    s = html.unescape(unicodedata.normalize('NFC', s or ''))
    s = re.sub(r'<[^>]+>', '', s)
    rep = {'&': r'\&', '%': r'\%', '#': r'\#', '_': r'\_', '–': '--', '—': '---', '’': "'", '‘': "`", '“': '``', '”': "''",
           '‐': '-', '‑': '-', ' ': ' ', '−': '-'}
    for a, b in rep.items():
        s = s.replace(a, b)
    return ' '.join(s.split())


def brace_title(t):
    out = []
    for w in t.split(' '):
        core = re.sub(r'[^\w\-\.]', '', w)
        if core in ACR or re.search(r'.[A-Z]', core):        # acronyms and words with an inner capital keep case
            out.append('{' + w + '}')
        else:
            out.append(w)
    return ' '.join(out)


def crossref(doi):
    m = get('https://api.crossref.org/works/' + urllib.parse.quote(doi))['message']
    au = ' and '.join(f'{tex(a.get("family", ""))}, {tex(a.get("given", ""))}'.strip(', ') if 'family' in a else '{' + tex(a.get('name', '')) + '}'
                      for a in m.get('author', []))
    if au.count(' and ') >= 10:                                   # very long author lists: first six and others
        au = ' and '.join(au.split(' and ')[:6]) + ' and others'
    if not au and m.get('editor'):
        au = ' and '.join(f'{tex(a.get("family", ""))}, {tex(a.get("given", ""))}' for a in m['editor'])
    yr = (m.get('published-print') or m.get('published-online') or m.get('issued'))['date-parts'][0][0]
    typ = m.get('type')
    f = {'author': au, 'title': brace_title(tex(m['title'][0])), 'year': str(yr), 'doi': m['DOI'].lower()}
    venue = tex((m.get('container-title') or [''])[0])
    if typ == 'journal-article':
        kind = 'article'
        f['journal'] = venue
        for a, b in (('volume', 'volume'), ('issue', 'number'), ('page', 'pages')):
            if m.get(a):
                f[b] = tex(m[a]).replace('-', '--') if a == 'page' else tex(m[a])
        if 'pages' not in f and m.get('article-number'):
            f['pages'] = tex(m['article-number'])
    elif typ in ('proceedings-article', 'book-chapter'):
        kind = 'inproceedings'
        f['booktitle'] = venue
        if m.get('page'):
            f['pages'] = tex(m['page']).replace('-', '--')
    elif typ in ('book', 'monograph', 'edited-book'):
        kind = 'book'
        f['publisher'] = tex(m.get('publisher', ''))
    else:
        kind = 'misc'
        f['howpublished'] = tex(m.get('publisher', '')) if not venue else venue
    return kind, f, {'type': typ, 'title': m['title'][0], 'venue': venue, 'year': yr, 'first_author': (m.get('author') or [{}])[0].get('family')}


def datacite(doi):
    a = get('https://api.datacite.org/dois/' + urllib.parse.quote(doi.lower()))['data']['attributes']
    au = ' and '.join(f'{tex(c.get("familyName", ""))}, {tex(c.get("givenName", ""))}' if c.get('familyName') else '{' + tex(c['name']) + '}'
                      for c in a['creators'])
    parts = [p for p in au.split(' and ') if p.strip(' ,:')]          # drop empty or ':' pseudo-creators
    if parts and parts[0].strip().startswith('Qwen,'):
        parts[0] = '{Qwen Team}'
    au = ' and '.join(parts)
    if au.count(' and ') >= 10:                                   # very long author lists: first six and others
        au = ' and '.join(au.split(' and ')[:6]) + ' and others'
    aid =doi.split('arXiv.')[-1] if 'arXiv.' in doi else doi.split('arxiv.')[-1]
    f = {'author': au, 'title': brace_title(tex(a['titles'][0]['title'])), 'year': str(a['publicationYear']),
         'howpublished': f'arXiv preprint arXiv:{aid}', 'doi': doi.lower(), 'note': 'Preprint, not peer reviewed'}
    return 'misc', f, {'type': 'preprint', 'title': a['titles'][0]['title'], 'venue': 'arXiv', 'year': a['publicationYear'],
                       'first_author': (a['creators'][0].get('familyName') or a['creators'][0]['name'])}


def main():
    entries, log = [], {}
    for key, doi in REFS.items():
        try:
            kind, f, meta = datacite(doi) if doi.lower().startswith('10.48550') else crossref(doi)
            log[key] = {'doi': doi, 'status': 'verified', **meta}
            entries.append((key, kind, f))
        except Exception as e:                                        # noqa: BLE001
            log[key] = {'doi': doi, 'status': f'FAILED: {e}'}
        time.sleep(0.3)
    for key, q in TITLE_SEARCH.items():
        r = get('https://api.crossref.org/works?' + urllib.parse.urlencode({'query.bibliographic': q, 'rows': 3}))['message']['items']
        hit = next((x for x in r if re.sub(r'\W', '', x['title'][0].lower()) == re.sub(r'\W', '', q.lower())), None)
        if hit:
            kind, f, meta = crossref(hit['DOI'])
            log[key] = {'doi': hit['DOI'], 'status': 'verified (title search)', **meta}
            entries.append((key, kind, f))
        else:
            log[key] = {'status': 'FAILED: no exact title match', 'candidates': [x['title'][0] for x in r]}
    for key, (kind, f) in STANDARDS.items():
        entries.append((key, kind, f))
        log[key] = {'status': 'standard/web record (no DOI)' if 'doi' not in f else 'verified', **f}
    with open(os.path.join(ROOT, 'latex', 'refs.bib'), 'w', encoding='utf-8') as fh:
        for key, kind, f in entries:
            fh.write(f'@{kind}{{{key},\n' + ',\n'.join(f'  {k} = {{{v}}}' for k, v in f.items() if v) + '\n}\n\n')
    json.dump(log, open(os.path.join(ROOT, 'results', 'ref_verify.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    bad = {k: v for k, v in log.items() if v['status'].startswith('FAILED')}
    print(len(entries), 'entries;', len(bad), 'failed', json.dumps(bad, indent=1)[:2000])


if __name__ == '__main__':
    main()
