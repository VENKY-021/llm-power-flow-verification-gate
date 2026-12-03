"""Download open-access full texts of the 100-record appraisal sample (PDF via OpenAlex links, arXiv PDFs for arXiv
records) and extract evidence snippets for rater A around the appraisal keywords.
Downloads go to data/fulltext/ (untrusted content, only converted to text). Writes data/fulltext_snippets.json.
usage: python lit_fulltext.py"""
import json
import os
import re
import subprocess
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FT = os.path.join(ROOT, 'data', 'fulltext')
KW = {'baseline': r'baseline|compared (with|to|against)|outperform|benchmark(ed)? against|comparison with',
      'physical': r'pandapower|MATPOWER|PSS/?E|PowerFactory|DIgSILENT|OpenDSS|PSCAD|ANDES|power flow solver|Newton-Raphson|'
                  r'feasib|constraint violation|verif(y|ied|ication) (with|against|using)|simulat(ed|ion) (results|platform)',
      'repro': r'github\.com|gitlab|zenodo|huggingface\.co|code (is|are) (publicly )?available|available (at|on|from)|'
               r'open[- ]source(d)? (code|data|implementation)|data availability',
      'limits': r'limitation|hallucinat|failure case|fails? (to|when)|uncertaint|error analysis|future work'}


def fetch(url, path):
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (research appraisal script)'})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if not data.startswith(b'%PDF'):
            return False
        open(path, 'wb').write(data)
        return True
    except Exception:                                        # noqa: BLE001
        return False


def main():
    os.makedirs(FT, exist_ok=True)
    S = json.load(open(os.path.join(ROOT, 'data', 'appraisal_sample100.json'), encoding='utf-8'))
    out = {}
    for n, r in enumerate(S, start=1):
        pdf = os.path.join(FT, f'{n:03d}.pdf'); txt = pdf[:-4] + '.txt'
        urls = [r.get('oa_pdf') or '']
        m = re.search(r'arxiv\.(\d{4}\.\d{4,5})', (r.get('doi') or '') + ' ' + (r.get('oa_landing') or ''), re.I)
        if m:
            urls.append(f'https://arxiv.org/pdf/{m.group(1)}')
        got = os.path.exists(pdf) or any(u and fetch(u, pdf) for u in urls)
        snips = {}
        if got:
            if not os.path.exists(txt):
                subprocess.run(['pdftotext', '-q', pdf, txt], check=False)
            t = open(txt, encoding='utf-8', errors='ignore').read() if os.path.exists(txt) else ''
            t = re.sub(r'\s+', ' ', t)
            for k, p in KW.items():
                hits = [t[max(0, mm.start() - 140): mm.end() + 140] for mm in re.finditer(p, t, re.I)]
                snips[k] = hits[:4]
            snips['n_chars'] = len(t)
        out[n] = {'title': r['title'], 'fulltext': bool(got and snips.get('n_chars', 0) > 2000), 'snippets': snips}
        time.sleep(0.5)
    json.dump(out, open(os.path.join(ROOT, 'data', 'fulltext_snippets.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(sum(v['fulltext'] for v in out.values()), 'full texts of', len(out))


if __name__ == '__main__':
    main()
