"""Second pass: for open-access records without a PDF, fetch the landing page HTML and keep it as full text when it
contains the article body (> 25,000 characters of text). Updates data/fulltext_snippets.json.
usage: python lit_fulltext_html.py"""
import html
import json
import os
import re
import time
import urllib.request

from lit_fulltext import FT, KW, ROOT


def main():
    S = json.load(open(os.path.join(ROOT, 'data', 'appraisal_sample100.json'), encoding='utf-8'))
    out = json.load(open(os.path.join(ROOT, 'data', 'fulltext_snippets.json'), encoding='utf-8'))
    added = 0
    for n, r in enumerate(S, start=1):
        if out[str(n)]['fulltext'] or not r.get('oa_landing'):
            continue
        try:
            req = urllib.request.Request(r['oa_landing'], headers={'User-Agent': 'Mozilla/5.0 (research appraisal script)'})
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read().decode('utf-8', errors='ignore')
        except Exception:                                    # noqa: BLE001
            continue
        t = re.sub(r'(?s)<(script|style)[^>]*>.*?</\1>', ' ', raw)
        t = html.unescape(re.sub(r'<[^>]+>', ' ', t))
        t = re.sub(r'\s+', ' ', t)
        if len(t) < 25000:
            continue
        open(os.path.join(FT, f'{n:03d}.html.txt'), 'w', encoding='utf-8').write(t)
        sn = {k: [t[max(0, m.start() - 140): m.end() + 140] for m in re.finditer(p, t, re.I)][:4] for k, p in KW.items()}
        sn['n_chars'] = len(t)
        out[str(n)] = {'title': r['title'], 'fulltext': True, 'snippets': sn, 'source': 'html'}
        added += 1
        time.sleep(1.0)
    json.dump(out, open(os.path.join(ROOT, 'data', 'fulltext_snippets.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('added', added, '; full texts now', sum(v['fulltext'] for v in out.values()))


if __name__ == '__main__':
    main()
