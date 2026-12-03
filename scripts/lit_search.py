"""PRISMA identification step: reproducible searches in OpenAlex (journals/conferences/preprints with DOI)
and the arXiv API (preprints). Writes data/lit_raw.jsonl and results/lit_search_log.json.
usage: python lit_search.py"""
import json
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROM, TO = '2019-01-01', '2026-11-30'

AI = ('"large language model" OR "large language models" OR LLM OR LLMs OR "generative AI" OR '
      '"generative artificial intelligence" OR ChatGPT OR GPT-4 OR "foundation model" OR "agentic AI" OR '
      '"AI agent" OR "AI agents" OR "LLM agent" OR "LLM-based agent"')
PS = ('"power system" OR "power systems" OR "power grid" OR "electric grid" OR "smart grid" OR "power distribution" OR '
      '"distribution network" OR "transmission network" OR "power flow" OR "electricity grid" OR "energy system" OR '
      '"renewable energy" OR substation OR "power engineering"')
QUERIES = {'Q1': f'({AI}) AND ({PS})'}

ARXIV = ('(abs:"large language model" OR abs:"generative AI" OR abs:"agentic" OR abs:"LLM agent" OR abs:"foundation model") '
         'AND (abs:"power system" OR abs:"power grid" OR abs:"smart grid" OR abs:"power flow" OR abs:"distribution network" '
         'OR abs:"energy system")')


def get(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'lit-review-script/1.0'}),
                                        timeout=60) as r:
                return r.read()
        except Exception as e:                                   # noqa: BLE001
            time.sleep(5 * (k + 1))
            err = e
    raise err


def abstract(inv):
    if not inv:
        return ''
    pos = {}
    for w, ps in inv.items():
        for p in ps:
            pos[p] = w
    return ' '.join(pos[i] for i in sorted(pos))


def openalex(q):
    out, page = [], 1
    flt = f'title_and_abstract.search:{q},from_publication_date:{FROM},to_publication_date:{TO}'
    while True:
        url = ('https://api.openalex.org/works?' + urllib.parse.urlencode(
            {'filter': flt, 'per-page': 200, 'page': page,
             'select': 'id,doi,title,publication_year,publication_date,type,primary_location,abstract_inverted_index,'
                       'cited_by_count,authorships,language,is_retracted'}))
        d = json.loads(get(url))
        for w in d['results']:
            src = ((w.get('primary_location') or {}).get('source') or {})
            out.append({'src': 'openalex', 'id': w['id'], 'doi': (w.get('doi') or '').replace('https://doi.org/', '').lower(),
                        'title': w.get('title') or '', 'year': w.get('publication_year'), 'date': w.get('publication_date'),
                        'type': w.get('type'), 'venue': src.get('display_name') or '', 'venue_type': src.get('type') or '',
                        'abstract': abstract(w.get('abstract_inverted_index')), 'cites': w.get('cited_by_count', 0),
                        'n_auth': len(w.get('authorships') or []), 'lang': w.get('language'),
                        'retracted': w.get('is_retracted', False)})
        print(len(out), flush=True)
        if len(d['results']) < 200:
            break
        page += 1
        time.sleep(2.0)
    return out


def arxiv(q):
    out, start, ns = [], 0, {'a': 'http://www.w3.org/2005/Atom'}
    while True:
        url = 'https://export.arxiv.org/api/query?' + urllib.parse.urlencode(
            {'search_query': q, 'start': start, 'max_results': 200, 'sortBy': 'submittedDate', 'sortOrder': 'descending'})
        root = ET.fromstring(get(url))
        ents = root.findall('a:entry', ns)
        for e in ents:
            date = e.find('a:published', ns).text[:10]
            if not (FROM <= date <= TO):
                continue
            aid = e.find('a:id', ns).text.rsplit('/abs/', 1)[-1]
            out.append({'src': 'arxiv', 'id': aid, 'doi': '', 'title': ' '.join(e.find('a:title', ns).text.split()),
                        'year': int(date[:4]), 'date': date, 'type': 'preprint', 'venue': 'arXiv', 'venue_type': 'repository',
                        'abstract': ' '.join(e.find('a:summary', ns).text.split()), 'cites': None,
                        'n_auth': len(e.findall('a:author', ns)), 'lang': 'en', 'retracted': False})
        if len(ents) < 200 or start > 4000:
            break
        start += 200
        time.sleep(3.5)
    return out


def main():
    log, rows = {'date_executed': time.strftime('%Y-%m-%d'), 'period': [FROM, TO], 'queries': {}}, []
    for k, q in QUERIES.items():
        r = openalex(q)
        log['queries'][k] = {'database': 'OpenAlex (title and abstract)', 'query': q, 'n': len(r)}
        rows += r
        print(k, len(r))
    # The arXiv API refused requests from this network (HTTP 403, 1 Dec 2026); OpenAlex indexes arXiv preprints,
    # so arXiv records enter through Q1 (venue 'arXiv (Cornell University)').
    with open(os.path.join(ROOT, 'data', 'lit_raw.jsonl'), 'w', encoding='utf-8') as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + '\n')
    json.dump(log, open(os.path.join(ROOT, 'results', 'lit_search_log.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
