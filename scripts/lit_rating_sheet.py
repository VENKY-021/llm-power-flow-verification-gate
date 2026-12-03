"""Revision round 1: appraisal sample of 100 core records (the 30 earlier records + 70 new, random with a fixed seed)
for two independent raters, with open-access full-text links from OpenAlex.
Writes data/appraisal_sample100.json and send/rater_sheet_appraisal_100.xlsx (rater B, blank) and
data/rater_A_sheet.xlsx (rater A, blank).  usage: python lit_rating_sheet.py"""
import csv
import json
import os
import random
import time
import urllib.parse
import urllib.request

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRIT = [('eligible', 'Eligible (1/0): generative, foundation-model or agentic AI is central AND the task is electric power or '
         'energy-system engineering AND the study reports an evaluation'),
        ('problem', 'Clearly defined engineering problem (0 absent, 1 vague, 2 specific task and setting)'),
        ('method', 'Technical method described (0 absent, 1 named only, 2 model, inputs and procedure described)'),
        ('data', 'Data or test system transparent (0 not stated, 1 named only, 2 named and described or public)'),
        ('baseline', 'Baseline comparison (0 none, 1 vague or against "traditional methods" only, 2 explicit named baseline '
         'under the same conditions)'),
        ('physical', 'Physical verification of AI outputs (0 none, 1 simulation mentioned without checking AI outputs, '
         '2 AI outputs checked with a power-system solver, simulator or physical constraints)'),
        ('repro', 'Reproducibility (0 nothing, 1 partial: data or prompts only, 2 code and data released or public benchmark)'),
        ('limits', 'Limitations and uncertainty reported (0 none, 1 brief, 2 explicit failure cases or uncertainty)')]


def get(url):
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'lit-review-script/1.0'}), timeout=60) as r:
                return json.loads(r.read())
        except Exception:                                    # noqa: BLE001
            time.sleep(3 * (k + 1))
    return None


def main():
    core = [json.loads(l) for l in open(os.path.join(ROOT, 'data', 'lit_core.jsonl'), encoding='utf-8')]
    first30 = [r['id'] for r in csv.DictReader(open(os.path.join(ROOT, 'data', 'lit_core_sample.csv'), encoding='utf-8'))]
    rest = [r for r in core if r['id'] not in first30]
    random.seed(21)
    new70 = random.sample(rest, 70)
    byid = {r['id']: r for r in core}
    sample = [byid[i] for i in first30] + new70
    for r in sample:
        oid = r['id'].rsplit('/', 1)[-1]
        d = get('https://api.openalex.org/works/' + oid + '?select=id,doi,best_oa_location,open_access,primary_location')
        time.sleep(1.1)
        loc = (d or {}).get('best_oa_location') or {}
        r['oa_pdf'] = loc.get('pdf_url') or ''
        r['oa_landing'] = loc.get('landing_page_url') or ''
        r['is_oa'] = bool(((d or {}).get('open_access') or {}).get('is_oa'))
        r['link'] = ('https://doi.org/' + r['doi']) if r['doi'] else (r['oa_landing'] or r['id'])
    json.dump(sample, open(os.path.join(ROOT, 'data', 'appraisal_sample100.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    for who, path in (('B', os.path.join(ROOT, 'send', 'rater_sheet_appraisal_100.xlsx')),
                      ('A', os.path.join(ROOT, 'data', 'rater_A_sheet.xlsx'))):
        wb = Workbook()
        ins = wb.active; ins.title = 'Instructions'
        ins['A1'] = f'Appraisal of 100 studies — rater {who}. Rate independently; do not look at the other rater\'s sheet.'
        ins['A1'].font = Font(bold=True)
        lines = ['Open each study with the link (full text if accessible, otherwise the abstract) and fill the yellow cells.',
                 'Column "basis": F = full text read, A = abstract only.',
                 'If a study is not eligible, enter eligible = 0 and leave the other scores empty.', '']
        lines += [f'{k}: {d}' for k, d in CRIT]
        for i, s in enumerate(lines, start=3):
            ins.cell(row=i, column=1, value=s)
        ins.column_dimensions['A'].width = 150
        ws = wb.create_sheet('Ratings')
        head = ['no', 'title', 'year', 'venue', 'link', 'open_access_pdf', 'basis'] + [k for k, _ in CRIT] + ['notes']
        ws.append(head)
        for c in ws[1]:
            c.font = Font(bold=True)
        fill = PatternFill('solid', fgColor='FFF4C2')
        for n, r in enumerate(sample, start=1):
            ws.append([n, r['title'], r['year'], r['venue'], r['link'], r['oa_pdf'], '', '', '', '', '', '', '', '', '', ''])
            for col in range(7, 17):
                ws.cell(row=n + 1, column=col).fill = fill
        for col, w in zip('ABCDEFGHIJKLMNOP', (5, 70, 6, 30, 32, 32, 6, 8, 8, 8, 8, 8, 8, 8, 8, 30)):
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows(min_row=2, max_col=2):
            row[1].alignment = Alignment(wrap_text=True)
        dv01 = DataValidation(type='list', formula1='"0,1"', allow_blank=True); ws.add_data_validation(dv01); dv01.add('H2:H101')
        dv = DataValidation(type='list', formula1='"0,1,2"', allow_blank=True); ws.add_data_validation(dv); dv.add('I2:O101')
        dvb = DataValidation(type='list', formula1='"F,A"', allow_blank=True); ws.add_data_validation(dvb); dvb.add('G2:G101')
        wb.save(path)
    print(len(sample), 'records;', sum(r['is_oa'] for r in sample), 'open access;', sum(bool(r['oa_pdf']) for r in sample), 'with pdf link')


if __name__ == '__main__':
    main()
