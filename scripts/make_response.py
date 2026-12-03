"""Fill notes/RESPONSE_TEMPLATE.md with the values of the LaTeX macros (all from result files) and write
send/Response_to_reviewer.md. {{Name}} -> value of \\Name; {{KAPPA_SENTENCE}} from the appraisal macros.
Stops with an error if a placeholder has no value.  usage: python make_response.py"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def macros():
    M = {}
    for f in ('macros_auto.tex', 'macros_rev1.tex', 'macros_appraisal.tex'):
        for k, v in re.findall(r'\\newcommand\{\\(\w+)\}\{(.*)\}\s*$', open(os.path.join(ROOT, 'latex', f), encoding='utf-8').read(), re.M):
            M[k] = v.replace('{,}', ',').replace('--', '-').replace('\\,', ' ')
    return M


def main():
    M = macros()
    if M.get('ApKappaElig', 'pending') == 'pending':
        M['KAPPA_SENTENCE'] = ('the second rating is in progress and the agreement values will be added before '
                               'resubmission.')
    else:
        M['KAPPA_SENTENCE'] = (f"kappa = {M['ApKappaElig']} for eligibility and weighted kappa = {M['ApKappaPhys']} for "
                               f"physical verification.")
    t = open(os.path.join(ROOT, 'notes', 'RESPONSE_TEMPLATE.md'), encoding='utf-8').read()
    miss = sorted(set(k for k in re.findall(r'\{\{(\w+)\}\}', t) if k not in M))
    if miss:
        raise SystemExit(f'missing values: {miss}')
    out = re.sub(r'\{\{(\w+)\}\}', lambda m: M[m.group(1)], t)
    os.makedirs(os.path.join(ROOT, 'send'), exist_ok=True)
    open(os.path.join(ROOT, 'send', 'Response_to_reviewer.md'), 'w', encoding='utf-8').write(out)
    print('ok', len(out.split()), 'words')
    t = open(os.path.join(ROOT, 'notes', 'REPO_README_TEMPLATE.md'), encoding='utf-8').read()
    miss = sorted(set(k for k in re.findall(r'\{\{(\w+)\}\}', t) if k not in M))
    if miss:
        raise SystemExit(f'README missing values: {miss}')
    open(os.path.join(ROOT, 'notes', 'REPO_README.md'), 'w', encoding='utf-8').write(
        re.sub(r'\{\{(\w+)\}\}', lambda m: M[m.group(1)], t))
    print('README ok')


if __name__ == '__main__':
    main()
