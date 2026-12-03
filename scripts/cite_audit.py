"""Citation audit: bib entries vs cited keys, groups with more than two keys, typed [n] citations.
usage: python cite_audit.py"""
import glob
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(ROOT, 'latex')


def main():
    bib = set(re.findall(r'@\w+\{([^,]+),', open(os.path.join(TEX, 'refs.bib'), encoding='utf-8').read()))
    cited, groups, typed = set(), [], []
    for f in sorted(glob.glob(os.path.join(TEX, '*.tex'))):
        s = open(f, encoding='utf-8').read()
        for g in re.findall(r'\\cite\{([^}]*)\}', s):
            ks = [k.strip() for k in g.split(',')]
            cited |= set(ks)
            groups.append((os.path.basename(f), ks))
        typed += [(os.path.basename(f), m) for m in re.findall(r'(?<![\w\\])\[\d+(?:[,\u2013-]\s*\d+)*\]', s)]
    print('bib entries', len(bib), 'cited keys', len(cited))
    print('uncited', sorted(bib - cited))
    print('missing from bib', sorted(cited - bib))
    print('groups with >2 keys', [g for g in groups if len(g[1]) > 2])
    print('typed [n]', typed[:20])


if __name__ == '__main__':
    main()
