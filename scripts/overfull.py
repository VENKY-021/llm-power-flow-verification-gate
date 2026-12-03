"""List overfull boxes wider than a threshold with the .tex file they come from.
usage: python overfull.py [threshold_pt]"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
thr = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
log = open(os.path.join(ROOT, 'latex', 'main.log'), encoding='latin-1').read()
pat = re.compile(r'\((?:\./)?([\w\-]+\.tex)|\)|Overfull \\hbox \(([\d.]+)pt too wide\) in (?:paragraph|alignment) at lines (\d+)--(\d+)')
stack, n = [], 0
for m in pat.finditer(log):
    if m.group(1):
        stack.append(m.group(1))
    elif m.group(0) == ')':
        if stack:
            stack.pop()
    elif m.group(2) and float(m.group(2)) > thr:
        n += 1
        print(stack[-1] if stack else '?', m.group(2), 'lines', m.group(3), m.group(4))
print('overfull >', thr, 'pt:', n)
