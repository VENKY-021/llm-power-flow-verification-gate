"""Render every page of the manuscript at low resolution into a new folder and build contact sheets.
usage: python render_pages.py <tag> [dpi] [per_sheet]"""
import glob
import os
import subprocess
import sys

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    tag = sys.argv[1]; dpi = sys.argv[2] if len(sys.argv) > 2 else '45'; per = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    out = os.path.join(ROOT, 'check', tag)
    os.makedirs(out, exist_ok=True)
    subprocess.run(['pdftoppm', '-r', dpi, '-png', os.path.join(ROOT, 'latex', 'main.pdf'), os.path.join(out, 'p')], check=True)
    fs = sorted(glob.glob(os.path.join(out, 'p-*.png')))
    cols = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    for s in range(0, len(fs), per):
        ims = [Image.open(f) for f in fs[s:s + per]]
        w, h = ims[0].size; rows = (len(ims) + cols - 1) // cols
        sheet = Image.new('RGB', (cols * w, rows * h), 'white')
        for i, im in enumerate(ims):
            sheet.paste(im, ((i % cols) * w, (i // cols) * h))
        sheet.save(os.path.join(ROOT, 'check', f'{tag}_sheet{s // per + 1}.png'))
    print(len(fs), 'pages')


if __name__ == '__main__':
    main()
