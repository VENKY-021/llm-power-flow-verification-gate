"""Contact sheet of rendered pages: python montage.py <dir> <out.png> [cols]"""
import glob, sys
from PIL import Image
fs = sorted(glob.glob(sys.argv[1] + '/*.png')); cols = int(sys.argv[3]) if len(sys.argv) > 3 else 4
ims = [Image.open(f) for f in fs]; w, h = ims[0].size; rows = (len(ims) + cols - 1) // cols
sheet = Image.new('RGB', (cols * w, rows * h), 'white')
for i, im in enumerate(ims):
    sheet.paste(im, ((i % cols) * w, (i // cols) * h))
sheet.save(sys.argv[2])
