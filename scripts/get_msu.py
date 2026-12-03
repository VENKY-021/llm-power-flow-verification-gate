"""Download and extract the public Mississippi State University / Oak Ridge National Laboratory power-system attack
dataset ("three-class" version, files data1.csv ... data15.csv) into data/msu/triple.  Requires py7zr.
usage: python get_msu.py"""
import os
import urllib.request

import py7zr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = 'http://www.ece.uah.edu/~thm0009/icsdatasets/triple.7z'


def main():
    d = os.path.join(ROOT, 'data', 'msu'); os.makedirs(d, exist_ok=True)
    arc = os.path.join(d, 'triple.7z')
    if not os.path.exists(arc):
        urllib.request.urlretrieve(URL, arc)
    with py7zr.SevenZipFile(arc) as z:
        z.extractall(os.path.join(d, 'triple'))
    print(sorted(os.listdir(os.path.join(d, 'triple')))[:5], '...')


if __name__ == '__main__':
    main()
