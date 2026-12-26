"""Locate and index CASIA iris images.
CASIA-IrisV1:          SSS_s_i.bmp (or .jpg)       -> eye SSS, session s
CASIA-Iris-Interval:   .../SSS/L|R/S1SSSL01.jpg    -> eye SSS + L/R (no session in the name)"""
import os, re
V1 = re.compile(r'^(\d{3})_(\d)_(\d)\.(bmp|jpg|jpeg|png)$', re.I)
IV = re.compile(r'^S1(\d{3})([LR])(\d{2})\.(jpg|jpeg|bmp|png)$', re.I)

def index(root):
    """returns (dataset name, list of dicts {path, eye, session, file}) for the dataset found under root"""
    v1, iv = [], []
    for d, _, files in os.walk(root):
        for f in files:
            m = V1.match(f)
            if m: v1.append(dict(path=os.path.join(d, f), eye=m.group(1), session=int(m.group(2)), file=f)); continue
            m = IV.match(f)
            if m: iv.append(dict(path=os.path.join(d, f), eye=m.group(1) + m.group(2), session=0, file=f))
    if len(v1) >= len(iv):
        return 'CASIA-IrisV1', sorted(v1, key=lambda r: r['file'])
    return 'CASIA-Iris-Interval', sorted(iv, key=lambda r: r['file'])

def find_roots(base='/kaggle/input'):
    """every directory under base that holds a CASIA iris dataset, by dataset name"""
    found = {}
    if not os.path.isdir(base): return found
    for entry in sorted(os.listdir(base)):
        root = os.path.join(base, entry)
        name, recs = index(root)
        if len(recs) >= 100 and name not in found: found[name] = root
    return found
