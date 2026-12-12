"""Run resume_features.extract on every resume text (about 4.5 min on 2 cores).
Usage: python3 -I extract_all.py <resume_root> <out raw_features.parquet>"""
import sys, os, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resume_features import extract
from multiprocessing import Pool
def go(a):
    rid, p = a; r = extract(open(p, errors='ignore').read()); r['resume_id'] = rid; return r
if __name__ == '__main__':
    root, outp = sys.argv[1:3]
    paths = [(f[:-4], os.path.join(root, d, f)) for d in sorted(os.listdir(root)) for f in sorted(os.listdir(os.path.join(root, d))) if f.endswith('.txt')]
    with Pool(2) as pool:
        rows = pool.map(go, paths, chunksize=500)
    pd.DataFrame(rows).to_parquet(outp, index=False); print(len(rows))
