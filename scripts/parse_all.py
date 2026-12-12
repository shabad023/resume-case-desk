"""Parse every anonymised resume into entries, keeping bullets newline-joined (needed for depth features).
Usage: python3 -I parse_all.py <scripts_dir> <resume_root> <out.parquet>"""
import os, sys, pandas as pd
from multiprocessing import Pool
src = open(os.path.join(sys.argv[1], 'parse_entries.py')).read().replace(
    "body = ' '.join(e['bullets'])", "body = '\\n'.join(e['bullets'])")
assert "'\\n'.join" in src
ns = {}; exec(compile(src.split("if __name__ == '__main__':")[0], 'parse_entries', 'exec'), ns)
parse = ns['parse']
root, outp = sys.argv[2], sys.argv[3]
paths = [(f[:-4], os.path.join(root, d, f)) for d in sorted(os.listdir(root))
         for f in sorted(os.listdir(os.path.join(root, d))) if f.endswith('.txt')]
def go(a):
    rid, p = a
    return [dict(e, resume_id=rid, entry_no=i) for i, e in enumerate(parse(open(p, errors='ignore').read()))]
if __name__ == '__main__':
    with Pool(4) as pool:
        rows = [r for x in pool.map(go, paths, chunksize=300) for r in x]
    df = pd.DataFrame(rows); df.to_parquet(outp, index=False); print(df.shape)
