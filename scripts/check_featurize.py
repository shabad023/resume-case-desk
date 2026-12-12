"""Check that featurize.py (one resume at a time) reproduces the training features of final_models.py.
Usage: python3 -I check_featurize.py <final_dir> <resume_root> <jd_weights_dir> <org_tiers.csv> [n=300]"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from featurize import featurize
fd, root, wd, tp = sys.argv[1:5]; n = int(sys.argv[5]) if len(sys.argv) > 5 else 300
M = json.load(open(f'{fd}/final_models.json')); P = pd.read_parquet(f'{fd}/pools.parquet')
FAM = {'Data/Analytics/AI': 'data', 'Consulting/Strategy/Business': 'consulting', 'SDE': 'sde', 'Core/Hardware': 'core',
       'Finance/Risk': 'finance', 'Quant/Trading': 'quant', 'Product': 'product'}
W = {f: pd.read_csv(f'{wd}/jd_weights_{k}.csv').set_index('company_no') for f, k in FAM.items()}
tiers = pd.read_csv(tp).set_index('org').tier.to_dict()
paths = {f[:-4]: os.path.join(root, d, f) for d in os.listdir(root) for f in os.listdir(os.path.join(root, d))}
S = pd.concat([g.sample(min(len(g), max(20, n // 7)), random_state=0) for _, g in P.groupby('role_family')])
cols = sorted(set(M['models']['business']['features'] + M['models']['tech']['features']) - {'te_dept', 'te_program'}) + ['dept', 'program']
bad = {c: 0 for c in cols}
for _, r in S.iterrows():
    w = W[r.role_family].loc[r.company_no].to_dict()
    f = featurize(open(paths[r.resume_id], errors='ignore').read(), r.role_family, r.selection_process, w, tiers, M['dept_of_program'])
    for c in cols:
        a, b = r[c], f[c]
        same = (str(a) == str(b)) if c in ('dept', 'program') else ((pd.isna(a) and pd.isna(b)) or (pd.notna(a) and pd.notna(b) and abs(float(a) - float(b)) < 1e-3))
        if not same:
            bad[c] += 1
            if bad[c] <= 2: print('MISMATCH', c, r.resume_id, a, b)
print(f'{len(S)} resumes checked;', 'all features identical' if not any(bad.values()) else {k: v for k, v in bad.items() if v})
