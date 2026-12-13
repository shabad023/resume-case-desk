"""Every past applicant's entries (entry_review.entries) with the entry's JD fit for the company it applied to.
Usage: python3 -I entry_table.py <models> <resume_root> <out.parquet>   (~5 min, 2 processes)"""
import os, sys, glob, json
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import entry_review as ER
from lookup_tiers import load_tiers
from abilities import ABILITIES
from scoring import FAM

models, root, outp = sys.argv[1:4]
P = pd.read_parquet(f'{models}/pools.parquet', columns=['resume_id', 'company_no', 'company_role', 'role_family', 'selection_process', 'group', 'student_id', 'y_passed_screen'])
W = {f: pd.read_csv(f'{models}/jd_weights_{s}.csv').set_index('company_no') for f, s in FAM.items()}
T = load_tiers(models)
paths = {os.path.basename(p)[:-4]: p for p in glob.glob(f'{root}/*/*.txt')}
JOBS = [(r.resume_id, int(r.company_no), r.role_family) for r in P.itertuples()]


def go(job):
    rid, cno, fam = job
    w = W[fam].loc[cno].to_dict()
    rows = []
    for r in ER.entries(open(paths[rid], errors='ignore').read(), w, T):
        d = dict(resume_id=rid, company_no=cno, i=r['i'], section=r['section'], kind=r['kind'], is_lead=r['is_lead'],
                 n_bullets=r['n_bullets'], has_number=int(r['has_number']), fit=r['fit'], core=r['core'], tier=r.get('tier'))
        d.update({f's_{a}': r['s'][a] for a in ABILITIES})
        for k, v in (r.get('por') or {}).items(): d[f'por_{k}'] = v
        for k, v in (r.get('project') or {}).items(): d[f'proj_{k}'] = v
        rows.append(d)
    return rows


if __name__ == '__main__':
    with Pool(2) as pool:
        rows = [x for part in pool.imap(go, JOBS, chunksize=200) for x in part]
    D = pd.DataFrame(rows)
    D.to_parquet(outp, index=False)
    print(D.shape, D.resume_id.nunique())
