"""Add ability evidence (all resumes) and JD-fit features (families done so far) to train/test.
Usage: python3 -I add_to_model_data.py <work_dir> <model_data_dir> <out_dir> <jdfit csv>..."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit('/', 1)[0]); from abilities import ABILITIES
work, md, out, *fits = sys.argv[1:]
E = pd.read_parquet(f'{work}/entry_abilities.parquet')
S = E[['resume_id']].copy()
for a in ABILITIES: S[a] = E.type_w * E[f's_{a}']
def top2(x):
    v = np.sort(x.values)[::-1]; return (v[0] + 0.5 * (v[1] if len(v) > 1 else 0)) / 1.5
D = S.groupby('resume_id')[ABILITIES].agg(top2); D.columns = [f'ev_{a}' for a in ABILITIES]
F = pd.concat([pd.read_csv(f).drop(columns=[f'ev_{a}' for a in ABILITIES]) for f in fits])
for name in ['train', 'test']:
    d = pd.read_csv(f'{md}/{name}.csv')
    d = d.drop(columns=[c for c in d.columns if c in set(D.columns) | set(F.columns) - {'resume_id'}])
    d = d.merge(D, left_on='resume_id', right_index=True, how='left')
    d[list(D.columns)] = d[list(D.columns)].fillna(0)
    d = d.merge(F, on='resume_id', how='left')
    d.to_csv(f'{out}/{name}.csv', index=False)
    print(name, d.shape, 'jd_fit filled:', d.jd_fit.notna().sum())
