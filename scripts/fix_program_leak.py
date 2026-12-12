"""Fix a label leak found in the 11 Dec 2026 audit.

index.csv 'program' was filled from two sources: Applied resumes from the channeli admin export mostly carry
the long form ('btechbacheloroftechnology'), every later stage the short form ('btech'). The long form therefore
only ever appears on Applied rows, so `program`, the prog_* one-hots and te_program told the model the label
(te_program within-profile AUC 0.83 on TEST). No analysis so far used these columns.

This script maps long -> short, rebuilds prog_<p> = (program == p) and te_program (smoothed shortlist rate,
m = 50, learned on TRAIN only, prior = train mean) exactly as originally defined.
Usage: python3 -I fix_program_leak.py <model_data_dir> <out_dir>
"""
import sys, pandas as pd

LONG = {'btechbacheloroftechnology': 'btech', 'barchbachelorofarchitecture': 'barch', 'bsbachelorofscience': 'bs',
        'bsmsbachelorofsciencemasterofscience': 'bsms', 'mtechmasteroftechnology': 'mtech',
        'mscmasterofscience': 'msc', 'phddoctorofphilosophy': 'phd', 'marchmasterofarchitecture': 'march',
        'mdesmasterofdesign': 'mdes'}
PROGS = ['btech', 'mtech', 'bsms', 'imt', 'bs', 'barch', 'msc', 'phd']

md, out = sys.argv[1:3]
D = {n: pd.read_csv(f'{md}/{n}.csv', low_memory=False) for n in ['train', 'test', 'offer_only_profiles']}
for d in D.values():
    d['program'] = d.program.replace(LONG)
    for p in PROGS:
        d[f'prog_{p}'] = (d.program == p).astype(int)
tr = D['train']
prior = tr.y_passed_screen.mean()
g = tr.groupby('program').y_passed_screen.agg(['sum', 'size'])
enc = (g['sum'] + 50 * prior) / (g['size'] + 50)
for n, d in D.items():
    if 'te_program' in d.columns:
        d['te_program'] = d.program.map(enc).fillna(prior)
    d.to_csv(f'{out}/{n}.csv', index=False)
    print(n, d.shape, 'long forms left:', d.program.isin(LONG).sum(), '| programs:', sorted(d.program.dropna().unique()))
