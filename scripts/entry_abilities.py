"""Ability evidence per resume entry (all families) + resume-level ability evidence and tools.

Usage: python3 -I entry_abilities.py <entries.parquet> <resume_root> <out_dir>
Writes entry_abilities.parquet (one row per entry) and resume_abilities.parquet (one row per resume).
"""
import os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from abilities import ABILITIES, ability_hits, tools_in

TYPE_W = {'internship': 1.0, 'research_project': 0.9, 'publication': 0.8,
          'project': 0.6, 'por': 0.5, 'award': 0.3}


def _hits(texts):
    return [ability_hits(t) for t in texts]


def _tools(args):
    rid, path, used_text = args
    full = open(path, errors='ignore').read()
    return rid, ';'.join(sorted(tools_in(full))), ';'.join(sorted(tools_in(used_text)))


if __name__ == '__main__':
    ep, root, out = sys.argv[1:4]
    e = pd.read_parquet(ep)
    text = (e.header.fillna('') + ' . ' + e.body.fillna('')).tolist()
    chunks = [text[i:i + 5000] for i in range(0, len(text), 5000)]
    with Pool(2) as p:
        hits = [h for part in p.map(_hits, chunks) for h in part]
    H = pd.DataFrame(hits, index=e.index)
    for a in ABILITIES:
        e[f'h_{a}'] = H[a]                                   # distinct lexicon terms hit
        e[f's_{a}'] = np.minimum(1.0, H[a] / 3.0)          # 1 term = 0.33, 2 = 0.67, 3+ = 1
    lead = (e.section == 'por') & (e.is_lead == 1)
    e.loc[lead, 's_leadership'] = 1.0
    e['type_w'] = e.kind.map(TYPE_W).fillna(0.3)
    e.loc[lead, 'type_w'] = 0.6
    e.drop(columns=['body']).to_parquet(f'{out}/entry_abilities.parquet', index=False)

    # resume-level evidence: 1 - prod(1 - type_w * s)
    r = pd.DataFrame({'resume_id': e.resume_id})
    for a in ABILITIES:
        r[f'ev_{a}'] = np.log1p(-np.clip(e.type_w * e[f's_{a}'], 0, 0.999))
    R = r.groupby('resume_id').sum()
    R = 1 - np.exp(R)
    R.columns = [c for c in R.columns]

    # tools: listed anywhere on the resume vs actually used in internship / project bullets
    used = (e[e.section.isin(['internship', 'project'])]
            .assign(t=lambda d: d.header.fillna('') + ' ' + d.body.fillna(''))
            .groupby('resume_id').t.apply(' '.join))
    paths = {f[:-4]: os.path.join(root, d, f) for d in os.listdir(root) for f in os.listdir(os.path.join(root, d))}
    args = [(rid, paths[rid], used.get(rid, '')) for rid in paths]
    with Pool(2) as p:
        tl = p.map(_tools, args, chunksize=500)
    T = pd.DataFrame(tl, columns=['resume_id', 'tools_any', 'tools_used']).set_index('resume_id')
    R = T.join(R, how='left').fillna({f'ev_{a}': 0 for a in ABILITIES})
    R.reset_index().to_parquet(f'{out}/resume_abilities.parquet', index=False)
    print(R.shape); print(R.describe().round(3).T)
