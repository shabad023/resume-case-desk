"""Sanity test of the scorer the student page uses (13 Dec 2026, Shabad's request).
1. Per role family: random companies; random NOT-shortlisted applicants vs shortlisted students of the same company, each
   resume TEXT run through scoring.load_job / features / score (the page's path). Shortlisted should rank higher.
2. Cross-role: resumes shortlisted by PRODUCT companies scored for SDE companies (should rank lower than for product),
   and the reverse (SDE-shortlisted scored for product).
Caveat: the final models were fitted on these applicants (in-sample). Out-of-sample per-company accuracy is in
models/final_models_profiles.csv (CV / test AUC).
Usage: python3 -I validate_by_family.py <models> <resume_root> <out_dir>"""
import sys, os, json, random, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scoring
models, root, out = sys.argv[1:4]
random.seed(13); rng = np.random.default_rng(13)
M = json.load(open(f'{models}/final_models.json')); P = pd.read_parquet(f'{models}/pools.parquet')
prof = pd.DataFrame(M['profiles'])
paths = {f[:-4]: os.path.join(root, d, f) for d in os.listdir(root) for f in os.listdir(os.path.join(root, d))}
ctxs = {}
def ctx(cno):
    if cno not in ctxs: ctxs[cno] = scoring.load_job(models, company=str(cno))
    return ctxs[cno]
def rank(rid, cno):
    c = ctx(cno); f = scoring.features(c, open(paths[rid], errors='ignore').read()); s = scoring.score(c, f)
    return 100 * s['pct'], 100 * s['chance']
rows = []
# ---------- 1. per family ----------
ok = P.groupby('company_role').y_passed_screen.agg(['sum', 'size'])
for fam, g in prof.groupby('role_family'):
    cands = [r for _, r in g.iterrows() if ok.loc[r.company_role, 'sum'] >= 5 and ok.loc[r.company_role, 'size'] - ok.loc[r.company_role, 'sum'] >= 5]
    for r in random.sample(cands, min(4, len(cands))):
        pool = P[P.company_role == r.company_role]
        for y in (1, 0):
            for rid in pool[pool.y_passed_screen == y].resume_id.sample(5, random_state=int(rng.integers(1e6))):
                pc, ch = rank(rid, r.company_no)
                rows.append(dict(test='own company', family=fam, company=r.company_role, company_no=r.company_no, resume_id=rid,
                                 shortlisted=y, rank_pct=pc, chance=ch))
R1 = pd.DataFrame(rows)
# ---------- 2. cross role ----------
sde = prof[(prof.role_family == 'SDE') & prof.company_role.isin(ok[ok['sum'] >= 10].index)].sort_values('n', ascending=False).head(4)
prd = prof[prof.role_family == 'Product']
rows = []
for src_fam, src, dst_fam, dst in [('Product', prd, 'SDE', sde), ('SDE', sde, 'Product', prd)]:
    sl = P[P.company_no.isin(src.company_no) & (P.y_passed_screen == 1)].sample(30, random_state=1)
    for _, s in sl.iterrows():
        own, _ = rank(s.resume_id, s.company_no)
        for _, d in dst.iterrows():
            if d.company_no == s.company_no: continue
            x, _ = rank(s.resume_id, d.company_no)
            rows.append(dict(direction=f'{src_fam}-shortlisted -> {dst_fam} company', resume_id=s.resume_id, own_company=s.company_role,
                             own_rank=own, other_company=d.company_role, other_rank=x))
R2 = pd.DataFrame(rows)
R1.round(2).to_csv(f'{out}/validate_own_company.csv', index=False); R2.round(2).to_csv(f'{out}/validate_cross_role.csv', index=False)
# ---------- report ----------
pd.set_option('display.width', 250)
def pairwin(g):
    a, b = g[g.shortlisted == 1].rank_pct.values, g[g.shortlisted == 0].rank_pct.values
    return float(np.mean([(x > y) + 0.5 * (x == y) for x in a for y in b]))
S = R1.groupby('family').apply(lambda g: pd.Series({'companies': g.company.nunique(),
        'shortlisted median rank': g[g.shortlisted == 1].rank_pct.median(), 'not shortlisted median rank': g[g.shortlisted == 0].rank_pct.median(),
        'shortlisted ranked above (pairs, same company)': np.mean([pairwin(x) for _, x in g.groupby('company')])}), include_groups=False)
print('TEST 1 - same company: random shortlisted vs not-shortlisted resumes (5 + 5 per company)'); print(S.round(1).to_string())
print(); print('Per company:'); print(R1.groupby(['family', 'company']).apply(lambda g: pd.Series({'shortlisted median': g[g.shortlisted == 1].rank_pct.median(),
        'not shortlisted median': g[g.shortlisted == 0].rank_pct.median(), 'pair win': pairwin(g)}), include_groups=False).round(2).to_string())
print(); print('TEST 2 - cross role (30 shortlisted resumes each way)')
C = R2.groupby('direction').agg(resumes=('resume_id', 'nunique'), own_company_median=('own_rank', 'median'), other_role_median=('other_rank', 'median'),
                                lower_in_other_role=('other_rank', lambda s: np.mean(s.values < R2.loc[s.index, 'own_rank'].values)))
print(C.round(2).to_string())
print(); print('Per target company:'); print(R2.groupby(['direction', 'other_company']).other_rank.median().round(1).to_string())
