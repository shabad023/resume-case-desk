"""Is the model actually working? 15 random resumes per role family (13 Dec 2026, Shabad's request after the refit).
For each of the 7 role families: 15 random students who PASSED a company's resume screen (interview / test shortlist or
offer) and 15 random applicants of the same family who did NOT, each from a random company of that family (profiles with
eval_ok = 1, i.e. >= 10 passed and >= 30 Applied).
Each resume is ranked inside its own company's applicant pool twice:
  - OUT OF SAMPLE (the honest test): the family's model is refitted WITHOUT that company (leave-company-out), then the
    company's applicants are scored - the model has never seen this company or these students;
  - ON THE PAGE (in sample): the resume TEXT through scoring.load_job / features / score, exactly what a student sees.
A working model puts passed students higher: 'pairs right' = share of (passed, not passed) pairs ordered correctly
(= AUC on these 30; 0.5 = coin toss). With 15 + 15 the 95% interval is about +-0.2, so read families together.
Because 15 + 15 is small, the same leave-company-out scoring is then run on EVERY applicant of every eval_ok company
('all applicants' table): mean within-company AUC and how many companies rank their passed students above the rest.
Usage: python3 -I validate_15_per_family.py <project_dir> <entries.parquet> <resume_root> <out_csv>"""
import sys, os, json, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
P, ep, root, outp = sys.argv[1:5]
S = os.path.join(P, 'scripts'); sys.path.insert(0, S)
src = open(f'{S}/final_models.py').read().split('lines = []')[0]
src = src.replace("md, ep, rawp, tierp, idxp, out = sys.argv[1:7]", "").replace("sys.path.insert(0, __file__.rsplit('/', 1)[0])", "")
md, rawp, tierp, idxp = f'{P}/model_data', f'{P}/models/raw_features.parquet', f'{P}/models/org_tiers.csv', f'{P}/index.csv'
ns = {'md': md, 'ep': ep, 'rawp': rawp, 'tierp': tierp, 'idxp': idxp, 'out': None, '__file__': f'{S}/final_models.py'}
exec(compile(src, 'final_models', 'exec'), ns)
alld = pd.concat([ns['tr'], ns['te']], ignore_index=True)
import scoring
rng = np.random.default_rng(1313)
paths = {f[:-4]: os.path.join(root, d, f) for d in os.listdir(root) for f in os.listdir(os.path.join(root, d))}
ok = alld[alld.eval_ok == 1]
rows = []
for fam, g in ok.groupby('role_family'):
    for passed in (1, 0):
        cand = g[g.y_passed_screen == passed]
        # random company first (so big companies do not dominate), then a random student of it
        for _ in range(15):
            c = rng.choice(sorted(cand.company_no.unique()))
            pool = cand[(cand.company_no == c) & ~cand.resume_id.isin([r['resume_id'] for r in rows])]
            r = pool.iloc[rng.integers(len(pool))]
            rows.append({'role_family': fam, 'company_no': int(c), 'company_role': r.company_role, 'resume_id': r.resume_id,
                         'passed': passed})
V = pd.DataFrame(rows)
oos = {}
for c in ok.company_no.unique():
    k = alld.company_no == c
    tabs, prior = ns['te_tables'](alld[~k])                          # family model refitted without company c
    fit_d, pred_d = ns['apply_te'](alld[~k], tabs, prior), ns['apply_te'](alld[k], tabs, prior)
    g = pred_d.group.iloc[0]; cols = ns['FEATURES'][g]
    m, med = ns['fit'](fit_d[fit_d.group == g], cols)
    pr = pd.Series(m.predict_proba(ns['demean'](pred_d, cols, med))[:, 1]).rank(pct=True)
    oos.update(dict(zip(alld.loc[k, 'resume_id'], 100 * pr.values)))
V['rank_out_of_sample'] = V.resume_id.map(oos).round(1)
ctx = {}
def page_rank(rid, c):
    if c not in ctx: ctx[c] = scoring.load_job(f'{P}/models', company=str(c))
    s = scoring.score(ctx[c], scoring.features(ctx[c], open(paths[rid], errors='ignore').read()))
    return round(100 * s['pct'], 1)
V['rank_on_page'] = [page_rank(r.resume_id, r.company_no) for r in V.itertuples()]
V.to_csv(outp, index=False)

def pairs(d, col):
    a, b = d[d.passed == 1][col].values, d[d.passed == 0][col].values
    return np.mean([(x > y) + 0.5 * (x == y) for x in a for y in b])
out = []
for fam, d in list(V.groupby('role_family')) + [('ALL', V)]:
    out.append({'family': fam, 'companies': d.company_no.nunique(),
                'passed median rank (out of sample)': d[d.passed == 1].rank_out_of_sample.median(),
                'not passed median rank (out of sample)': d[d.passed == 0].rank_out_of_sample.median(),
                'pairs right (out of sample)': round(pairs(d, 'rank_out_of_sample'), 2),
                'passed in top half (out of sample)': f"{(d[d.passed == 1].rank_out_of_sample > 50).sum()}/{(d.passed == 1).sum()}",
                'pairs right (page, in sample)': round(pairs(d, 'rank_on_page'), 2)})
R = pd.DataFrame(out)
pd.set_option('display.width', 250)
print(R.to_string(index=False))
R.to_csv(outp.replace('.csv', '_summary.csv'), index=False)

from sklearn.metrics import roc_auc_score
A = ok.assign(r=ok.resume_id.map(oos))
per = A.groupby(['role_family', 'company_role']).apply(lambda d: roc_auc_score(d.y_passed_screen, d.r), include_groups=False).rename('auc').reset_index()
F = per.groupby('role_family').agg(companies=('auc', 'size'), mean_auc=('auc', 'mean'), companies_above_half=('auc', lambda x: f"{(x > 0.5).sum()}/{len(x)}"))
F['passed median rank'] = A[A.y_passed_screen == 1].groupby('role_family').r.median().round(1)
F['not passed median rank'] = A[A.y_passed_screen == 0].groupby('role_family').r.median().round(1)
F.loc['ALL'] = [len(per), per.auc.mean(), f"{(per.auc > 0.5).sum()}/{len(per)}", A[A.y_passed_screen == 1].r.median().round(1), A[A.y_passed_screen == 0].r.median().round(1)]
F['mean_auc'] = F.mean_auc.astype(float).round(3)
print('\nALL applicants, leave-company-out (every eval_ok company):'); print(F.to_string())
F.to_csv(outp.replace('.csv', '_all_applicants.csv')); per.round(4).to_csv(outp.replace('.csv', '_per_company.csv'), index=False)
