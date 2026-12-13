"""Pre-deployment audit D1 + D2 (13 Dec 2026): calibration of the page's 'chance' figure and fairness by department /
programme / UG-PG, on LEAVE-COMPANY-OUT scores (the model never saw the company it scores), every eval_ok company.
chance = company shortlist rate x calibration lift at the rank (exactly scoring.score's formula, final_models.json lifts).
Usage: python3 -I audit_model_13dec.py <project_dir> <entries.parquet> <out_dir>"""
import sys, os, json, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
P, ep, outd = sys.argv[1:4]; os.makedirs(outd, exist_ok=True)
S = os.path.join(P, 'scripts'); sys.path.insert(0, S)
src = open(f'{S}/final_models.py').read().split('lines = []')[0]
src = src.replace("md, ep, rawp, tierp, idxp, out = sys.argv[1:7]", "").replace("sys.path.insert(0, __file__.rsplit('/', 1)[0])", "")
ns = {'md': f'{P}/model_data', 'ep': ep, 'rawp': f'{P}/models/raw_features.parquet', 'tierp': f'{P}/models/org_tiers.csv',
      'idxp': f'{P}/index.csv', 'out': None, '__file__': f'{S}/final_models.py'}
exec(compile(src, 'final_models', 'exec'), ns)
alld = pd.concat([ns['tr'], ns['te']], ignore_index=True)
M = json.load(open(f'{P}/models/final_models.json'))
ok = alld[alld.eval_ok == 1].copy()
rank = {}
for c in ok.company_no.unique():
    k = alld.company_no == c
    tabs, prior = ns['te_tables'](alld[~k])
    fit_d, pred_d = ns['apply_te'](alld[~k], tabs, prior), ns['apply_te'](alld[k], tabs, prior)
    g = pred_d.group.iloc[0]; cols = ns['FEATURES'][g]
    m, med = ns['fit'](fit_d[fit_d.group == g], cols)
    p = m.predict_proba(ns['demean'](pred_d, cols, med))[:, 1]
    pl = pd.Series(p); pct = ((pl.values[:, None] > pl.values[None, :]).mean(1) + 0.5 * (pl.values[:, None] == pl.values[None, :]).mean(1))
    rank.update(dict(zip(alld.loc[k, 'resume_id'], pct)))
ok['pct'] = ok.resume_id.map(rank)
rate = ok.groupby('company_no').y_passed_screen.mean()
def chance(r):
    cal = M['calibration'][r.group]; edges = list(cal['bins']) + [1.0]
    mids = [(edges[i] + edges[i + 1]) / 2 for i in range(len(cal['lift']))]
    return min(0.95, rate[r.company_no] * np.interp(r.pct, mids, cal['lift']))
ok['chance'] = ok.apply(chance, axis=1)
L = []
L.append(f"Leave-company-out: {ok.company_no.nunique()} companies, {len(ok)} applicants, {int(ok.y_passed_screen.sum())} passed")
# ---- D1 calibration
ok['cbin'] = pd.cut(ok.chance, [0, .05, .1, .2, .3, .4, .5, .7, 1.0], include_lowest=True)
C = ok.groupby('cbin', observed=True).agg(n=('chance', 'size'), shown_chance=('chance', 'mean'), actual=('y_passed_screen', 'mean')).round(3)
L.append('\nD1 CALIBRATION - shown chance vs what actually happened (leave-company-out)'); L.append(C.to_string())
L.append(f"Brier {np.mean((ok.chance - ok.y_passed_screen) ** 2):.4f} vs base-rate-only {np.mean((ok.company_no.map(rate) - ok.y_passed_screen) ** 2):.4f}")
for g, d in ok.groupby('group'):
    L.append(f"  {g}: mean shown {d.chance.mean():.3f} vs actual {d.y_passed_screen.mean():.3f}")
ok['rbin'] = pd.cut(ok.pct, [0, .2, .4, .6, .8, .9, 1.0], include_lowest=True)
R = ok.groupby(['group', 'rbin'], observed=True).agg(n=('pct', 'size'), lift_actual=('y_passed_screen', 'mean')).reset_index()
R['lift_actual'] = (R.lift_actual / R.group.map(ok.groupby('group').y_passed_screen.mean())).round(3)
R['lift_used_by_page'] = [M['calibration'][g]['lift'][i % 6] for i, g in enumerate(R.group)]
L.append('\nLift by rank band: actual (leave-company-out) vs the lift the page uses'); L.append(R.to_string(index=False))
# ---- D2 fairness
ok['level'] = np.where(ok.is_pg == 1, 'PG', 'UG')
def grp_table(col, min_n=150):
    rows = []
    for v, d in ok.groupby(col):
        if len(d) < min_n or d.y_passed_screen.sum() < 10: continue
        auc = np.nan
        try:
            aucs = [roc_auc_score(x.y_passed_screen, x.pct) for _, x in d.groupby('company_no') if x.y_passed_screen.nunique() == 2 and len(x) >= 10]
            auc = np.mean(aucs) if aucs else np.nan
        except Exception: pass
        rows.append({col: v, 'n': len(d), 'actual_rate': d.y_passed_screen.mean(), 'shown_chance': d.chance.mean(),
                     'ratio_shown_to_actual': d.chance.mean() / max(d.y_passed_screen.mean(), 1e-9),
                     'median_rank_passed': 100 * d[d.y_passed_screen == 1].pct.median(), 'within_company_auc': auc})
    return pd.DataFrame(rows).sort_values('n', ascending=False).round(3)
for col in ['level', 'program', 'dept', 'role_family']:
    T = grp_table(col); T.to_csv(f'{outd}/fairness_by_{col}.csv', index=False)
    L.append(f'\nD2 by {col} (groups >= 150 applicants, >= 10 passed): shown chance vs actual; ratio < 0.8 = page too gloomy, > 1.25 = too rosy')
    L.append(T.to_string(index=False))
# department weight in the model
for g in ['business', 'tech']:
    mm = M['models'][g]; cf = mm['coef']
    L.append(f"\n{g} model coefficients on fixed traits: " + ', '.join(f"{k} {cf[k]:+.3f}" for k in ['te_dept', 'te_program', 'is_pg'] if k in cf) + '  | largest |coef|: ' + ', '.join(f"{k} {v:+.3f}" for k, v in sorted(cf.items(), key=lambda x: -abs(x[1]))[:6]))
ok[['resume_id', 'company_no', 'role_family', 'group', 'dept', 'program', 'level', 'y_passed_screen', 'pct', 'chance']].to_csv(f'{outd}/lco_scores.csv', index=False)
open(f'{outd}/audit_model_out.txt', 'w').write('\n'.join(L)); print('\n'.join(L))
