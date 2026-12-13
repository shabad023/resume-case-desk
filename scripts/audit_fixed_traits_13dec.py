"""Deploy audit D2 (13 Dec 2026): what do department / programme / UG-PG features buy? Leave-company-out mean within-company
AUC on every eval_ok company, with and without the fixed-trait features, plus how a student's rank moves by department.
Usage: python3 -I audit_fixed_traits_13dec.py <project_dir> <entries.parquet> <out_txt>"""
import sys, os, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
P, ep, outp = sys.argv[1:4]
S = os.path.join(P, 'scripts'); sys.path.insert(0, S)
src = open(f'{S}/final_models.py').read().split('lines = []')[0]
src = src.replace("md, ep, rawp, tierp, idxp, out = sys.argv[1:7]", "").replace("sys.path.insert(0, __file__.rsplit('/', 1)[0])", "")
ns = {'md': f'{P}/model_data', 'ep': ep, 'rawp': f'{P}/models/raw_features.parquet', 'tierp': f'{P}/models/org_tiers.csv',
      'idxp': f'{P}/index.csv', 'out': None, '__file__': f'{S}/final_models.py'}
exec(compile(src, 'final_models', 'exec'), ns)
alld = pd.concat([ns['tr'], ns['te']], ignore_index=True); ok = alld[alld.eval_ok == 1]
VARIANTS = {'full model': [], 'without department + programme': ['te_dept', 'te_program'], 'without department + programme + UG/PG': ['te_dept', 'te_program', 'is_pg']}
L = []; R = {}
for name, drop in VARIANTS.items():
    sc = {}
    for c in ok.company_no.unique():
        k = alld.company_no == c
        tabs, prior = ns['te_tables'](alld[~k])
        fit_d, pred_d = ns['apply_te'](alld[~k], tabs, prior), ns['apply_te'](alld[k], tabs, prior)
        g = pred_d.group.iloc[0]; cols = [x for x in ns['FEATURES'][g] if x not in drop]
        m, med = ns['fit'](fit_d[fit_d.group == g], cols)
        sc.update(dict(zip(alld.loc[k, 'resume_id'], m.predict_proba(ns['demean'](pred_d, cols, med))[:, 1])))
    A = ok.assign(s=ok.resume_id.map(sc)); R[name] = A
    per = A.groupby(['group', 'company_no']).apply(lambda d: roc_auc_score(d.y_passed_screen, d.s), include_groups=False).rename('auc').reset_index()
    L.append(f"{name:45s} mean AUC {per.auc.mean():.3f} | business {per[per.group=='business'].auc.mean():.3f} | tech {per[per.group=='tech'].auc.mean():.3f} | companies > 0.5: {(per.auc > .5).sum()}/{len(per)}")
    print(L[-1], flush=True)
# rank change by department when dept/programme are dropped (median within-company percentile)
a, b = R['full model'], R['without department + programme']
pa = a.groupby('company_no').s.rank(pct=True); pb = b.groupby('company_no').s.rank(pct=True)
D = pd.DataFrame({'dept': a.dept.astype(str), 'program': a.program, 'group': a.group, 'delta': 100 * (pb - pa)})
T = D.groupby(['group', 'dept']).delta.agg(['size', 'median']).query('size >= 150').round(1).sort_values('median')
L.append('\nMedian rank change (points) if department + programme were removed, by department (>= 150 applicants):'); L.append(T.to_string())
open(outp, 'w').write('\n'.join(L)); print('\n'.join(L[3:]))
