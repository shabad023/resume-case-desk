"""Does a resume's fit to ITS OWN JD separate passed students better than its fit to other JDs?
If yes, the JD weights carry real job-specific signal (not just general resume quality).
Usage: python3 -I own_jd_test.py <model_data_dir> <family> <jdfit.csv> <jd_weights.csv>[,<more jd_weights.csv>...]
Extra weight files (other families) widen the pool of rival JDs; the family's own file goes first."""
import os, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from abilities import ABILITIES
md, fam, fp, wp = sys.argv[1:5]
tr = pd.read_csv(f'{md}/train.csv', low_memory=False); tr = tr[(tr.role_family == fam) & (tr.eval_ok == 1)]
F = pd.read_csv(fp).set_index('resume_id')
W = pd.concat([pd.read_csv(x) for x in wp.split(',')]).drop_duplicates('company_no').set_index('company_no')
W = W[W.jd_source == 'jd']
D = F.loc[tr.resume_id, [f'ev_{a}' for a in ABILITIES]].values
res = []
for p, g in tr.groupby('company_no'):
    idx = (tr.company_no == p).values
    y = g.y_passed_screen.values
    aucs = {c: roc_auc_score(y, D[idx] @ W.loc[c, [f'w_{a}' for a in ABILITIES]].values) for c in W.index}
    own = aucs.get(p, np.nan)
    flat = roc_auc_score(y, D[idx].mean(1))
    rank = (pd.Series(aucs).rank(ascending=False)[p] if p in aucs else np.nan)
    res.append((g.company_role.iloc[0][:45], round(own, 3), round(np.mean(list(aucs.values())), 3), round(flat, 3), rank, len(aucs)))
r = pd.DataFrame(res, columns=['profile', 'own_JD_AUC', 'avg_any_JD_AUC', 'equal_weights_AUC', 'own_rank', 'of'])
print(r.to_string(index=False))
print('own JD beats the average of other JDs in', int((r.own_JD_AUC > r.avg_any_JD_AUC).sum()), 'of', int(r.own_JD_AUC.notna().sum()),
      '| mean own rank', round(r.own_rank.mean(), 1))
