"""How well does each feature separate passed-screen from not, INSIDE each profile?

Usage: python3 -I check_signal.py <model_data_dir> <jdfit.csv> <family>
Within-profile AUC (0.5 = no signal), averaged over TRAIN profiles of the family (eval_ok only),
plus a grouped-CV logistic model: old features vs old + JD-fit features.
"""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold

md, fp, family = sys.argv[1:4]
tr = pd.read_csv(f'{md}/train.csv', low_memory=False); te = pd.read_csv(f'{md}/test.csv', low_memory=False)
F = pd.read_csv(fp)
new = [c for c in F.columns if c not in ('resume_id', 'jd_source')]
def prep(d):
    d = d[(d.role_family == family)]
    d = d.drop(columns=[c for c in F.columns if c != 'resume_id' and c in d.columns])   # train.csv may already hold older copies
    d = d.merge(F, on='resume_id', how='left')
    d = d.copy(); d['neg_best_intern_tier'] = -d.best_intern_tier.fillna(5)
    return d
tr, te = prep(tr), prep(te)

base = ['cgpa', 'class_xii_pct', 'n_internships', 'n_projects', 'n_por_lead', 'n_awards', 'pct_bullets_number',
        'role_skill_match', 'neg_best_intern_tier', 'n_tier1_interns', 'has_cp', 'n_publications', 'is_pg']

def within_auc(d, col):
    out = []
    for p, g in d[d.eval_ok == 1].groupby('company_role'):
        x = g[col]
        if x.nunique() > 1 and g.y_passed_screen.nunique() == 2:
            out.append(roc_auc_score(g.y_passed_screen, x.fillna(x.median())))
    return np.mean(out), np.mean(np.array(out) > 0.5), len(out)

rows = []
for c in base + new:
    a, share, n = within_auc(tr, c)
    rows.append((c, 'new' if c in new else 'old', round(a, 3), f'{share:.0%}', n))
print(pd.DataFrame(rows, columns=['feature', 'set', 'mean_within_AUC', 'profiles_AUC>0.5', 'n_profiles'])
      .sort_values('mean_within_AUC', ascending=False).to_string(index=False))

# grouped CV on train companies; profile-demeaned features so we compare students in the same pool
def demean(d, cols):
    X = d[cols].astype(float).copy()
    X = X.fillna(X.median()).fillna(0)   # a column empty for the whole family (tool cover when no JD lists tools)
    return X - X.groupby(d.company_role).transform('mean')
def cv_auc(cols):
    X, y, gr = demean(tr, cols), tr.y_passed_screen, tr.company_no
    aucs = []
    for a, b in GroupKFold(min(5, gr.nunique())).split(X, y, gr):   # Finance/Risk has only 2 train companies
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
        m.fit(X.iloc[a], y.iloc[a], logisticregression__sample_weight=tr.sample_weight.iloc[a])
        pb = m.predict_proba(X.iloc[b])[:, 1]
        sub = tr.iloc[b].assign(p=pb)
        aucs += [roc_auc_score(g.y_passed_screen, g.p) for _, g in sub[sub.eval_ok == 1].groupby('company_role')
                 if g.y_passed_screen.nunique() == 2]
    return np.mean(aucs)
fit_cols = ['jd_fit', 'jd_fit_top3', 'best_intern_fit', 'top2_project_fit', 'best_por_fit', 'share_fit_entries',
            'jd_tool_cov_used', 'jd_tools_listed_only']
print(f'\nGrouped {min(5, tr.company_no.nunique())}-fold CV over train companies, mean within-profile AUC')
print(' old features only      :', round(cv_auc(base), 3))
print(' old + JD-fit features  :', round(cv_auc(base + fit_cols), 3))
print(' JD-fit features only   :', round(cv_auc(fit_cols), 3))

# test companies (never touched while building)
def test_auc(cols):
    X, y = demean(tr, cols), tr.y_passed_screen
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
    m.fit(X, y, logisticregression__sample_weight=tr.sample_weight)
    Xt = demean(te, cols); te['p'] = m.predict_proba(Xt)[:, 1]
    return {p: round(roc_auc_score(g.y_passed_screen, g.p), 3) for p, g in te[te.eval_ok == 1].groupby('company_role')}
print('\nTest profiles, within-profile AUC')
print(' old           :', test_auc(base))
print(' old + JD-fit  :', test_auc(base + fit_cols))
