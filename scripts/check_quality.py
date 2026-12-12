"""Does POR quality / project depth separate passed-screen from not, INSIDE each profile?

Usage: python3 check_quality.py <model_data_dir> <quality.csv>
1. Within-profile AUC of each new feature (0.5 = no signal) on TRAIN eval_ok profiles: all, by selection
   process, by role family.  Compared with the old count features (n_por_lead, n_projects ...).
2. Grouped 5-fold CV over train companies (profile-demeaned logistic model):
   base vs base+POR vs base+project vs base+both, mean within-profile AUC, overall and per family.
3. Test companies (untouched): base vs base+both.
"""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold

md, qp = sys.argv[1:3]
Q = pd.read_csv(qp)
POR = ['por_best_level', 'n_por_l3plus', 'n_por_l4', 'por_best_score', 'por_top2_score', 'best_por_scope_l3',
       'has_inst_lead_por', 'por_max_team', 'por_log_reach', 'por_has_money', 'por_best_tenure', 'por_lead_months',
       'por_quant_share', 'has_por_progression', 'n_por_roles']
PROJ = ['proj_best_depth', 'proj_top2_depth', 'n_deep_projects', 'n_thin_projects', 'proj_thin_share',
        'proj_quant_share', 'has_deployed_project', 'has_project_users', 'proj_log_users',
        'has_project_data_scale', 'has_project_award', 'proj_avg_words']
OLD = ['n_por', 'n_por_lead', 'lead_por_share', 'n_projects', 'n_proj_bullets', 'pct_bullets_number']

def load(n):
    d = pd.read_csv(f'{md}/{n}.csv', low_memory=False)
    d = d.drop(columns=[c for c in POR + PROJ if c in d.columns]).merge(Q, on='resume_id', how='left')
    d['neg_best_intern_tier'] = -d.best_intern_tier.fillna(5)
    d['sel'] = d.selection_process
    return d
tr, te = load('train'), load('test')
ev = tr[tr.eval_ok == 1]

def within(d, col):
    out = []
    for _, g in d.groupby('company_role'):
        x = g[col]
        if x.nunique() > 1 and g.y_passed_screen.nunique() == 2:
            out.append(roc_auc_score(g.y_passed_screen, x.fillna(x.median())))
    return (np.mean(out) if out else np.nan), (np.mean(np.array(out) > 0.5) if out else np.nan), len(out)

rows = []
for c in OLD + POR + PROJ:
    a, s, n = within(ev, c)
    r = {'feature': c, 'set': 'old' if c in OLD else ('POR' if c in POR else 'project'),
         'AUC_all': round(a, 3), '>0.5': f'{s:.0%}', 'n': n}
    for sel in ['resume_only', 'resume+test']:
        r[f'AUC_{sel}'] = round(within(ev[ev.sel == sel], c)[0], 3)
    rows.append(r)
T = pd.DataFrame(rows)
print('Within-profile AUC, TRAIN eval_ok profiles (resume_only profiles: %d, resume+test: %d)'
      % (ev[ev.sel == 'resume_only'].company_role.nunique(), ev[ev.sel == 'resume+test'].company_role.nunique()))
print(T.sort_values(['set', 'AUC_all'], ascending=[True, False]).to_string(index=False))

fams = sorted(ev.role_family.unique())
key = ['n_por_lead', 'por_best_level', 'por_best_score', 'has_inst_lead_por', 'por_log_reach', 'por_lead_months',
       'n_projects', 'proj_best_depth', 'proj_top2_depth', 'n_deep_projects', 'proj_quant_share',
       'has_deployed_project', 'proj_thin_share']
F = pd.DataFrame({f: [round(within(ev[ev.role_family == f], c)[0], 3) for c in key] for f in fams}, index=key)
F.columns = [f[:12] for f in fams]
print('\nWithin-profile AUC by role family (TRAIN eval_ok)')
print(F.to_string())

base = ['cgpa', 'class_xii_pct', 'n_internships', 'n_projects', 'n_por_lead', 'n_awards', 'pct_bullets_number',
        'role_skill_match', 'neg_best_intern_tier', 'n_tier1_interns', 'has_cp', 'n_publications', 'is_pg',
        'ev_leadership', 'ev_tech', 'ev_data', 'ev_business']
POR_M = ['por_best_score', 'por_top2_score', 'has_inst_lead_por', 'por_log_reach', 'por_max_team', 'por_lead_months',
         'por_quant_share']
PROJ_M = ['proj_top2_depth', 'n_deep_projects', 'proj_quant_share', 'has_deployed_project', 'proj_thin_share',
          'proj_avg_words']

def demean(d, cols, med):
    X = d[cols].astype(float).fillna(med)
    return X - X.groupby(d.company_role.values).transform('mean')

def fit(d, cols):
    med = d[cols].astype(float).median()
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))
    m.fit(demean(d, cols, med), d.y_passed_screen, logisticregression__sample_weight=d.sample_weight)
    return m, med

def per_profile(d, p):
    s = d.assign(p=p)
    s = s[s.eval_ok == 1]
    return {k: roc_auc_score(g.y_passed_screen, g.p) for k, g in s.groupby('company_role') if g.y_passed_screen.nunique() == 2}

def cv(cols):
    res = {}
    for a, b in GroupKFold(5).split(tr, tr.y_passed_screen, tr.company_no):
        m, med = fit(tr.iloc[a], cols)
        res.update(per_profile(tr.iloc[b], m.predict_proba(demean(tr.iloc[b], cols, med))[:, 1]))
    return pd.Series(res)

sets = {'base': base, '+POR': base + POR_M, '+project': base + PROJ_M, '+both': base + POR_M + PROJ_M}
R = pd.DataFrame({k: cv(v) for k, v in sets.items()})
prof = tr.drop_duplicates('company_role').set_index('company_role')
R['family'] = prof.role_family.reindex(R.index).values
R['sel'] = prof.sel.reindex(R.index).values
print('\nGrouped 5-fold CV over TRAIN companies, mean within-profile AUC (eval_ok profiles)')
print(' overall   ', R[list(sets)].mean().round(3).to_dict(), ' n =', len(R))
print(R.groupby('sel')[list(sets)].mean().round(3).assign(n=R.groupby('sel').size()).to_string())
print(R.groupby('family')[list(sets)].mean().round(3).assign(n=R.groupby('family').size()).to_string())

# coefficients of the +both model (standardised) to see the direction
m, med = fit(tr, base + POR_M + PROJ_M)
co = pd.Series(m[-1].coef_[0], index=base + POR_M + PROJ_M).round(3)
print('\nStandardised coefficients, +both model on all TRAIN')
print(co.sort_values().to_string())

print('\nTEST companies (untouched), within-profile AUC')
TT = {}
for k in ['base', '+both']:
    m, med = fit(tr, sets[k])
    TT[k] = per_profile(te, m.predict_proba(demean(te, sets[k], med))[:, 1])
TT = pd.DataFrame(TT).round(3)
print(TT.to_string()); print(' mean', TT.mean().round(3).to_dict())
