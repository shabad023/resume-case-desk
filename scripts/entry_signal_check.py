"""MEASURE FIRST (SECTION-BY-SECTION REVIEW v2, 13 Dec 2026): which entry-level signals tell shortlisted from not-shortlisted
applicants of the SAME profile, and do they add anything beyond the model's score?
  auc        within-profile AUC on TRAIN (profiles with >= 5 shortlisted and >= 5 not), pooled over pairs; 95% CI by
             bootstrapping companies (500x). 'holds' = CI above 0.5 (or below, for a signal that should be low).
  beyond     the same signal against the model's residual (y minus the model's within-profile probability):
             within-profile correlation x100, CI by company bootstrap. > 0 = the review would add information the score lacks.
Usage: python3 -I entry_signal_check.py <models> <entries_pool.parquet> <model_data> <out_dir>"""
import sys, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
models, ep, md, out = sys.argv[1:5]
P = pd.read_parquet(f'{models}/pools.parquet')
split = pd.concat([pd.read_csv(f'{md}/{s}.csv', usecols=['resume_id', 'company_no', 'split']) for s in ('train', 'test')])
P = P.merge(split, on=['resume_id', 'company_no'], how='left')
P = P[P.split == 'train'].copy()
M = json.load(open(f'{models}/final_models.json'))
# model logit (pool-mean shift is constant inside a profile, so it is left out)
P['logit'] = np.nan
for g, m in M['models'].items():
    k = P.group == g
    X = P.loc[k, m['features']].astype(float).fillna(pd.Series(m['median']))
    Z = (X - pd.Series(m['scale_mean'])) / pd.Series(m['scale_sd'])
    P.loc[k, 'logit'] = (Z * pd.Series(m['coef'])).sum(1)
# within-profile model probability: y ~ logit + profile intercepts (one fit per group)
P['p_model'] = np.nan
for g in P.group.unique():
    d = P[P.group == g]
    X = pd.get_dummies(d.company_role).astype(float); X['logit'] = d.logit
    lr = LogisticRegression(C=1e4, max_iter=3000).fit(X, d.y_passed_screen)
    P.loc[d.index, 'p_model'] = lr.predict_proba(X)[:, 1]
P['resid'] = P.y_passed_screen - P.p_model

E = pd.read_parquet(ep)
E = E[E.resume_id.isin(P.resume_id)]
E = E.merge(P[['resume_id', 'role_family', 'group', 'y_passed_screen']], on='resume_id')
work = E.kind.isin(['internship', 'research_project', 'project'])
# weak cut: 25th percentile of the fit of passed students' work entries, per family (train)
cut = E[work & (E.y_passed_screen == 1)].groupby('role_family').fit.quantile(0.25)
E['weak'] = (E.fit < E.role_family.map(cut)).astype(int)
E['tech_heavy'] = ((E.s_tech >= 0.67) & work).astype(int)
g = E.groupby('resume_id')
def best(mask, col='fit'):
    return E[mask].groupby('resume_id')[col].max()
S = pd.DataFrame(index=P.resume_id.values)
S['best_intern_fit'] = best(E.kind.isin(['internship', 'research_project']))
S['best_project_fit'] = best(E.kind == 'project')
S['best_por_fit'] = best(E.section == 'por')
S['best_work_fit'] = best(work)
S['best_intern_core'] = best(E.kind.isin(['internship', 'research_project']), 'core')
S['best_project_core'] = best(E.kind == 'project', 'core')
S['mean_work_fit'] = E[work].groupby('resume_id').fit.mean()
S['n_weak_work'] = E[work].groupby('resume_id').weak.sum()
S['share_weak_work'] = E[work].groupby('resume_id').weak.mean()
S['share_tech_heavy_work'] = E[work].groupby('resume_id').tech_heavy.mean()
S['n_work'] = E[work].groupby('resume_id').size()
# ordering: first entry of the internship / project section vs that section's best (<= 0; 0 = best entry listed first)
for sec in ('internship', 'project'):
    d = E[E.section == sec].sort_values(['resume_id', 'i'])
    f = d.groupby('resume_id').fit
    k = d.groupby('resume_id').size() >= 2
    S[f'{sec}_first_minus_best'] = (f.first() - f.max())[k]
S['por_best_level'] = best(E.section == 'por', 'por_level')
S['por_best_scope_lead'] = E[(E.section == 'por') & (E.por_level >= 3)].groupby('resume_id').por_scope.max()
S['por_best_score'] = best(E.section == 'por', 'por_por_score')
S['por_any_scale'] = best(E.section == 'por', 'por_scale')
S['proj_best_depth'] = best(E.kind.isin(['project', 'research_project']), 'proj_depth')
S['proj_share_thin'] = E[E.kind.isin(['project', 'research_project'])].groupby('resume_id').proj_thin.mean()
S['share_entries_with_number'] = E[work | (E.section == 'por')].groupby('resume_id').has_number.mean()
S['best_tier_neg'] = -E[E.kind.isin(['internship', 'research_project'])].groupby('resume_id').tier.min()
S = S.reset_index().rename(columns={'index': 'resume_id'})
# absent = lowest value (no internship -> no internship fit); orderings / shares stay missing (not applicable)
fill0 = ['best_intern_core', 'best_project_core', 'best_intern_fit', 'best_project_fit', 'best_por_fit', 'best_work_fit', 'n_weak_work', 'n_work', 'por_any_scale',
         'proj_best_depth']
S[fill0] = S[fill0].fillna(0)
S['por_best_level'] = S.por_best_level.fillna(0); S['por_best_score'] = S.por_best_score.fillna(0)
S['por_best_scope_lead'] = S.por_best_scope_lead.fillna(-1); S['best_tier_neg'] = S.best_tier_neg.fillna(-5)
D = P[['resume_id', 'company_role', 'role_family', 'group', 'selection_process', 'y_passed_screen', 'resid']].merge(S, on='resume_id')
SIG = [c for c in S.columns if c != 'resume_id']

def stats(d, c):
    d = d[d[c].notna()]
    per = []
    for comp, x in d.groupby('company_role'):
        pos, neg = x[x.y_passed_screen == 1][c].to_numpy(), x[x.y_passed_screen == 0][c].to_numpy()
        if len(pos) < 5 or len(neg) < 5: continue
        r = pd.Series(np.r_[pos, neg]).rank().to_numpy()
        U = r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
        z = (x[c] - x[c].mean()) / (x[c].std() or 1)
        per.append((U, len(pos) * len(neg), float((z.fillna(0) * (x.resid - x.resid.mean())).sum()), len(x)))
    if len(per) < 3: return None
    A = np.array(per)
    auc = A[:, 0].sum() / A[:, 1].sum(); bey = 100 * A[:, 2].sum() / A[:, 3].sum()
    rng = np.random.default_rng(0); bs = []
    for _ in range(500):
        ix = rng.integers(0, len(A), len(A)); B = A[ix]
        bs.append((B[:, 0].sum() / B[:, 1].sum(), 100 * B[:, 2].sum() / B[:, 3].sum()))
    bs = np.array(bs)
    lo, hi = np.percentile(bs[:, 0], [2.5, 97.5]); blo, bhi = np.percentile(bs[:, 1], [2.5, 97.5])
    return dict(profiles=len(A), auc=auc, auc_lo=lo, auc_hi=hi, beyond=bey, beyond_lo=blo, beyond_hi=bhi,
                verdict='HOLDS' if lo > 0.5 else ('REVERSED' if hi < 0.5 else 'unclear'),
                adds='adds' if blo > 0 else ('less' if bhi < 0 else '-'))

rows = []
D['screen'] = D.selection_process.replace({'unknown': 'resume+test', 'test_only': 'resume+test'})
cuts = [('group', g, D.group == g) for g in ('business', 'tech')] + \
       [('group|screen', f'{g}|{s}', (D.group == g) & (D.screen == s)) for g in ('business', 'tech') for s in ('resume_only', 'resume+test')] + \
       [('family', f, D.role_family == f) for f in sorted(D.role_family.unique())]
for lvl, name, k in cuts:
    for c in SIG:
        r = stats(D[k], c)
        if r: rows.append(dict(level=lvl, cut=name, signal=c, **r))
R = pd.DataFrame(rows)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
print('weak cut (p25 of passed students\' work-entry fit) by family:', cut.round(3).to_dict())
for lvl in ('group', 'group|screen', 'family'):
    print(f'\n===== {lvl} =====')
    print(R[R.level == lvl].drop(columns='level').round(3).to_string(index=False))
R.round(4).to_csv(f'{out}/entry_signal_check.csv', index=False)
json.dump({'weak_cut': cut.round(4).to_dict()}, open(f'{out}/entry_signal_meta.json', 'w'))
