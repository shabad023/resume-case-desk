"""JD-fit features for one role family (now: Data/Analytics/AI).

Usage: python3 -I jd_fit.py <work_dir> <model_data_dir> <family> <jd_weights.csv>
Writes jdfit_<family-slug>.csv with one row per resume of that family.

Features (all computed per resume against the JD weights of the profile it applied to)
  jd_fit            sum_a w_a * D_a, where D_a = strength of the best two entries showing ability a
                    ((best + 0.5*second)/1.5 of type_weight*evidence). Volume does not help, quality does.
  jd_fit_top3       same but only over the JD's three heaviest abilities
  best_intern_fit   best JD fit of a single internship / research project (0 if none)
  best_project_fit  best JD fit of a single project
  top2_project_fit  mean fit of the two best projects
  best_por_fit      best JD fit of a single POR
  n_fit_entries     internships + projects whose fit is in the top quarter of the family (cut learned on TRAIN)
  share_fit_entries n_fit_entries / (internships + projects)
  jd_tool_cov_used  share of JD tools that appear inside internship/project bullets
  jd_tool_cov_any   share of JD tools anywhere on the resume (skills list included)
  jd_tools_listed_only  JD tools listed on the resume but never used in an entry
  ev_<ability>      family-agnostic ability evidence (D_a), kept for every resume
"""
import os, sys, re, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from abilities import ABILITIES

work, md, family, wpath = sys.argv[1:5]
slug = re.sub(r'[^a-z]+', '_', family.lower()).strip('_')

E = pd.read_parquet(f'{work}/entry_abilities.parquet')
R = pd.read_parquet(f'{work}/resume_abilities.parquet').set_index('resume_id')
W = pd.read_csv(wpath).set_index('company_no')
tr = pd.read_csv(f'{md}/train.csv', usecols=['resume_id', 'company_no', 'role_family'])
te = pd.read_csv(f'{md}/test.csv', usecols=['resume_id', 'company_no', 'role_family'])
tr['split'], te['split'] = 'train', 'test'
rows = pd.concat([tr, te])
rows = rows[rows.role_family == family]
missing = set(rows.company_no) - set(W.index)
assert not missing, f'no JD weights for companies {missing}'

# --- depth evidence per resume and ability (family-agnostic) ---
S = E[['resume_id']].copy()
for a in ABILITIES:
    S[a] = E['type_w'] * E[f's_{a}']
def top2(x):
    v = np.sort(x.values)[::-1]
    return (v[0] + 0.5 * (v[1] if len(v) > 1 else 0)) / 1.5
D = S[S.resume_id.isin(rows.resume_id)].groupby('resume_id')[ABILITIES].agg(top2)
D.columns = [f'ev_{a}' for a in ABILITIES]

ent = E[E.resume_id.isin(rows.resume_id)].merge(rows[['resume_id', 'company_no', 'split']], on='resume_id')
w = W.loc[ent.company_no, [f'w_{a}' for a in ABILITIES]].values
ent['fit'] = (w * ent[[f's_{a}' for a in ABILITIES]].values).sum(1)
work_entries = ent.kind.isin(['internship', 'research_project', 'project'])
cut = ent.loc[work_entries & (ent.split == 'train'), 'fit'].quantile(0.75)

out = rows[['resume_id', 'company_no']].set_index('resume_id').join(D)
for c in D.columns:
    out[c] = out[c].fillna(0)
Wr = W.loc[out.company_no, [f'w_{a}' for a in ABILITIES]].values
Dv = out[[f'ev_{a}' for a in ABILITIES]].values
out['jd_fit'] = (Wr * Dv).sum(1)
top3 = np.argsort(-Wr, axis=1)[:, :3]
m = np.zeros_like(Wr); np.put_along_axis(m, top3, 1, axis=1)
out['jd_fit_top3'] = (Wr * m * Dv).sum(1) / (Wr * m).sum(1)

g = ent.groupby('resume_id')
def best(mask, k=1):
    s = ent[mask].groupby('resume_id').fit
    return s.max() if k == 1 else s.apply(lambda x: np.sort(x.values)[::-1][:2].mean())
out['best_intern_fit'] = best(ent.kind.isin(['internship', 'research_project']))
out['best_project_fit'] = best(ent.kind == 'project')
out['top2_project_fit'] = best(ent.kind == 'project', 2)
out['best_por_fit'] = best(ent.section == 'por')
nfit = ent[work_entries & (ent.fit >= cut)].groupby('resume_id').size()
nwork = ent[work_entries].groupby('resume_id').size()
out['n_fit_entries'] = nfit
out['share_fit_entries'] = (nfit / nwork)
for c in ['best_intern_fit', 'best_project_fit', 'top2_project_fit', 'best_por_fit', 'n_fit_entries', 'share_fit_entries']:
    out[c] = out[c].fillna(0)

# --- tools ---
jt = W.jd_tools.fillna('').str.split(';').apply(lambda x: {t for t in x if t})
Rt = R.reindex(out.index)
def cov(row_tools, jd):
    return len(row_tools & jd) / len(jd) if jd else np.nan
any_t = Rt.tools_any.fillna('').str.split(';').apply(lambda x: {t for t in x if t})
used_t = Rt.tools_used.fillna('').str.split(';').apply(lambda x: {t for t in x if t})
J = jt.loc[out.company_no].values
out['jd_tool_cov_used'] = [cov(u, j) for u, j in zip(used_t, J)]
out['jd_tool_cov_any'] = [cov(a, j) for a, j in zip(any_t, J)]
out['jd_tools_listed_only'] = [len((a - u) & j) for a, u, j in zip(any_t, used_t, J)]
out['jd_source'] = W.loc[out.company_no, 'jd_source'].values

out = out.drop(columns=['company_no']).reset_index()
out.to_csv(f'{work}/jdfit_{slug}.csv', index=False)
json.dump({'fit_cut_top_quarter': float(cut)}, open(f'{work}/jdfit_{slug}_meta.json', 'w'))
print(out.shape, 'cut', round(cut, 3))
print(out.describe().round(3).T)
