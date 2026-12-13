"""Final screening models (12 Dec 2026): business-type and tech/quant/core, on features a NEW resume can also get.

Usage: python3 -I final_models.py <model_data_dir> <entries.parquet> <raw_features.parquet> <org_tiers.csv> <index.csv> <out_dir>
  raw_features.parquet = resume_features.py on every resume (run_extract), org_tiers.csv = build_org_tiers.py.

1. Rebuilds the model features from code that also runs on a new resume: raw fields from resume_features.py (replacing
   the lost features.csv builder), internship tiers from the rebuilt org table, department from the 'Program:' line.
   ev_*, JD-fit and POR columns come from train/test (same code as featurize.py; checked there).
   role_skill_match is dropped (its definition was lost; coefficient ~0).
2. APM profile 141 (141) is dropped: its interview shortlist came from a deck submission, not the resume.
3. Evaluates the S6 setup on these features (5 x shuffled company-grouped CV + test) next to the pooled base model.
4. Fits the final models on TRAIN + TEST and writes final_models.json (+ pools.parquet with every applicant's features).
"""
import sys, json, re, warnings
warnings.filterwarnings('ignore', category=Warning, module='pandas')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from build_org_tiers import resume_tiers
from featurize import core_evidence, CORE_COLS

md, ep, rawp, tierp, idxp, out = sys.argv[1:7]
BUS = ['Consulting/Strategy/Business', 'Data/Analytics/AI', 'Product', 'Finance/Risk']
DROP_PROFILES = {141: 'APM profile 141 - shortlist from a deck submission, not the resume',
                 393: 'profile 393 - interview list after a deck submission, not the resume (Shabad, 13 Dec)'}
RAW = ['cgpa', 'class_xii_pct', 'n_internships', 'n_projects', 'n_por_lead', 'n_awards', 'pct_bullets_number', 'has_cp',
       'cf_max_rating', 'n_publications', 'is_pg', 'has_olympiad', 'has_jee_rank', 'program', 'program_full']
POR = ['por_top2_score', 'por_best_score', 'has_inst_lead_por', 'por_log_reach', 'por_quant_share']
FEATURES = {
    'business': ['cgpa', 'class_xii_pct', 'n_internships', 'n_projects', 'n_por_lead', 'n_awards', 'pct_bullets_number',
                 'neg_best_intern_tier', 'n_tier1_interns', 'has_cp', 'n_publications', 'is_pg',
                 'ev_leadership', 'ev_tech', 'ev_data', 'ev_business',
                 'jd_fit', 'jd_fit_top3', 'best_intern_fit', 'top2_project_fit'] + [f'{c}_x_ro' for c in POR] +
                ['te_dept', 'te_program'],
    'tech': ['cgpa', 'class_xii_pct', 'n_awards', 'has_cp', 'cf_rating0', 'neg_best_intern_tier', 'n_tier1_interns',
             'ev_problem_solving', 'has_olympiad', 'is_pg', 'ev_data', 'ev_business', 'ev_product'] +   # has_jee_rank dropped 13 Dec (JEE ranks no longer allowed on resumes)
            [f'{c}_x_core' for c in CORE_COLS] + ['te_dept', 'te_program'],
}
BASE_POOLED = ['cgpa', 'class_xii_pct', 'n_internships', 'n_projects', 'n_por_lead', 'n_awards', 'pct_bullets_number',
               'neg_best_intern_tier', 'n_tier1_interns', 'has_cp', 'n_publications', 'is_pg',
               'ev_leadership', 'ev_tech', 'ev_data', 'ev_business']

# ---------- assemble ----------
raw = pd.read_parquet(rawp).set_index('resume_id')
tiers = pd.read_csv(tierp).set_index('org').tier.to_dict()
idx = pd.read_csv(idxp, low_memory=False, dtype={'dept_code': str})
DEPT = idx.groupby('program_full').dept_code.agg(lambda s: s.value_counts().index[0]).to_dict()
E = pd.read_parquet(ep)
T = E[E.kind.isin(['internship', 'research_project'])].groupby('resume_id').apply(
    lambda g: resume_tiers(list(zip(g.header, g.kind)), tiers), include_groups=False)
CORE = core_evidence(E)

def assemble(name):
    d = pd.read_csv(f'{md}/{name}.csv', low_memory=False)
    d = d[~d.company_no.isin(DROP_PROFILES)].copy()
    keep = ['resume_id', 'student_id', 'company_no', 'company_role', 'role_family', 'selection_process', 'y_passed_screen',
            'eval_ok', 'sample_weight'] + [f'ev_{a}' for a in ['leadership', 'tech', 'data', 'business', 'problem_solving', 'product']] + \
           ['jd_fit', 'jd_fit_top3', 'best_intern_fit', 'top2_project_fit'] + POR
    d = d[keep].join(raw[RAW], on='resume_id')
    tt = T.reindex(d.resume_id)
    d['best_intern_tier'] = [x[0] if isinstance(x, tuple) else 5 for x in tt]
    d['n_tier1_interns'] = [x[1] if isinstance(x, tuple) else 0 for x in tt]
    d['neg_best_intern_tier'] = -d.best_intern_tier
    d['cf_rating0'] = d.cf_max_rating.fillna(0)
    d['dept'] = d.program_full.map(DEPT).fillna('unknown')
    d['program'] = d.program.fillna('unknown')
    ro = (d.selection_process == 'resume_only').astype(float)
    for c in POR:
        d[f'{c}_x_ro'] = d[c] * ro
    d = d.join(CORE, on='resume_id')
    isc = (d.role_family == 'Core/Hardware').astype(float)
    for c in CORE_COLS:
        d[c] = d[c].fillna(0); d[f'{c}_x_core'] = d[c] * isc
    d['group'] = np.where(d.role_family.isin(BUS), 'business', 'tech')
    return d.reset_index(drop=True)
tr, te = assemble('train'), assemble('test')
print('rows', len(tr), len(te), '| profile 141 dropped:', DROP_PROFILES)

# ---------- model pieces (same as family_models.py) ----------
def te_tables(fit_d, m=50):
    prior = fit_d.y_passed_screen.mean()
    tabs = {}
    for col in ['dept', 'program']:
        g = fit_d.groupby(fit_d[col].astype(str)).y_passed_screen.agg(['sum', 'size'])
        tabs[col] = ((g['sum'] + m * prior) / (g['size'] + m)).to_dict()
    return tabs, prior

def apply_te(d, tabs, prior):
    d = d.copy()
    d['te_dept'] = d.dept.astype(str).map(tabs['dept']).fillna(prior)
    d['te_program'] = d.program.astype(str).map(tabs['program']).fillna(prior)
    return d

def demean(d, cols, med):
    X = d[cols].astype(float).fillna(med).fillna(0)
    return X - X.groupby(d.company_role.values).transform('mean')

def fit(d, cols):
    med = d[cols].astype(float).median()
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000))
    m.fit(demean(d, cols, med), d.y_passed_screen, logisticregression__sample_weight=d.sample_weight)
    return m, med

def predict(fit_d, pred_d, split):
    tabs, prior = te_tables(fit_d)
    fit_d, pred_d = apply_te(fit_d, tabs, prior), apply_te(pred_d, tabs, prior)
    p = pd.Series(np.nan, index=pred_d.index)
    if split:
        for g, cols in FEATURES.items():
            m, med = fit(fit_d[fit_d.group == g], cols)
            k = pred_d.group == g
            p[k] = m.predict_proba(demean(pred_d[k], cols, med))[:, 1]
    else:
        m, med = fit(fit_d, BASE_POOLED)
        p[:] = m.predict_proba(demean(pred_d, BASE_POOLED, med))[:, 1]
    return p

def per_profile(d, p):
    s = d.assign(p=p.values); s = s[s.eval_ok == 1]
    return {k: roc_auc_score(g.y_passed_screen, g.p) for k, g in s.groupby('company_role') if g.y_passed_screen.nunique() == 2}

lines = []
def say(s=''):
    print(s); lines.append(str(s))

say('Final models on rebuilt (deployable) features – 13 Dec 2026 (Product = one general family). APM profile 141 and profile 393 dropped (deck-based shortlists).')
oof = pd.Series(0.0, index=tr.index); cnt = pd.Series(0, index=tr.index)
res = {}
for name, split in [('pooled base (no te)', None), ('two models S6', True)]:
    acc = {}
    for sd in [1, 2, 3, 4, 5]:
        for a, b in GroupKFold(5, shuffle=True, random_state=sd).split(tr, tr.y_passed_screen, tr.company_no):
            if split is None:
                m, med = fit(tr.iloc[a], BASE_POOLED); p = pd.Series(m.predict_proba(demean(tr.iloc[b], BASE_POOLED, med))[:, 1], index=tr.index[b])
            else:
                p = predict(tr.iloc[a], tr.iloc[b], True)
                oof[b] += p.values; cnt[b] += 1
            for k, v in per_profile(tr.iloc[b], p).items():
                acc.setdefault(k, []).append(v)
    cvs = pd.Series({k: np.mean(v) for k, v in acc.items()})
    if split is None:
        m, med = fit(tr, BASE_POOLED); pt = pd.Series(m.predict_proba(demean(te, BASE_POOLED, med))[:, 1], index=te.index)
    else:
        pt = predict(tr, te, True)
    tst = pd.Series(per_profile(te, pt))
    res[name] = (cvs, tst)
fam = pd.concat([tr, te]).drop_duplicates('company_role').set_index('company_role').role_family
for name, (cvs, tst) in res.items():
    gb = lambda s: s.groupby(np.where(fam.reindex(s.index).isin(BUS), 'business', 'tech')).mean().round(3).to_dict()
    say(f'{name:22s} CV5 {cvs.mean():.3f} {gb(cvs)} (n={len(cvs)}) | TEST {tst.mean():.3f} {gb(tst)} (n={len(tst)})')
say('(earlier, on the old features with profile 141: pooled CV5 0.666 / test 0.711; S6 CV5 0.686 / test 0.734)')
say('(12 Dec refit with two APM profiles: S6 CV5 0.684 (business 0.662) / test 0.727 (business 0.659))')
say('(13 Dec, before the interview-notice profiles: S6 CV5 0.683 (business 0.660, tech 0.707) on 56 profiles / test 0.722 on 18)')
say('(13 Dec, before the real interview lists for the Selected-for-test profiles + JEE drop: S6 CV5 0.657 (business 0.655, tech 0.658) on 85 / test 0.719 on 19)')
pp = pd.concat([pd.DataFrame({'cv5': res['two models S6'][0], 'cv5_pooled': res['pooled base (no te)'][0]}),
                pd.DataFrame({'test': res['two models S6'][1], 'test_pooled': res['pooled base (no te)'][1]})], axis=1)
pp.index.name = 'company_role'; pp['role_family'] = fam.reindex(pp.index).values
pp.round(4).to_csv(f'{out}/final_models_profiles.csv')
say('per profile (mean within-profile AUC): final_models_profiles.csv; Product profiles:')
say(pp[pp.role_family == 'Product'].round(3).to_string())

# ---------- calibration from out-of-fold predictions: within-profile percentile -> lift over the profile's rate ----------
tr['oof'] = oof / cnt.replace(0, np.nan)
tr['pct'] = tr.groupby('company_role').oof.rank(pct=True)
rate = tr.groupby('company_role').y_passed_screen.transform('mean')
bins = [0, .2, .4, .6, .8, .9, 1.0001]
tr['bin'] = pd.cut(tr.pct, bins, right=False, labels=False)
CAL = {}
for g in ['business', 'tech']:
    s = tr[(tr.group == g) & (tr.eval_ok == 1)]
    w = s.sample_weight
    lift = s.groupby('bin').apply(lambda x: np.average(x.y_passed_screen, weights=x.sample_weight) /
                                  np.average(rate[x.index], weights=x.sample_weight), include_groups=False)
    CAL[g] = {'bins': bins[:-1], 'lift': [round(float(v), 3) for v in lift.values]}
    say(f'calibration {g}: percentile bins {bins[:-1]} -> shortlist rate x {CAL[g]["lift"]}')

# ---------- final fit on TRAIN + TEST ----------
alld = pd.concat([tr.drop(columns=['oof', 'pct', 'bin']), te], ignore_index=True)
tabs, prior = te_tables(alld)
alld = apply_te(alld, tabs, prior)
M = {'created': '2026-12-13 (real interview lists for the Selected-for-test profiles; has_jee_rank dropped)', 'groups': {'business': BUS, 'tech': [f for f in fam.unique() if f not in BUS]},
     'dropped_profiles': {str(k): v for k, v in DROP_PROFILES.items()},
     'te': {'dept': tabs['dept'], 'program': tabs['program'], 'prior': prior, 'm': 50},
     'dept_of_program': DEPT, 'calibration': CAL, 'models': {}}
for g, cols in FEATURES.items():
    d = alld[alld.group == g]
    m, med = fit(d, cols)
    sc, lr = m[0], m[-1]
    M['models'][g] = {'features': cols, 'median': {c: float(med[c]) if pd.notna(med[c]) else 0.0 for c in cols},
                      'scale_mean': dict(zip(cols, map(float, sc.mean_))), 'scale_sd': dict(zip(cols, map(float, sc.scale_))),
                      'coef': dict(zip(cols, map(float, lr.coef_[0]))), 'intercept': float(lr.intercept_[0]),
                      'n_rows': int(len(d)), 'n_profiles': int(d.company_role.nunique())}
    say(f'\n{g} model: {len(d)} resumes, {d.company_role.nunique()} profiles; standardised coefficients:')
    say(pd.Series(M['models'][g]['coef']).sort_values(ascending=False).round(3).to_string())
# profile info for scoring against a known company
P = alld.groupby('company_role').agg(company_no=('company_no', 'first'), role_family=('role_family', 'first'),
                                     selection_process=('selection_process', 'first'), group=('group', 'first'),
                                     n=('resume_id', 'size'), shortlist_rate=('y_passed_screen', 'mean'))
M['profiles'] = P.reset_index().to_dict(orient='records')
M['family_shortlist_rate'] = P.groupby('role_family').shortlist_rate.mean().round(4).to_dict()
json.dump(M, open(f'{out}/final_models.json', 'w'), indent=1)
pool_cols = sorted(set(sum(FEATURES.values(), [])) | {'resume_id', 'student_id', 'company_no', 'company_role', 'role_family', 'group',
                                                      'selection_process', 'y_passed_screen', 'dept', 'program'} | set(POR))
alld[pool_cols].to_parquet(f'{out}/pools.parquet', index=False)
open(f'{out}/final_models_out.txt', 'w').write('\n'.join(lines) + '\n')
