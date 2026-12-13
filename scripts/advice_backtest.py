"""Does the advice hold up? Within-student test (13 Dec 2026).
Many students applied to several drives with DIFFERENT resume versions. For each advice lever, compare the same student's
versions: when a version had more of the lever, was it shortlisted more often than the company's usual rate?
  y_adj = shortlisted (0/1) - the company's shortlist rate;  both y_adj and the lever are de-meaned within each student
  (removes branch, school, ability - everything fixed about the person) and the slope is the lever's effect per 1 SD.
  95% CI by bootstrapping students. Business and tech groups separately (applications to that group's companies).
Usage: python3 -I advice_backtest.py <models> <out_dir>"""
import sys, json, numpy as np, pandas as pd
models, out = sys.argv[1:3]
P = pd.read_parquet(f'{models}/pools.parquet')
P['rate'] = P.groupby('company_role').y_passed_screen.transform('mean')
P['y_adj'] = P.y_passed_screen - P.rate
LEVERS = {   # advice -> resume-level feature(s) it changes
    'numbers in bullets': 'pct_bullets_number', 'more / better PORs (resume-only screens)': 'por_top2_score_x_ro',
    'lead POR count': 'n_por_lead', 'POR reach / numbers (resume-only)': 'por_quant_share_x_ro',
    'more projects': 'n_projects', 'more internships': 'n_internships', 'better internship tier': 'neg_best_intern_tier',
    'tier-1 internships': 'n_tier1_interns', 'awards / competitions': 'n_awards', 'CGPA (later semesters)': 'cgpa',
    'business evidence (wording)': 'ev_business', 'data evidence (wording)': 'ev_data', 'leadership evidence': 'ev_leadership',
    'tech evidence': 'ev_tech', 'product evidence': 'ev_product', 'problem-solving / CP evidence': 'ev_problem_solving',
    'CP rating': 'cf_rating0', 'core-engineering projects': 'core_proj_top2_x_core',
    'POR strength (raw, any screen)': 'por_top2_score', 'POR numbers (raw, any screen)': 'por_quant_share'}
# NOTE: *_x_ro levers are 0 at resume+test companies, so their within-student change partly reflects WHERE a student applied;
# the raw POR rows are the version-change test.
M = json.load(open(f'{models}/final_models.json'))
rng = np.random.default_rng(0); rows = []
for g in ('business', 'tech'):
    d = P[P.group == g]
    multi = d.groupby('student_id').resume_id.transform('size') >= 2
    d = d[multi].copy().reset_index(drop=True)
    coef = M['models'][g]['coef']
    for name, f in LEVERS.items():
        if f not in d.columns: continue
        x = d[f].astype(float)
        if x.isna().all(): continue
        x = x.fillna(x.median()); sd = x.std()
        if not sd > 0: continue
        dx = (x - x.groupby(d.student_id).transform('mean')) / sd
        dy = d.y_adj - d.y_adj.groupby(d.student_id).transform('mean')
        var = dx.abs() > 1e-9; dxa, dya = dx.to_numpy(), dy.to_numpy()
        studs = d.loc[var, 'student_id'].unique()
        if len(studs) < 30: continue
        def slope(ix):
            a, b = dxa[ix], dya[ix]; return (a * b).sum() / (a * a).sum()
        groups = {s: np.flatnonzero((d.student_id == s).to_numpy()) for s in studs}
        allix = np.concatenate(list(groups.values()))
        bs = [slope(np.concatenate([groups[s] for s in rng.choice(studs, len(studs))])) for _ in range(300)]
        est = slope(allix); lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append(dict(group=g, advice=name, feature=f, students_with_change=len(studs), effect_per_sd_pts=100 * est,
                         ci_lo=100 * lo, ci_hi=100 * hi, model_coef=coef.get(f, np.nan),
                         verdict='HOLDS' if lo > 0 else ('WRONG WAY' if hi < 0 else 'unclear')))
R = pd.DataFrame(rows)
R['agrees_with_model'] = np.sign(R.effect_per_sd_pts) == np.sign(R.model_coef)
pd.set_option('display.width', 250)
print('Effect on shortlisting (percentage points per 1 SD more of the lever, same student, vs company rate):')
print(R.round(2).to_string(index=False))
R.round(4).to_csv(f'{out}/advice_backtest.csv', index=False)
