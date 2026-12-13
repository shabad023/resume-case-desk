"""data/entry_benchmarks.json for the 'Section by section' review (SECTION-BY-SECTION REVIEW v2, 13 Dec 2026).
Aggregates only (no student rows): for every company and every family|screen, quartiles of entry JD fit by kind
(internship incl. research projects / project / POR) and of POR strength, for entries of students who PASSED the screen,
and for all applicants. A group is written only with >= MIN entries from >= 5 different students.
Also copies the measured evidence (entry_signal_check.csv) that decides which tips the page may show and their tag.
Usage: python3 -I build_entry_benchmarks.py <models> <entries_pool.parquet> <entry_signal_check.csv> <out.json>"""
import sys, json, numpy as np, pandas as pd
models, ep, sigp, outp = sys.argv[1:5]
MIN = 15
P = pd.read_parquet(f'{models}/pools.parquet', columns=['resume_id', 'company_no', 'company_role', 'role_family', 'selection_process', 'group', 'y_passed_screen'])
E = pd.read_parquet(ep).merge(P[['resume_id', 'company_no', 'role_family', 'selection_process', 'group', 'y_passed_screen']], on=['resume_id', 'company_no'])
E['k'] = np.where(E.kind.isin(['internship', 'research_project']), 'internship',
         np.where(E.kind == 'project', 'project', np.where(E.section == 'por', 'por', 'other')))
E = E[E.k != 'other']
E['screen'] = E.selection_process.replace({'unknown': 'resume+test', 'test_only': 'resume+test'})

def q(x):
    x = x.dropna()
    return [round(float(v), 4) for v in np.percentile(x, [25, 50, 75])] if len(x) else None

def block(d):
    out = {}
    for k, x in d.groupby('k'):
        p = x[x.y_passed_screen == 1]
        if len(p) < MIN or p.resume_id.nunique() < 5:
            continue
        b = {'n_passed_entries': int(len(p)), 'n_passed_students': int(p.resume_id.nunique()),
             'fit_passed': q(p.fit), 'fit_all': q(x.fit), 'core_passed': q(p.core), 'core_all': q(x.core)}
        if k == 'por':
            b['por_score_passed'] = q(p.por_por_score); b['por_score_all'] = q(x.por_por_score)
            b['best_por_score_passed'] = q(p.groupby('resume_id').por_por_score.max())
            b['best_por_score_all'] = q(x.groupby('resume_id').por_por_score.max())
            b['passed_best_level_3plus'] = round(float((p.groupby('resume_id').por_level.max() >= 3).mean()), 3)
            b['all_best_level_3plus'] = round(float((x.groupby('resume_id').por_level.max() >= 3).mean()), 3)
        if k == 'project':
            b['depth_passed'] = q(p.proj_depth); b['thin_share_passed'] = round(float(p.proj_thin.mean()), 3)
            b['thin_share_all'] = round(float(x.proj_thin.mean()), 3)
        if k == 'internship':
            # best internship tier per student over ALL students of the group (no internship = 5), passed vs all
            best = d[d.k == 'internship'].groupby('resume_id').tier.min().reindex(d.resume_id.unique()).fillna(5)
            ys = d.groupby('resume_id').y_passed_screen.first().reindex(best.index)
            b['passed_tier12'] = round(float((best[ys == 1] <= 2).mean()), 3)
            b['all_tier12'] = round(float((best <= 2).mean()), 3)
            b['passed_no_internship'] = round(float((best[ys == 1] == 5).mean()), 3)
            b['all_no_internship'] = round(float((best == 5).mean()), 3)
        out[k] = b
    return out

J = {'created': '2026-12-13 (SECTION-BY-SECTION REVIEW v2)', 'min_entries': MIN, 'companies': {}, 'families': {}, 'family_any': {}}
for cno, d in E.groupby('company_no'):
    b = block(d)
    if b: J['companies'][str(int(cno))] = b
for (f, s), d in E.groupby(['role_family', 'screen']):
    b = block(d)
    if b: J['families'][f'{f}|{s}'] = b
for f, d in E.groupby('role_family'):
    J['family_any'][f] = block(d)
# measured evidence (train, within-profile) -> which tips may show, and their confidence tag
R = pd.read_csv(sigp)
ev = {}
for r in R.itertuples():
    ev.setdefault(r.cut, {})[r.signal] = {'auc': r.auc, 'lo': r.auc_lo, 'hi': r.auc_hi, 'profiles': int(r.profiles),
                                          'verdict': r.verdict, 'adds': r.adds}
J['evidence'] = ev
J['family_profiles'] = {f: int(R[(R.level == 'family') & (R.cut == f)].profiles.max()) for f in R[R.level == 'family'].cut.unique()}
json.dump(J, open(outp, 'w'), separators=(',', ':'))
print('companies', len(J['companies']), '| family|screen', list(J['families']), '| bytes', len(json.dumps(J)))
