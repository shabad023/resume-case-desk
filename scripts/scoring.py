"""Shared scoring pieces for score_resume.py and advise.py (12 Dec 2026). Same maths as before the split.

Original scorer notes:

Known company (in the placement data):
  python3 -I score_resume.py <models_dir> resume.txt --company "<company name>"           (name, or company number)
New company:
  python3 -I score_resume.py <models_dir> resume.txt --family "Consulting/Strategy/Business" --jd jd.txt --selection resume_only
Options: --tier "Some Startup=2" (repeatable) to set the tier of an internship organisation the table does not know;
         --lookup to look up unknown internship organisations on the web (Claude API, needs ANTHROPIC_API_KEY;
         answers are cached in models/org_tiers_web.csv); --json to print the full result as JSON.
<models_dir> holds final_models.json, pools.parquet, org_tiers.csv and jd_weights_<family>.csv (+ the scripts folder
next to it for featurize.py).

Output: the model's rank of the resume against the applicant pool (percentile), an estimated shortlist chance
(pool shortlist rate x the calibration lift at that percentile - interpolated between band midpoints - from out-of-fold predictions), and the features that
push the score up or down most compared with the pool.
"""
import sys, os, json, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from featurize import featurize, weights_from_jd_text
from lookup_tiers import load_tiers, lookup_many
from resume_features import _pe
from build_org_tiers import org_key, known
from abilities import ABILITIES

FAM = {'Data/Analytics/AI': 'data', 'Consulting/Strategy/Business': 'consulting', 'SDE': 'sde', 'Core/Hardware': 'core',
       'Finance/Risk': 'finance', 'Quant/Trading': 'quant', 'Product': 'product'}
LABEL = {'cgpa': 'CGPA', 'class_xii_pct': 'Class XII %', 'n_internships': 'number of internships', 'n_projects': 'number of projects',
         'n_por_lead': 'number of lead PORs', 'n_awards': 'number of awards', 'pct_bullets_number': 'share of bullets with numbers',
         'neg_best_intern_tier': 'best internship tier', 'n_tier1_interns': 'top-tier internships', 'has_cp': 'competitive programming',
         'cf_rating0': 'Codeforces/CodeChef rating', 'n_publications': 'publications', 'is_pg': 'PG programme',
         'ev_leadership': 'leadership evidence', 'ev_tech': 'technical evidence', 'ev_data': 'data/analytics evidence',
         'ev_business': 'business evidence', 'ev_problem_solving': 'problem-solving / CP evidence', 'ev_product': 'product evidence',
         'jd_fit': 'fit of your experience to the JD', 'jd_fit_top3': "fit to the JD's top 3 abilities",
         'best_intern_fit': 'JD fit of your best internship', 'top2_project_fit': 'JD fit of your two best projects',
         'por_top2_score_x_ro': 'strength of your top two PORs', 'por_best_score_x_ro': 'strength of your best POR',
         'has_inst_lead_por_x_ro': 'institute-level lead POR', 'por_log_reach_x_ro': 'people reached in PORs',
         'por_quant_share_x_ro': 'PORs with numbers', 'has_olympiad': 'olympiad / KVPY / NTSE', 'has_jee_rank': 'JEE rank listed',
         'ev_core_x_core': 'core-engineering evidence', 'core_intern_x_core': 'core-engineering internship',
         'core_proj_top2_x_core': 'core-engineering projects', 'n_core_entries_x_core': 'number of core-engineering entries',
         'te_dept': 'your department (past shortlist rate)', 'te_program': 'your programme (past shortlist rate)'}



def load_job(models, company=None, family=None, jd=None, selection='resume+test', tier_overrides=(), resume_text=None, lookup=False):
    """Everything about the job and its applicant pool. Returns a context dict used by score()."""
    M = json.load(open(f'{models}/final_models.json'))
    pools = pd.read_parquet(f'{models}/pools.parquet')
    lookup_note = ''
    if lookup and resume_text:
        heads = [e['header'] for e in _pe.parse(resume_text) if e['kind'] in ('internship', 'research_project')]
        try:
            got = lookup_many(models, heads)
            lookup_note = f'web lookup: {len(got)} organisation(s) tiered and cached' if got else ''
        except Exception as ex:
            lookup_note = f'web lookup failed ({ex}); unknown organisations keep the default tier'
    tiers = load_tiers(models)
    for t in tier_overrides:
        k, v = t.rsplit('=', 1); tiers[org_key('x | ' + k)] = int(v)
    profiles = pd.DataFrame(M['profiles'])
    if company:
        q = company.lower()
        hit = profiles[profiles.company_no.astype(str).str.lstrip('0') == q.lstrip('0')] if q.isdigit() else \
              profiles[profiles.company_role.str.lower().str.contains(q, regex=False)]
        if len(hit) != 1:
            sys.exit('Company not found or ambiguous; matches:\n' + '\n'.join(hit.company_role) if len(hit) else
                     'No company matches "%s". Use --family/--jd/--selection for a new company.' % company)
        prof = hit.iloc[0]
        family, selection, group, rate = prof.role_family, prof.selection_process, prof.group, prof.shortlist_rate
        W = pd.read_csv(f'{models}/jd_weights_{FAM[family]}.csv').set_index('company_no')
        w = W.loc[int(prof.company_no)].to_dict()
        pool = pools[pools.company_role == prof.company_role]
        target = prof.company_role
    else:
        if not (family and jd):
            sys.exit('Give --company, or --family and --jd for a new company.')
        group = 'business' if family in M['groups']['business'] else 'tech'
        W = pd.read_csv(f'{models}/jd_weights_{FAM[family]}.csv')
        prior = W[W.jd_source == 'jd'][[f'w_{x}' for x in ABILITIES]].mean().to_dict()
        w = weights_from_jd_text(open(jd, errors='ignore').read(), prior)
        selection = resolve_selection(M, family, selection)
        pool = pools[pools.role_family == family]
        if pool.empty:
            pool = pools[pools.group == group]
        pool = align_pool(pool, selection)
        rate = M['family_shortlist_rate'].get(family, float(np.mean(list(M['family_shortlist_rate'].values()))))
        target = f'new company ({family}, {selection})'
    m = M['models'][group]; cols = m['features']
    ctx = dict(M=M, models=models, family=family, selection=selection, group=group, rate=float(rate), target=target,
               w=w, tiers=tiers, pool=pool, m=m, cols=cols, med=pd.Series(m['median']), coef=pd.Series(m['coef']),
               lookup_note=lookup_note)
    ctx['pool_mean'] = pool[cols].astype(float).fillna(ctx['med']).mean()
    ctx['pool_logit'] = m['intercept'] + (_z(ctx, pool) * ctx['coef']).sum(axis=1)
    return ctx


POR_RAW = ['por_top2_score', 'por_best_score', 'has_inst_lead_por', 'por_log_reach', 'por_quant_share']
SELECTIONS = ('resume_only', 'resume+test')


def resolve_selection(M, family, selection):
    """A new / unspecified company: the selection the student gave, else the most common one among this family's
    known profiles (by applicants; 'unknown' ignored), else resume+test."""
    if selection in SELECTIONS:
        return selection
    P = pd.DataFrame(M['profiles'])
    P = P[(P.role_family == family) & P.selection_process.isin(SELECTIONS)]
    return P.groupby('selection_process').n.sum().idxmax() if len(P) else 'resume+test'


def align_pool(pool, selection):
    """Family pool for a new company: every past applicant is re-scored as if they had sat THIS screen, so the
    POR x resume-only features are on (resume_only) or off (resume+test) for everyone, the student included.
    Without this, resume-only applicants' POR scores counted for them but not for the student (or the reverse)."""
    if not all(c in pool.columns for c in POR_RAW):
        return pool
    pool = pool.copy(); ro = float(selection == 'resume_only')
    for c in POR_RAW:
        pool[f'{c}_x_ro'] = pool[c] * ro
    return pool


def _z(ctx, X):
    m = ctx['m']
    X = X[ctx['cols']].astype(float).fillna(ctx['med'])
    return (X - ctx['pool_mean'] - pd.Series(m['scale_mean'])) / pd.Series(m['scale_sd'])


def features(ctx, text, edits=None):
    f = featurize(text, ctx['family'], ctx['selection'], ctx['w'], ctx['tiers'], ctx['M']['dept_of_program'], edits)
    te = ctx['M']['te']
    f['te_dept'] = te['dept'].get(str(f['dept']), te['prior']); f['te_program'] = te['program'].get(str(f['program']), te['prior'])
    return f


def score(ctx, f):
    """Percentile in the pool, estimated shortlist chance and per-feature contributions for a feature dict."""
    cand = _z(ctx, pd.DataFrame([f]))
    logit = float(ctx['m']['intercept'] + (cand.iloc[0] * ctx['coef']).sum())
    pl = ctx['pool_logit']
    pct = float((pl < logit).mean() + 0.5 * (pl == logit).mean())
    cal = ctx['M']['calibration'][ctx['group']]
    edges = list(cal['bins']) + [1.0]
    mids = [(edges[i] + edges[i + 1]) / 2 for i in range(len(cal['lift']))]
    chance = float(min(0.95, ctx['rate'] * np.interp(pct, mids, cal['lift'])))   # lift interpolated between band midpoints
    return dict(logit=logit, pct=pct, chance=chance, contrib=(cand.iloc[0] * ctx['coef']).sort_values())
