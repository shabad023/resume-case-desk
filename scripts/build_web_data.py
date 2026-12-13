"""Build the data + Python files for the client-side student page (12 Dec 2026).

    python3 scripts/build_web_data.py models student_page_pro

Writes into <site>/data/ and <site>/py/ (the page runs the SAME scoring code in the browser with Pyodide):
- py/*.txt            the scorer's .py files, renamed .txt (Neocities free plan does not accept .py)
- data/final_models.json, org_tiers*.csv, jd_weights_<family>.csv   copied as they are
- data/pools_summary.json   per applicant pool only what the scorer needs: pool size, first company number, pool
                            feature means (pool_mean), 90th percentiles (q90) and the model score (logit) of every
                            past applicant. NO per-student rows: pools.parquet (CGPA, department, outcome of every
                            applicant) is not published.
- data/jd_terms.json        for each known company's JD, the words advise.py quotes per ability (terms(), n=6).
                            The JD texts themselves are not published.
- data/ui_meta.json         company list and family facts for the page.
Re-run after the models are refitted. web_check.py confirms the page code gives the same answers as advise.py.
"""
import sys, os, json, shutil
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scoring import load_job, FAM, _z
from advise import terms
from abilities import ABILITIES

PY_FILES = ['abilities.py', 'parse_entries.py', 'resume_features.py', 'build_org_tiers.py', 'lookup_tiers.py',
            'por_project_quality.py', 'featurize.py', 'scoring.py', 'portal_pdf.py', 'advise.py', 'score_resume.py', 'web_api.py']


def summary(ctx):
    pool = ctx['pool']
    return {'n': int(len(pool)),
            'company_no': int(pool.company_no.iloc[0]) if len(pool) else None,
            'pool_mean': {k: (None if pd.isna(v) else float(v)) for k, v in ctx['pool_mean'].items()},
            'q90': {k: (None if pd.isna(v) else float(v)) for k, v in pool[ctx['cols']].astype(float).quantile(0.9).items()},
            'logits': [float(x) for x in np.sort(ctx['pool_logit'].to_numpy(float))]}


def main(models, site):
    os.makedirs(f'{site}/data', exist_ok=True); os.makedirs(f'{site}/py', exist_ok=True)
    for f in PY_FILES:
        shutil.copy(os.path.join(HERE, f), f'{site}/py/{f[:-3]}.txt')
    for f in os.listdir(models):
        if f in ('final_models.json', 'org_tiers.csv', 'org_tiers_web.csv') or (f.startswith('jd_weights_') and f.endswith('.csv')):
            shutil.copy(f'{models}/{f}', f'{site}/data/{f}')
    # 13 Dec 2026 deploy audit: the public table keeps only org + tier (no resume counts or how the tier was derived).
    t = pd.read_csv(f'{site}/data/org_tiers.csv'); t[['org', 'tier']].to_csv(f'{site}/data/org_tiers.csv', index=False)
    M = json.load(open(f'{models}/final_models.json'))
    S = {}
    for p in M['profiles']:
        ctx = load_job(models, company=str(p['company_no']))
        S[p['company_role']] = summary(ctx)
    for fam in FAM:
        open('/tmp/_empty_jd.txt', 'w').close()
        for sel in ('resume_only', 'resume+test'):   # the family pool is re-aligned to the screen the student faces
            ctx = load_job(models, family=fam, jd='/tmp/_empty_jd.txt', selection=sel)
            S[f'family:{fam}|{sel}'] = summary(ctx)
    json.dump(S, open(f'{site}/data/pools_summary.json', 'w'), separators=(',', ':'))
    T = {}
    for fam, short in FAM.items():
        p = f'{models}/jd_weights_{short}_texts.json'
        if os.path.exists(p):
            T[short] = {k: {a: terms(v, a) for a in ABILITIES} for k, v in json.load(open(p)).items()}
    json.dump(T, open(f'{site}/data/jd_terms.json', 'w'), separators=(',', ':'))
    # ui meta: companies, family priors (mean JD weights of real JDs), family shortlist rates
    prior = {}
    for fam, short in FAM.items():
        W = pd.read_csv(f'{models}/jd_weights_{short}.csv')
        prior[fam] = {a: round(float(W[W.jd_source == 'jd'][f'w_{a}'].mean()), 4) for a in ABILITIES}
    meta = {'families': list(FAM), 'groups': M['groups'], 'family_prior': prior,
            'companies': [{k: p[k] for k in ('company_role', 'company_no', 'role_family', 'selection_process', 'n', 'shortlist_rate')}
                          for p in M['profiles']],
            'n_resumes': int(sum(v['n'] for k, v in S.items() if not k.startswith('family:'))),
            'created': M.get('created')}
    json.dump(meta, open(f'{site}/data/ui_meta.json', 'w'), indent=0)
    print('pools:', len(S), ' jd term sets:', sum(len(v) for v in T.values()), ' files in', site)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
