"""Check that the student page's Python (web_api.py) gives exactly the same answers as advise.py / score_resume.py.

    python3 scripts/web_check.py models <site>/data <resume_txt_dir> [n_resumes]

Needs pyarrow (the reference reads pools.parquet). Since 13 Dec it also compares the 'Section by section' review
(web_api.review -> entry_review.review); models/ and <site>/data must both hold entry_benchmarks.json. For every sampled resume and several jobs (its own company;
a new company of that family with no JD; a new company with a pasted JD, resume-only; a known company with a pasted
JD and no time left), the reference run uses the original load_job / jd_text / terms and real parquet, the web run
uses pools_summary.json + jd_terms.json + the pickle stand-in for parquet. The JSON outputs must be identical.
"""
import sys, os, json, random, glob
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scoring, advise, score_resume
REF = dict(load_job=scoring.load_job, jd_text=advise.jd_text, terms=advise.terms)
REAL_PQ = (pd.DataFrame.to_parquet, pd.read_parquet)
import web_api
WEB = dict(load_job=web_api.load_job_web, jd_text=web_api.jd_text_web, terms=web_api.terms_web)
FAM = scoring.FAM


def use(which):
    d = REF if which == 'ref' else WEB
    for mod in (scoring, advise, score_resume):
        mod.load_job = d['load_job']
    advise.jd_text, advise.terms = d['jd_text'], d['terms']
    if which == 'ref':
        pd.DataFrame.to_parquet, pd.read_parquet = REAL_PQ
    else:
        pd.DataFrame.to_parquet = lambda self, path, index=False, **k: self.to_pickle(path)
        pd.read_parquet = lambda path, **k: pd.read_pickle(path)


def run(which, models, rp, job, extra):
    use(which)
    sc = web_api._run(score_resume.main, [models, rp] + job)
    ad = web_api._run(advise.main, [models, rp] + job + extra)
    # 'Section by section' review v2 (13 Dec): same job context, desktop (parquet) vs browser (pools_summary / jd_terms)
    a = dict(zip(job[::2], job[1::2]))
    opts = {'company_no': int(a['--company'])} if '--company' in a else {'family': a['--family'], 'selection': a.get('--selection')}
    rv = web_api.review(open(rp, errors='ignore').read(), opts, models, a.get('--jd'))
    return json.dumps(sc, sort_keys=True), json.dumps(ad, sort_keys=True), json.dumps(rv, sort_keys=True, default=str)


def main(models, data, txt_dir, n=40):
    M = json.load(open(f'{models}/final_models.json'))
    prof = {int(p['company_no']): p for p in M['profiles']}
    texts = {fam: json.load(open(f'{models}/jd_weights_{s}_texts.json')) for fam, s in FAM.items()
             if os.path.exists(f'{models}/jd_weights_{s}_texts.json')}
    files = sorted(glob.glob(f'{txt_dir}/**/*.txt', recursive=True))
    random.seed(7)
    files = [f for f in files if int(os.path.basename(f).split('_')[1]) in prof]
    pick = random.sample(files, min(n, len(files)))
    os.makedirs('/tmp/wc', exist_ok=True)
    ok = bad = 0
    for f in pick:
        cno = int(os.path.basename(f).split('_')[1]); fam = prof[cno]['role_family']
        jdk = random.choice(list(texts[fam])); jp = '/tmp/wc/jd.txt'; open(jp, 'w').write(texts[fam][jdk])
        ep = '/tmp/wc/empty.txt'; open(ep, 'w').close()
        other = random.choice([c for c, p in prof.items() if p['role_family'] == fam])
        cases = [(['--company', str(cno)], ['--months-left', '3', '--semesters-left', '1']),
                 (['--family', fam, '--selection', 'auto', '--jd', ep], ['--months-left', '2', '--semesters-left', '2']),
                 (['--family', fam, '--selection', 'resume_only', '--jd', jp], ['--months-left', '6', '--semesters-left', '0']),
                 (['--company', str(other), '--jd', jp], ['--months-left', '0', '--semesters-left', '0'])]
        for job, extra in cases:
            r = run('ref', models, f, job, extra); w = run('web', data, f, job, extra)
            if r == w:
                ok += 1
            else:
                bad += 1
                print('DIFF', os.path.basename(f), job[:2], '\n  ref', r[0][:300], r[1][:300], r[2][:300], '\n  web', w[0][:300], w[1][:300], w[2][:300])
    print(f'{ok} identical, {bad} different  ({len(pick)} resumes x 4 jobs; pandas {pd.__version__})')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 40)
