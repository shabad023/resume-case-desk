"""Score one resume for one job with the final models (12 Dec 2026).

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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoring import load_job, features, score, LABEL, known, org_key
from portal_pdf import portal_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models'); ap.add_argument('resume')
    ap.add_argument('--company'); ap.add_argument('--family'); ap.add_argument('--jd'); ap.add_argument('--selection', default='resume+test')
    ap.add_argument('--tier', action='append', default=[]); ap.add_argument('--json', action='store_true')
    ap.add_argument('--lookup', action='store_true')
    a = ap.parse_args()
    text = portal_text(a.resume)
    ctx = load_job(a.models, a.company, a.family, a.jd, a.selection, a.tier, text, a.lookup)
    f = features(ctx, text)
    s = score(ctx, f)
    pct, chance, rate, group, contrib = s['pct'], s['chance'], ctx['rate'], ctx['group'], s['contrib']
    unknown_orgs = [h for h in (f['intern_orgs'] or '').split(' || ') if h and known(org_key(h), ctx['tiers']) is None]
    lookup_note = ctx['lookup_note']
    def lab(k):   # binary flags read as their actual value ('UG programme', not 'PG programme', when is_pg = 0)
        if k == 'is_pg':
            return 'PG programme' if f.get('is_pg') else 'UG programme (vs PG applicants)'
        return LABEL.get(k, k)
    res = {'job': ctx['target'], 'model': group, 'pool_size': int(len(ctx['pool'])), 'percentile_in_pool': round(100 * pct, 1),
           'pool_shortlist_rate': round(float(rate), 3), 'estimated_shortlist_chance': round(chance, 3),
           'helps_most': [(lab(k), round(v, 3)) for k, v in contrib[::-1].items() if v > 0][:4],
           'hurts_most': [(lab(k), round(v, 3)) for k, v in contrib.items() if v < 0][:4],
           'internships_with_guessed_tier': unknown_orgs, 'lookup_note': lookup_note,
           'parsed': {k: f[k] for k in ['program_full', 'cgpa', 'class_xii_pct', 'n_internships', 'n_projects', 'n_por', 'n_awards',
                                        'best_intern_tier', 'cf_max_rating', 'jd_fit']}}
    if a.json:
        print(json.dumps(res, indent=1, default=str)); return
    print(f"Job: {res['job']}   (model: {group}, compared with {res['pool_size']} past applicants)")
    print(f"Rank in the applicant pool: better than {res['percentile_in_pool']:.0f}% of applicants")
    print(f"Estimated shortlist chance: {100 * chance:.0f}%  (pool average {100 * rate:.0f}%)")
    print('Helps most:  ' + '; '.join(k for k, _ in res['helps_most']))
    print('Hurts most:  ' + '; '.join(k for k, _ in res['hurts_most']))
    if lookup_note:
        print(lookup_note)
    if unknown_orgs:
        print('Tier guessed (organisation not in the table; run with --lookup, or set it with --tier "Org=1..4"):')
        for h in unknown_orgs:
            print('   -', h[:90])
    p = res['parsed']
    print(f"Read from the resume: {p['program_full']}, CGPA {p['cgpa']}, XII {p['class_xii_pct']}, {p['n_internships']} internships, "
          f"{p['n_projects']} projects, {p['n_por']} PORs, {p['n_awards']} awards, best internship tier {p['best_intern_tier']}")


if __name__ == '__main__':
    main()
