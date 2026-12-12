"""Where past shortlisted / offered students ranked in each company's applicant pool (12 Dec 2026).

    python3 scripts/build_benchmarks.py models <site>/data/benchmarks.json

For every known company: each past applicant's model rank (same percentile formula as scoring.score) in that
company's pool; then the median and middle half (25th-75th percentile) of those ranks for students who passed the
resume screen (y_passed_screen) and for students who got an offer (index.csv outcome acc / off).
Only aggregates are written, and a group is left out when it has fewer than MIN_N students, so no single
student's rank can be read off. Caveat: the models were fitted on these same applicants, so these ranks are
in-sample (a little flattering to the shortlisted / offered groups).
"""
import sys, os, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from scoring import load_job
MIN_N = 5

def stats(r):
    r = np.asarray(r, float) * 100
    if len(r) < MIN_N: return {'n': int(len(r))}
    return {'n': int(len(r)), 'median': round(float(np.median(r))), 'p25': round(float(np.percentile(r, 25))), 'p75': round(float(np.percentile(r, 75)))}

def main(models, out):
    M = json.load(open(f'{models}/final_models.json'))
    idx = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(models)), 'index.csv'), dtype={'company_no': str})
    idx['cno'] = idx.company_no.str.lstrip('0').replace('', '0').astype(int)
    offered = idx[idx.outcome.isin(['acc', 'off'])].groupby('cno').student_id.apply(set).to_dict()
    B = {}
    for p in M['profiles']:
        ctx = load_job(models, company=str(p['company_no']))
        pool, pl = ctx['pool'], ctx['pool_logit'].to_numpy(float)
        srt = np.sort(pl)
        rank = (np.searchsorted(srt, pl, 'left') + 0.5 * (np.searchsorted(srt, pl, 'right') - np.searchsorted(srt, pl, 'left'))) / len(pl)
        sl = rank[pool.y_passed_screen.to_numpy() == 1]
        offs = offered.get(int(p['company_no']), set())
        of = rank[pool.student_id.isin(offs).to_numpy()]
        B[str(int(p['company_no']))] = {'company_role': p['company_role'], 'pool': int(len(pl)), 'shortlisted': stats(sl), 'offered': stats(of)}
    json.dump({'min_n': MIN_N, 'companies': B}, open(out, 'w'), indent=1)
    shown = sum('median' in v['offered'] for v in B.values())
    print(f'{len(B)} companies; offered rank shown for {shown}, shortlisted for {sum("median" in v["shortlisted"] for v in B.values())}')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
