"""Where past shortlisted / offered students ranked in each company's applicant pool (12 Dec 2026).

    python3 scripts/build_benchmarks.py models <site>/data/benchmarks.json

For every known company: each past applicant's model rank (same percentile formula as scoring.score) in that
company's pool; then the median and middle half (25th-75th percentile) of those ranks for students who passed the
resume screen (y_passed_screen) and for students who got an offer (index.csv outcome acc / off).
13 Dec 2026: also the average estimated chance (same formula as scoring.score: shortlist rate x calibration lift
at the rank) of the students who passed the resume screen - per company, and per role family and screen
('families', key '<family>|<screen>', pool = the family pool the page uses when no company is picked). Same for
students who got an OFFER (index.csv outcome acc / off = offered by the profile or accepted by the student):
'offered_chance'. The page shows the offered one as the third bar 'Students who got an offer' (Shabad, 13 Dec:
'selected' = offered), next to 'You, now' and 'Average applicant'.
Only aggregates are written, and a group is left out when it has fewer than MIN_N students, so no single
student's rank can be read off. Caveat: the models were fitted on these same applicants, so these ranks are
in-sample (a little flattering to the shortlisted / offered groups).
"""
import sys, os, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from scoring import load_job, SELECTIONS, FAM
MIN_N = 5

def ranks(pl):
    srt = np.sort(pl)
    lo, hi = np.searchsorted(srt, pl, 'left'), np.searchsorted(srt, pl, 'right')
    return (lo + 0.5 * (hi - lo)) / len(pl)

def chances(ctx, rank):
    """scoring.score's chance for each rank."""
    cal = ctx['M']['calibration'][ctx['group']]
    edges = list(cal['bins']) + [1.0]
    mids = [(edges[i] + edges[i + 1]) / 2 for i in range(len(cal['lift']))]
    return np.minimum(0.95, ctx['rate'] * np.interp(rank, mids, cal['lift']))

def mean_chance(ctx, rank, mask):
    c = chances(ctx, rank)[mask]
    return {'n': int(mask.sum())} | ({'chance_mean': round(100 * float(c.mean()), 1)} if mask.sum() >= MIN_N else {})

def stats(r):
    r = np.asarray(r, float) * 100
    if len(r) < MIN_N: return {'n': int(len(r))}
    return {'n': int(len(r)), 'median': round(float(np.median(r))), 'p25': round(float(np.percentile(r, 25))), 'p75': round(float(np.percentile(r, 75)))}

def main(models, out):
    M = json.load(open(f'{models}/final_models.json'))
    idx = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(models)), 'index.csv'), dtype={'company_no': str})
    idx['cno'] = idx.company_no.str.lstrip('0').replace('', '0').astype(int)
    offered = idx[idx.outcome.isin(['acc', 'off'])].groupby('cno').student_id.apply(set).to_dict()
    off_pairs = set(zip(idx[idx.outcome.isin(['acc', 'off'])].student_id, idx[idx.outcome.isin(['acc', 'off'])].cno))
    def off_mask(pool):
        cn = pool.company_no.astype(str).str.lstrip('0').replace('', '0').astype(int)
        return np.array([(s, c) in off_pairs for s, c in zip(pool.student_id, cn)])
    B = {}
    for p in M['profiles']:
        ctx = load_job(models, company=str(p['company_no']))
        pool, pl = ctx['pool'], ctx['pool_logit'].to_numpy(float)
        rank = ranks(pl)
        ok = pool.y_passed_screen.to_numpy() == 1
        sl = rank[ok]
        offs = offered.get(int(p['company_no']), set())
        of = rank[pool.student_id.isin(offs).to_numpy()]
        B[str(int(p['company_no']))] = {'company_role': p['company_role'], 'pool': int(len(pl)), 'shortlisted': stats(sl), 'offered': stats(of),
                                    'shortlisted_chance': mean_chance(ctx, rank, ok),
                                    'offered_chance': mean_chance(ctx, rank, pool.student_id.isin(offs).to_numpy())}
    F = {}
    open('/tmp/_empty_jd.txt', 'w').close()
    for fam in FAM:
        for sel in SELECTIONS:
            ctx = load_job(models, family=fam, jd='/tmp/_empty_jd.txt', selection=sel)
            pl = ctx['pool_logit'].to_numpy(float)
            F[f'{fam}|{sel}'] = {'pool': int(len(pl)), 'rate': round(100 * ctx['rate'], 1),
                                 'companies': int(sum(p['role_family'] == fam for p in M['profiles'])),
                                 'shortlisted_chance': mean_chance(ctx, ranks(pl), ctx['pool'].y_passed_screen.to_numpy() == 1),
                                 'offered_chance': mean_chance(ctx, ranks(pl), off_mask(ctx['pool']))}
    json.dump({'min_n': MIN_N, 'companies': B, 'families': F}, open(out, 'w'), indent=1)
    for k, v in F.items(): print(k, v)
    shown = sum('median' in v['offered'] for v in B.values())
    print(f'{len(B)} companies; offered rank shown for {shown}, shortlisted for {sum("median" in v["shortlisted"] for v in B.values())}')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
