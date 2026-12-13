"""Rebuild the internship organisation -> tier table (the original company_tiers.csv was lost with the old VM).

Tiers were given per organisation (1 = top firm ... 4 = certificate / pay-to-intern outfit; 5 = no internship), and a
resume's best_intern_tier = best tier of its internships / research projects. Single-internship resumes therefore reveal
the tier of their organisation directly; 384 organisations seen in >= 3 such resumes are 99.4 % consistent.
Rule per organisation: mode tier of single-entry resumes if any, else the highest (worst) best_intern_tier among the
resumes that list it (a lower bound that is exact when the org is the student's best internship).
Usage: python3 -I build_org_tiers.py <entries.parquet> <model_data_dir> <out org_tiers.csv>
"""
import re, sys, os
import numpy as np, pandas as pd

DATE = re.compile(r'(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*\'?\d{2,4}|\b(19|20)\d{2}\b|present', re.I)
STOP = re.compile(r'\b(pvt|private|ltd|limited|inc|llp|llc|india|technologies|technology|solutions|labs?|co|corp|corporation|the|'
                  r'remote|bangalore|bengaluru|gurgaon|gurugram|noida|delhi|new delhi|mumbai|pune|hyderabad|chennai|kolkata|'
                  r'roorkee|online|virtual|hybrid)\b')
RESEARCH_ORG = re.compile(r'\bprof\b|professor|\bdr\b|\biit\b|\biitr\b|\bnit\b|\biisc\b|\biiser\b|universit|institute|college|'
                          r'department|dept|\bdrdo\b|\bisro\b|\bbarc\b|\bcsir\b|research cent|laborator', re.I)


def org_key(header):
    # 13 Dec 2026 fix: split on '|' BEFORE cutting the dates. A year in the title ('S-Earth Program 2025 | Niigata University',
    # 'Google Summer of Code 2026 | Kubeflow') used to cut the header before the '|', so the organisation was lost and the
    # internship fell to the default tier 3 (and the page's tier override could not reach it). 23 of 30,540 pool resumes
    # change best tier (all upward); the model was not refitted for this.
    p = (header or '').split('|')
    o = DATE.split(p[-1])[0] if len(p) > 1 else ''
    o = o.split(',')[0]
    o = re.sub(r'\(.*?\)', ' ', o.lower())
    o = re.sub(r'[^a-z0-9& ]+', ' ', o)
    o = STOP.sub(' ', o)
    return re.sub(r'\s+', ' ', o).strip()


_NOSPACE = {}


def known(key, table):
    """Tier from the table, also matching spellings that differ only in spaces ('mountdiggers' = 'mount diggers')."""
    if key in table:
        return table[key]
    ns = _NOSPACE.get(id(table))
    if ns is None or ns[0] != len(table):
        ns = _NOSPACE[id(table)] = (len(table), {k.replace(' ', ''): v for k, v in table.items()})
    return ns[1].get((key or '').replace(' ', ''))


def tier_of(key, kind, table, default=3):
    """Tier of one internship / research-project entry for scoring. Unknown org: research-looking -> 2, else default."""
    t = known(key, table) if key else None
    if t is not None:
        return t
    if kind == 'research_project' or RESEARCH_ORG.search(key or ''):
        return 2
    return default


def resume_tiers(entries, table):
    """entries: list of (header, kind). Returns best_intern_tier (5 if none) and n_tier1_interns."""
    t = [tier_of(org_key(h), k, table) for h, k in entries if k in ('internship', 'research_project')]
    return (min(t) if t else 5), sum(x == 1 for x in t)


if __name__ == '__main__':
    ep, md, outp = sys.argv[1:4]
    d = pd.concat([pd.read_csv(f'{md}/{s}.csv', low_memory=False, usecols=['resume_id', 'best_intern_tier', 'n_tier1_interns'])
                   for s in ['train', 'test']]).drop_duplicates('resume_id').set_index('resume_id')
    e = pd.read_parquet(ep)
    e = e[e.kind.isin(['internship', 'research_project']) & e.resume_id.isin(d.index)].copy()
    e['org'] = e.header.map(org_key)
    e['t'] = d.loc[e.resume_id, 'best_intern_tier'].values
    n = e.groupby('resume_id').size()
    single = e[e.resume_id.isin(n[n == 1].index) & (e.org != '')]
    mode = single.groupby('org').t.agg(lambda x: x.value_counts().index[0])
    lower = e[e.org != ''].groupby('org').t.max()
    T = lower.to_frame('tier_lower').join(mode.rename('tier_single'))
    T['n_resumes'] = e[e.org != ''].groupby('org').resume_id.nunique()
    T['tier'] = T.tier_single.fillna(T.tier_lower).clip(upper=4).astype(int)
    T['source'] = np.where(T.tier_single.notna(), 'single', 'lower_bound')
    T.reset_index().rename(columns={'index': 'org'}).to_csv(outp, index=False)
    table = T.tier.to_dict()
    # reconstruction check on every train/test resume
    rec = e.groupby('resume_id').apply(lambda g: resume_tiers(list(zip(g.header, g.kind)), table), include_groups=False)
    R = pd.DataFrame(rec.tolist(), index=rec.index, columns=['best', 'n1']).reindex(d.index)
    R['best'] = R.best.fillna(5); R['n1'] = R.n1.fillna(0)
    print('orgs', len(T), '| from single-entry resumes', (T.source == 'single').sum())
    print('best_intern_tier reproduced', (R.best == d.best_intern_tier).mean().round(4),
          '| n_tier1_interns reproduced', (R.n1 == d.n_tier1_interns).mean().round(4))
    print(pd.crosstab(d.best_intern_tier, R.best, rownames=['old'], colnames=['rebuilt']))
