"""Tier for an internship organisation that is not in models/org_tiers.csv, by web lookup (12 Dec 2026).

Two ways to fill models/org_tiers_web.csv (the lookup cache; score_resume.py reads it next to org_tiers.csv):
  1. Automatic - Claude API with its web-search tool (needs ANTHROPIC_API_KEY; up to 3 searches per organisation at
     $10 per 1,000 searches, plus model tokens; each organisation is looked up once and cached):
       python3 scripts/lookup_tiers.py models --org "Software Intern | Acme Robotics, Pune  May 2026 - July 2026"
  2. By hand / from a Claude chat that looked the company up:
       python3 scripts/lookup_tiers.py models --set "Acme Robotics=3" --reason "12-person seed-stage startup (Tracxn)"
Rubric (written from the 1,691 tiered organisations in the data; checked on 29 of them by web lookup: 24 exact,
28 within one tier; a flat "tier 3" default gets 8 of 29 - see models/tier_lookup_check.csv):
"""
import os, sys, json, re, argparse, datetime, urllib.request
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_org_tiers import org_key, known

RUBRIC = """Tier 1 - top-brand employers for Indian engineering students: global big tech and top product companies,
  top investment banks / finance, top quant / HFT firms, top FMCG, and well-known Indian unicorn product start-ups.
Tier 2 - large established organisations that are not top-brand: IT services, Big 4 / consulting, banks, PSUs and
  industrial majors, funded mid-stage start-ups; and research: IIT / IISc / NIT departments, professors' projects,
  national labs.
Tier 3 - small or early-stage start-ups, little-known private firms, family businesses, NGOs, small agencies
  (tens to a few hundred people, little or no funding or press).
Tier 4 - certificate / pay-to-intern / mass virtual-internship programmes: anyone can join, short fixed tasks,
  a certificate."""
__doc__ += RUBRIC
CACHE_COLS = ['org', 'tier', 'reason', 'source', 'header', 'date']


def load_tiers(models):
    """org_key -> tier: the data table first, then the web-lookup cache."""
    t = pd.read_csv(f'{models}/org_tiers.csv').set_index('org').tier.to_dict()
    p = f'{models}/org_tiers_web.csv'
    if os.path.exists(p):
        for k, v in pd.read_csv(p).set_index('org').tier.items():
            t.setdefault(k, int(v))
    return t


def save(models, rows):
    p = f'{models}/org_tiers_web.csv'
    old = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(columns=CACHE_COLS)
    new = pd.DataFrame(rows, columns=CACHE_COLS)
    out = pd.concat([old[~old.org.isin(new.org)], new], ignore_index=True)
    out.to_csv(p, index=False)


def api_lookup(header, model='claude-haiku-5-5', max_searches=3):
    key = os.environ.get('ANTHROPIC_API_KEY')
    if not key:
        raise RuntimeError('ANTHROPIC_API_KEY is not set')
    prompt = (f'An Indian engineering student lists this internship on a resume:\n"{header}"\n\n'
              f'Find out what the organisation is (search the web), then give it a tier using this rubric:\n{RUBRIC}\n\n'
              'If you cannot find the organisation at all, use tier 3. Reply with ONLY one line of JSON: '
              '{"organisation": "...", "tier": 1-4, "reason": "<= 20 words, with the evidence (size, funding, programme type)"}')
    body = {'model': model, 'max_tokens': 800, 'messages': [{'role': 'user', 'content': prompt}],
            'tools': [{'type': 'web_search_20250305', 'name': 'web_search', 'max_uses': max_searches}]}
    req = urllib.request.Request('https://api.anthropic.com/v1/messages', data=json.dumps(body).encode(),
                                 headers={'x-api-key': key, 'anthropic-version': '2023-06-01', 'content-type': 'application/json'})
    r = json.load(urllib.request.urlopen(req, timeout=120))
    text = ' '.join(b.get('text', '') for b in r['content'] if b.get('type') == 'text')
    m = re.findall(r'\{[^{}]*"tier"[^{}]*\}', text)
    if not m:
        raise RuntimeError('no JSON in the answer: ' + text[:300])
    j = json.loads(m[-1])
    return int(j['tier']), str(j.get('reason', ''))[:200]


def lookup_many(models, headers, model='claude-haiku-5-5'):
    """Look up every header whose organisation is unknown; cache the answers. Returns {org_key: tier}."""
    tiers, done, rows = load_tiers(models), {}, []
    for h in headers:
        k = org_key(h if '|' in h else 'x | ' + h)
        if not k or known(k, tiers) is not None or k in done:
            continue
        t, why = api_lookup(h, model)
        done[k] = t
        rows.append([k, t, why, f'api:{model}', h, datetime.date.today().isoformat()])
    if rows:
        save(models, rows)
    return done


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('models')
    ap.add_argument('--org', action='append', default=[], help='internship header line or organisation name (API lookup)')
    ap.add_argument('--set', action='append', default=[], help='"Organisation=tier" (manual / chat web lookup)')
    ap.add_argument('--reason', default='')
    ap.add_argument('--model', default='claude-haiku-5-5')
    a = ap.parse_args()
    if a.set:
        rows = []
        for s in a.set:
            name, t = s.rsplit('=', 1)
            rows.append([org_key('x | ' + name), int(t), a.reason, 'manual', name, datetime.date.today().isoformat()])
        save(a.models, rows)
        print('saved', [(r[0], r[1]) for r in rows])
    if a.org:
        print(lookup_many(a.models, a.org, a.model) or 'all already known')
