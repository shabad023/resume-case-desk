"""Browser entry point for the student page (12 Dec 2026). Runs in Pyodide next to the unchanged scorer files.

Differences from the command line, all checked by web_check.py (same JSON as advise.py / score_resume.py):
- pools: the page ships data/pools_summary.json (pool size, feature means, 90th percentiles and past applicants'
  model scores) instead of pools.parquet, so load_job_web() rebuilds the same context without per-student rows.
- JD words of known companies come from data/jd_terms.json (what advise.terms() returns) instead of the JD texts.
- No pyarrow in the browser: the one temporary parquet table (featurize.por_quality) goes through pickle.
- The resume text arrives already converted (pdf.js layout text -> portal_pdf.convert); no pdftotext.
"""
import sys, os, io, json, contextlib, re
import numpy as np, pandas as pd

if not hasattr(pd, '_web_parquet_shim'):
    try:
        import pyarrow  # noqa: F401  (desktop Python: keep real parquet)
    except ImportError:
        pd.DataFrame.to_parquet = lambda self, path, index=False, **k: self.to_pickle(path)
        pd.read_parquet = lambda path, **k: pd.read_pickle(path)
    pd._web_parquet_shim = True

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scoring, advise, score_resume, featurize
from scoring import FAM
from featurize import weights_from_jd_text
from lookup_tiers import load_tiers
from build_org_tiers import org_key
from abilities import ABILITIES, ability_hits, PATTERNS, ABILITY_NAMES
from resume_features import _pe, extract
from portal_pdf import convert
import entry_review as ER

_SUMMARY = {}
_TERMS = {}
_ORIG_TERMS = advise.terms
_ORIG_JD_TEXT = advise.jd_text
_ORIG_YEAR_INFO = advise.year_info


class _Q:
    def __init__(self, s): self.s = s
    def astype(self, t): return self
    def quantile(self, q):
        assert q == 0.9
        return self.s


class PoolStub:
    """Stands in for the pool DataFrame where advise.py touches it: len(), .company_no.iloc[0], [cols].astype().quantile(0.9)."""
    def __init__(self, s):
        self.n = s['n']
        self.company_no = pd.Series([s['company_no']] if s['company_no'] is not None else [], dtype=float)
        self.q90 = pd.Series({k: (np.nan if v is None else v) for k, v in s['q90'].items()}, dtype=float)
    def __len__(self): return self.n
    def __getitem__(self, cols): return _Q(self.q90[cols])


def _summ(models, key):
    if models not in _SUMMARY:
        _SUMMARY[models] = json.load(open(f'{models}/pools_summary.json'))
    return _SUMMARY[models][key]


def load_job_web(models, company=None, family=None, jd=None, selection='resume+test', tier_overrides=(), resume_text=None, lookup=False):
    """scoring.load_job with the pool read from pools_summary.json (same maths; no web lookup in the browser)."""
    M = json.load(open(f'{models}/final_models.json'))
    tiers = load_tiers(models)
    for t in tier_overrides:
        k, v = t.rsplit('=', 1); tiers[org_key('x | ' + k)] = int(v)
    profiles = pd.DataFrame(M['profiles'])
    if company:
        q = company.lower()
        hit = profiles[profiles.company_no.astype(str).str.lstrip('0') == q.lstrip('0')] if q.isdigit() else \
              profiles[profiles.company_role.str.lower().str.contains(q, regex=False)]
        if len(hit) != 1:
            sys.exit('Company not found or ambiguous')
        prof = hit.iloc[0]
        family, selection, group, rate = prof.role_family, prof.selection_process, prof.group, prof.shortlist_rate
        W = pd.read_csv(f'{models}/jd_weights_{FAM[family]}.csv').set_index('company_no')
        w = W.loc[int(prof.company_no)].to_dict()
        s = _summ(models, prof.company_role)
        target = prof.company_role
    else:
        if not (family and jd):
            sys.exit('Give --company, or --family and --jd for a new company.')
        group = 'business' if family in M['groups']['business'] else 'tech'
        W = pd.read_csv(f'{models}/jd_weights_{FAM[family]}.csv')
        prior = W[W.jd_source == 'jd'][[f'w_{x}' for x in ABILITIES]].mean().to_dict()
        w = weights_from_jd_text(open(jd, errors='ignore').read(), prior)
        selection = scoring.resolve_selection(M, family, selection)
        s = _summ(models, f'family:{family}|{selection}')
        rate = M['family_shortlist_rate'].get(family, float(np.mean(list(M['family_shortlist_rate'].values()))))
        target = f'new company ({family}, {selection})'
    m = M['models'][group]; cols = m['features']
    ctx = dict(M=M, models=models, family=family, selection=selection, group=group, rate=float(rate), target=target,
               w=w, tiers=tiers, pool=PoolStub(s), m=m, cols=cols, med=pd.Series(m['median']), coef=pd.Series(m['coef']),
               lookup_note='')
    ctx['pool_mean'] = pd.Series({k: (np.nan if v is None else v) for k, v in s['pool_mean'].items()}, dtype=float)[cols]
    ctx['pool_logit'] = pd.Series(s['logits'], dtype=float)
    return ctx


class KnownJD(str):
    """A known company's JD: advise.terms() answers from jd_terms.json."""
    def __new__(cls, terms_by_ability):
        o = str.__new__(cls, ' ' if terms_by_ability else '')
        o.t = terms_by_ability or {}
        return o


def jd_text_web(ctx, jd_path):
    if jd_path:
        return _ORIG_JD_TEXT(ctx, jd_path)
    T = _TERMS.setdefault(ctx['models'], json.load(open(f"{ctx['models']}/jd_terms.json")))
    short = FAM[ctx['family']]
    if short not in T:
        return ''
    src = str(ctx['w'].get('jd_source', 'jd'))
    cno = src.split(':')[1] if src.startswith('proxy') else None
    prof = ctx['pool'].company_no.iloc[0] if len(ctx['pool']) else None
    key = str(int(cno)) if cno else str(int(prof))
    return KnownJD(T[short].get(key))


def terms_web(text, ability, n=6):
    if isinstance(text, KnownJD):
        return list(text.t.get(ability, []))[:n]
    return _ORIG_TERMS(text, ability, n)


for mod in (scoring, advise, score_resume):
    mod.load_job = load_job_web
advise.jd_text = jd_text_web
advise.terms = terms_web


# ---------------------------------------------------------------- entry points used by the page
def _run(main, argv):
    old = sys.argv
    sys.argv = ['x'] + argv + ['--json']
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            main()
    except SystemExit as e:
        if e.code not in (None, 0):
            raise ValueError(str(e.code))
    finally:
        sys.argv = old
    return json.loads(buf.getvalue())


def portal_from_layout(raw):
    """pdf.js layout text -> the training text format (same rewrite as portal_pdf.py)."""
    return convert(raw)


GEO = re.compile(r'geolog|geophys|earth science', re.I)


def analyse(resume_text, opts_json, models='data', work='/tmp'):
    """opts: company_no | (family, selection, jd), months_left, semesters_left, semesters_done (optional), locked,
    tiers ['Org=2', ...]. Returns JSON with 'score' (score_resume.py), 'advice' (advise.py) and page extras."""
    o = json.loads(opts_json)
    rp = f'{work}/resume.txt'
    open(rp, 'w').write(resume_text)
    jd = (o.get('jd') or '').strip()
    jp = None
    if jd or not o.get('company_no'):
        jp = f'{work}/jd.txt'
        open(jp, 'w').write(jd)
    job = ['--company', str(o['company_no'])] if o.get('company_no') else \
          ['--family', o['family'], '--selection', o.get('selection') or 'auto']
    if jp:
        job += ['--jd', jp]
    for t in o.get('tiers', []):
        job += ['--tier', t]
    sd = o.get('semesters_done')
    advise.year_info = (lambda text: ((_ORIG_YEAR_INFO(text) or ('UG', 0))[0], int(sd))) if sd not in (None, '') else _ORIG_YEAR_INFO
    try:
        sc = _run(score_resume.main, [models, rp] + job)
        adv_args = [models, rp] + job + ['--months-left', str(o.get('months_left', 0)), '--semesters-left', str(o.get('semesters_left', 0))]
        if o.get('locked'):
            adv_args.append('--locked')
        ad = _run(advise.main, adv_args)
    finally:
        advise.year_info = _ORIG_YEAR_INFO
    f = extract(resume_text)
    out = {'score': sc, 'advice': ad, 'year': _ORIG_YEAR_INFO(resume_text), 'review': review(resume_text, o, models, jp),
           'selection_used': None if o.get('company_no') else
           scoring.resolve_selection(json.load(open(f'{models}/final_models.json')), o.get('family'), o.get('selection')),
           'geo_core': bool(GEO.search(f.get('program_full') or '')) and o.get('family') == 'Core/Hardware'}
    if not o.get('company_no'):
        out['nearest'] = nearest(resume_text, o['family'], jd, o.get('tiers', []), models)
    return json.dumps(out, default=str)


def nearest(resume_text, family, jd, tiers, models='data', k=3):
    """Known companies of the same family whose JD weights are closest to this JD (cosine), scored side by side."""
    M = json.load(open(f'{models}/final_models.json'))
    profs = [p for p in M['profiles'] if p['role_family'] == family]
    if not profs:
        return []
    W = pd.read_csv(f'{models}/jd_weights_{FAM[family]}.csv').set_index('company_no')
    prior = W[W.jd_source == 'jd'][[f'w_{x}' for x in ABILITIES]].mean().to_dict()
    w = weights_from_jd_text(jd or '', prior)
    v = np.array([w[f'w_{a}'] for a in ABILITIES])
    sims = []
    for p in profs:
        u = W.loc[int(p['company_no']), [f'w_{a}' for a in ABILITIES]].to_numpy(float)
        sims.append((float(v @ u / (np.linalg.norm(v) * np.linalg.norm(u))), p))
    sims.sort(key=lambda t: -t[0])
    res = []
    for sim, p in sims[:k]:
        ctx = load_job_web(models, company=str(p['company_no']), tier_overrides=tiers)
        s = scoring.score(ctx, scoring.features(ctx, resume_text))
        res.append({'company': p['company_role'], 'similarity': round(sim, 3), 'selection': p['selection_process'],
                    'pool_size': p['n'], 'rank': round(100 * s['pct'], 1), 'chance': round(100 * s['chance'], 1),
                    'pool_rate': round(100 * p['shortlist_rate'], 1)})
    return res


def review(text, opts, models='data', jd_path=None):
    """Section-by-section review against THIS job (SECTION-BY-SECTION REVIEW v2, 13 Dec 2026): entry_review.review with
    the job context of the run. Uses whatever scoring.load_job / advise.jd_text / advise.terms are active, so web_check.py
    can compare it with the desktop (parquet) path."""
    cno = opts.get('company_no')
    ctx = scoring.load_job(models, str(cno) if cno else None, None if cno else opts.get('family'), jd_path,
                           opts.get('selection') or 'auto', opts.get('tiers', []), text)
    jdt = advise.jd_text(ctx, jd_path)
    if models not in _BENCH:
        _BENCH[models] = json.load(open(f'{models}/entry_benchmarks.json'))
    geo = bool(GEO.search(extract(text).get('program_full') or '')) and ctx['family'] == 'Core/Hardware'
    return ER.review(text, ctx, jdt, advise.terms, _BENCH[models], cno, geo)


_BENCH = {}


VERB = re.compile(r'^(built|led|designed|developed|created|launched|analy[sz]ed|improved|reduced|increased|automated|organi[sz]ed|'
                  r'managed|implemented|engineered|optimi[sz]ed|conducted|drove|spearheaded|founded|delivered|trained|deployed|'
                  r'mentored|negotiated|pitched|raised|secured|won|achieved|ranked|coordinated|researched|proposed|wrote|'
                  r'modelled|modeled|forecast|scaled|shipped|redesigned|streamlined|identified|evaluated|benchmarked|headed)\b', re.I)


def check_bullet(text, family, models='data'):
    """Live feedback on one bullet for the resume builder."""
    t = text.strip()
    meta = json.load(open(f'{models}/ui_meta.json'))
    prior = meta['family_prior'].get(family) or {a: 0.1 for a in ABILITIES}
    top = sorted(ABILITIES, key=lambda a: -prior[a])[:3]
    hits = {}
    for a in ABILITIES:
        words = []
        for p in PATTERNS[a]:
            m = p.search(t)
            if m:
                words.append(m.group(0))
        if words:
            hits[a] = words
    return json.dumps({'number': bool(re.search(r'\d', t)), 'verb': bool(VERB.match(t)), 'words': len(t.split()),
                       'hits': {ABILITY_NAMES[a]: w for a, w in hits.items()},
                       'top_abilities': [ABILITY_NAMES[a] for a in top],
                       'top_hit': [ABILITY_NAMES[a] for a in top if a in hits]})
