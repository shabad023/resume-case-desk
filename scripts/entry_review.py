"""Per-entry evidence for the 'Section by section' review (13 Dec 2026, SECTION-BY-SECTION REVIEW v2).

One function, entries(text, w, tiers), used by BOTH the benchmark builder (build_entry_benchmarks.py, every past applicant)
and the student page (web_api.review), so a student's entry is measured exactly like the past entries it is compared with.
Everything here re-uses code that built the model's features:
  ability evidence  s_<a> = min(1, distinct lexicon terms / 3), POR lead -> leadership 1   (featurize.entry_scores)
  entry JD fit      fit = sum_a w_a * s_a                                                    (jd_fit.py)
  internship tier   build_org_tiers.tier_of(org_key(header))                                 (featurize / resume_tiers)
  POR level, scope, team, reach, money, tenure, POR score                                    (por_project_quality.main)
  project thin / measured result / deployed / users / data scale / award / depth             (por_project_quality.main)
No scoring here: verdicts are made in web_api.review() against data/entry_benchmarks.json.
"""
import os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from abilities import ABILITIES, PATTERNS as _MODEL_PATTERNS
from build_org_tiers import org_key, tier_of, known
import importlib.util
_s = importlib.util.spec_from_file_location('por_project_quality', os.path.join(HERE, 'por_project_quality.py'))
PQ = importlib.util.module_from_spec(_s); _s.loader.exec_module(PQ)

TYPE_W = {'internship': 1.0, 'research_project': 0.9, 'publication': 0.8, 'project': 0.6, 'por': 0.5, 'award': 0.3}
WORK = ('internship', 'research_project', 'project')

# parse_entries.parse with bullets kept apart (as parse_all.py / featurize.por_quality do for the depth features)
_src = open(os.path.join(HERE, 'parse_entries.py')).read().replace("body = ' '.join(e['bullets'])", "body = '\\n'.join(e['bullets'])")
_ns = {}
exec(compile(_src.split("if __name__ == '__main__':")[0], 'parse_entries_nl', 'exec'), _ns)
parse_nl = _ns['parse']
DATE = _ns['DATE']
from featurize import _CP as CORE_PATTERNS

# The review reads entries with the model's lexicon, with two fixes found on real resumes (13 Dec): every term must start at
# a word boundary ('graphic' no longer fires inside 'stratigraphic', 'present' inside 'represent'), and the header's dates
# are left out ('May 2026 - Present' is not communication). The benchmarks are built with the same reader, so verdicts are
# like-for-like; the model's own features are unchanged (see PROJECT_STATE: lexicon follow-up).
PATTERNS = {a: [re.compile(r'\b(?:' + p.pattern + ')', re.I) for p in ps] for a, ps in _MODEL_PATTERNS.items()}
_DATEPART = re.compile(r'^\s*((jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*\'?\d{2,4}|(19|20)\d{2}|present|current|ongoing|now|till date)'
                       r'(\s*[-–to]+\s*((jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*\'?\d{2,4}|(19|20)\d{2}|present|current|ongoing|now|till date))?\s*$', re.I)


def split_header(h):
    """'Title | Org, City  May 2026 - Present' -> (title, org, header without the dates). A year inside the title
    ('S-Earth Program 2025 | ...') stays in the title (parse_entries' DATE split cut the header there)."""
    parts = [x for x in re.split(r'\s{2,}', h.strip()) if x]
    while len(parts) > 1 and _DATEPART.match(parts[-1]):
        parts.pop()
    nodate = '  '.join(parts)
    m = re.search(r'\s+((jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*\'?\d{2,4}\s*[-–]\s*(\w+\.?\s*\'?\d{0,4}))\s*$', nodate, re.I)
    if m:                                   # dates glued to the org with one space
        nodate = nodate[:m.start()]
    title, _, org = nodate.partition('|')
    return title.strip(), org.strip(' ,'), nodate.strip(' |')


def words(text, ability, n=4):
    """Whole words / phrases of text that hit an ability's lexicon (same widening as advise.terms)."""
    out = []
    for p in PATTERNS[ability]:
        m = p.search(text)
        if not m:
            continue
        i, j = m.start(), m.end()
        while i > 0 and (text[i - 1].isalnum() or text[i - 1] in '-/'):
            i -= 1
        while j < len(text) and (text[j].isalnum() or text[j] in '-/'):
            j += 1
        t = text[i:j].strip().lower()
        if len(t) > 1 and t not in out:
            out.append(t)
    return out[:n]


def _por(title, org, body, header):
    lvl = PQ.por_level(title)
    if lvl is None:
        return None
    loc = re.search(PQ.LOCAL.pattern, org, re.I) or re.search(PQ.LOCAL.pattern, title, re.I)
    inst = re.search(PQ.INST.pattern, org, re.I) or re.search(PQ.INST.pattern, title, re.I)
    scope = 0 if loc else (2 if inst else 1)
    txt = title + ' ' + body
    team, reach, money = PQ.max_num(PQ.TEAM, txt), PQ.max_num(PQ.REACH, txt), PQ.max_num(PQ.MONEY, txt, money=True)
    tenure = PQ.months(header)
    scale = int(team >= 10 or reach >= 200 or money >= 50000)
    score = lvl + 0.5 * scope + scale + 0.5 * ((1 if tenure != tenure else tenure) >= 9)
    return dict(level=int(lvl), scope=int(scope), team=team, reach=reach, money=money,
                tenure=None if tenure != tenure else tenure, scale=scale, por_score=float(score))


def _project(header, body):
    parts = body.split('\n')
    real = ' '.join(PQ.bullets_of(parts))
    rw = len(real.split())
    thin = int(rw < 8)
    full = header + ' . ' + body
    quant = int(bool(PQ.QUANT.search(real)))
    dep = int(bool(PQ.DEPLOY.search(full)) or any(PQ.LIVELINE.match(x) and 'github' not in x.lower() for x in parts))
    users = int(PQ.max_num(PQ.USERS, real) > 0)
    data = int(bool(PQ.DATA.search(real)))
    award = int(bool(PQ.AWARD.search(full)))
    return dict(thin=thin, measured=quant, deployed=dep, users=users, data_scale=data, award=award,
                depth=0 if thin else quant + dep + users + data + award)


def entries(text, w=None, tiers=None):
    """List of dicts, one per internship / project / POR / award / publication entry, in resume order."""
    out = []
    for i, e in enumerate(parse_nl(text)):
        h = re.sub(r'\s{2,}', '  ', e['header'] or '')
        title, org, nodate = split_header(h) if h else ('', '', '')
        body = e['body'] or ''
        flat = body.replace('\n', ' ')
        t = nodate + ' . ' + flat
        s = {}
        for a in ABILITIES:
            s[a] = min(1.0, sum(1 for p in PATTERNS[a] if p.search(t)) / 3.0)
        tw = TYPE_W.get(e['kind'], 0.3)
        if e['section'] == 'por' and e['is_lead']:
            s['leadership'] = 1.0; tw = 0.6
        r = dict(i=i, section=e['section'], kind=e['kind'], header=(nodate or flat)[:140], title=title, org=org,
                 n_bullets=e['n_bullets'], is_lead=e['is_lead'], type_w=tw, s=s,
                 has_number=bool(re.search(r'\d', flat)), text=t,
                 core=min(1.0, sum(1 for p in CORE_PATTERNS if p.search(t)) / 4.0) if e['kind'] in WORK else 0.0)
        if w is not None:
            r['fit'] = float(sum(w[f'w_{a}'] * s[a] for a in ABILITIES))
        if e['kind'] in ('internship', 'research_project') and tiers is not None:
            k = org_key('x | ' + org) if org else ''
            r['tier'] = int(tier_of(k, e['kind'], tiers))
            r['tier_known'] = bool(k) and known(k, tiers) is not None
        if e['section'] == 'por':
            r['por'] = _por(title, org, flat, e['header'] or '')
        if e['kind'] in ('project', 'research_project'):
            r['project'] = _project(e['header'] or '', body)
        out.append(r)
    return out


# ====================================================================== the review (page card)
NAME = {'tech': 'technical depth', 'data': 'data / analytics', 'product': 'product thinking', 'leadership': 'leadership',
        'comms': 'communication / stakeholders', 'ownership': 'ownership', 'research': 'research', 'problem_solving': 'problem solving',
        'business': 'business / finance', 'design': 'design'}
EXAMPLES = {'tech': ['machine learning', 'model deployment', 'APIs', 'cloud'], 'data': ['SQL', 'dashboard', 'analysis', 'insights', 'metrics'],
            'product': ['user research', 'funnel', 'A/B test', 'retention', 'roadmap'], 'leadership': ['led', 'team of N', 'coordinated', 'mentored'],
            'comms': ['stakeholders', 'presented', 'clients', 'collaborated'], 'ownership': ['end-to-end', 'launched', 'initiated', 'from scratch'],
            'research': ['research', 'literature review', 'paper', 'novel method'], 'problem_solving': ['optimised', 'algorithms', 'quantitative'],
            'business': ['revenue', 'cost', 'market', 'strategy', 'pricing'], 'design': ['UI/UX', 'Figma', 'wireframes', 'prototype']}
TIER = {1: 'tier 1 (top brand, unicorn or top foreign university / programme)', 2: 'tier 2 (large firm, PSU, funded start-up or research)', 3: 'tier 3 (small start-up or firm)',
        4: 'tier 4 (certificate / pay-to-intern programme)'}
LEVEL = {4: 'top of a body (secretary, president, captain, founder)', 3: 'second line (head, lead, manager, joint secretary)',
         2: 'coordinator / mentor / core member', 1: 'member / executive / volunteer'}
SCOPE = {2: 'institute-wide', 1: 'club / group', 0: 'bhawan / department / class'}
RANK = {'strong': 2, 'ok': 1, 'weak': 0}
SIGNAL = {'internship': 'best_intern_fit', 'project': 'best_project_fit'}


def _bkey(k):
    return 'internship' if k in ('internship', 'research_project') else k


def evidence(B, signal, family, group, screen, inverse=False, por=False):
    """Tag for a tip from the measured within-profile AUC (train): 'strong evidence', 'some evidence' or None (= not shown)."""
    cut = f'{group}|{screen}' if por or B['family_profiles'].get(family, 0) < 10 else family
    r = B['evidence'].get(cut, {}).get(signal)
    if not r:
        return None, cut
    lo, hi = (1 - r['hi'], 1 - r['lo']) if inverse else (r['lo'], r['hi'])
    if lo <= 0.5:
        return None, cut
    return ('strong evidence' if lo >= 0.53 or r['adds'] == ('less' if inverse else 'adds') else 'some evidence'), cut


def bench_for(B, company_no, family, screen, kind):
    for key, src, label in ((str(int(company_no)) if company_no else None, 'companies', 'this company'),
                            (f'{family}|{screen}', 'families', 'this kind of role and screen'), (family, 'family_any', 'this kind of role')):
        if key and kind in B[src].get(key, {}):
            return B[src][key][kind], label
    return None, None


def short(t, n=55):
    t = t or ''
    return t if len(t) <= n else t[:n].rsplit(' ', 1)[0].rstrip(' |,') + '…'


def _verdict(v, q):
    if v is None or not q:
        return None
    return 'strong' if v >= q[1] else ('ok' if v >= q[0] else 'weak')


def review(text, ctx, jdt, terms, B, company_no=None, geo=False):
    """Section-by-section review against THIS job. ctx = scoring / web_api load_job context; jdt = JD text (or KnownJD);
    terms = advise.terms (web: answers known JDs from jd_terms.json); B = entry_benchmarks.json."""
    w, fam, group = ctx['w'], ctx['family'], ctx['group']
    screen = 'resume_only' if ctx['selection'] == 'resume_only' else 'resume+test'
    biz = group == 'business'
    E = entries(text, w, ctx['tiers'])
    wv = {a: float(w[f'w_{a}']) for a in ABILITIES}
    top3 = sorted(ABILITIES, key=lambda a: -wv[a])[:3]
    jd_words = {a: [t for t in (terms(jdt, a) if jdt else [])][:4] for a in top3}
    ev = lambda sig, **k: evidence(B, sig, fam, group, screen, **k)
    out = {'version': 2, 'job_abilities': [NAME[a] for a in top3], 'group': group, 'screen': screen, 'sections': [], 'notes': []}
    if geo:   # geology / geophysics work for a core-engineering role: the ability words do not cover it (13 Dec, geoscience test resume)
        out['notes'].append({'tag': 'limit', 'text': 'Geology and geophysics words (mapping, stratigraphy, micropalaeontology, well logs, seismic) are not '
                             'in the word lists this review reads, so it cannot judge how well your entries match a core role. Below is only what '
                             'each entry shows in general terms; no match verdicts.'})

    def proves(e):
        s = e['s']
        order = sorted([a for a in ABILITIES if s[a] > 0], key=lambda a: (-s[a], -wv[a]))[:2]
        return [{'ability': NAME[a], 'words': words(e['text'], a, 3) or (['lead role'] if a == 'leadership' and e['is_lead'] else [])}
                for a in order]

    def gap(e):
        miss = [a for a in top3 if e['s'][a] == 0]
        if not miss:
            return None
        a = miss[0]
        jw = jd_words.get(a) or []
        return {'ability': NAME[a], 'words': jw or EXAMPLES[a][:4], 'from_jd': bool(jw)}

    SECN = {'internship': 'Internships', 'project': 'Projects', 'por': 'Positions of responsibility', 'award': 'Awards', 'publication': 'Publications'}
    for sec in ('internship', 'project', 'por', 'award', 'publication'):
        L = [e for e in E if e['section'] == sec]
        if not L:
            continue
        S = {'section': sec, 'title': SECN[sec], 'entries': [], 'tips': [], 'bench': None, 'sorted': False}
        kind = 'por' if sec == 'por' else ('internship' if sec == 'internship' else 'project')
        q, label = bench_for(B, company_no, fam, screen, kind) if sec in ('internship', 'project', 'por') else (None, None)
        # which verdict may show (measured)
        if sec == 'por':
            sig = 'por_best_score' if screen == 'resume_only' else 'best_por_fit'
            tag, _ = ev(sig, por=True)
        elif sec in SIGNAL:
            tag, _ = ev(SIGNAL[sec])
        else:
            tag = None
        if geo:
            tag = None
        if q:
            S['bench'] = {'label': label, 'n_students': q['n_passed_students']}
        S['verdict_tag'] = tag if (tag and q) else None
        for e in L:
            r = {'header': e['header'], 'kind': e['kind'], 'n_bullets': e['n_bullets'], 'is_lead': e['is_lead'],
                 'proves': proves(e), 'fit': round(e.get('fit', 0.0), 4), 'verdict': None, 'has_number': e['has_number'], 'i': e['i']}
            if tag and q:
                if sec == 'por' and screen == 'resume_only':
                    r['verdict'] = _verdict(e['por']['por_score'] if e.get('por') else None, q.get('best_por_score_passed'))
                else:
                    r['verdict'] = _verdict(e.get('fit'), q.get('fit_passed'))
                r['tag'] = tag
            if 'tier' in e:
                r['tier'] = e['tier']; r['tier_label'] = TIER.get(e['tier'], ''); r['tier_guessed'] = not e['tier_known']
            if e.get('por'):
                p = e['por']
                r['por'] = {'level': LEVEL[p['level']], 'scope': SCOPE[p['scope']],
                            'scale': [x for x in (f"team of {int(p['team'])}" if p['team'] else '', f"{int(p['reach']):,} people reached" if p['reach'] else '',
                                                  f"₹{int(p['money']):,} raised/managed" if p['money'] else '') if x],
                            'months': p['tenure']}
            elif sec == 'por':
                r['por'] = {'activity': True}
            if e.get('project'):
                pj = e['project']
                r['flags'] = [n for k, n in (('measured', 'measured result'), ('deployed', 'deployed / live'), ('users', 'real users'),
                                             ('data_scale', 'data scale'), ('award', 'award / placing')) if pj[k]]
                r['thin'] = bool(pj['thin'])
            if sec in ('internship', 'project') and (biz or sec == 'internship') and r['verdict'] != 'strong' and tag:
                r['gap'] = gap(e)
            S['entries'].append(r)
        work = [r for r in S['entries'] if r['verdict'] is not None]
        if sec in ('internship', 'project') and len(S['entries']) >= 2 and not geo:
            S['entries'].sort(key=lambda r: -r['fit']); S['sorted'] = True     # most relevant to this job first (descriptive)
            if S['entries'][0]['fit'] > 0:
                S['entries'][0]['closest'] = True
        # --- section tips, each only if its signal held up in the data ---
        if sec in ('internship', 'project') and len(work) >= 2:
            first = min(work, key=lambda r: r['i']); best = max(work, key=lambda r: r['fit'])
            t, _ = ev(f'{sec}_first_minus_best')
            if t and best is not first and RANK[best['verdict']] > RANK[first['verdict']]:
                S['tips'].append({'tag': t, 'text': f"List \"{short(best['header'], 70)}\" first (if the portal lets you choose the order). It matches this job best, "
                                                    f"and resumes whose first {sec} was their most relevant one were shortlisted more often."})
            weak = [r for r in work if r['verdict'] == 'weak']
            t, _ = ev('share_weak_work', inverse=True)
            if t and biz and weak and len(weak) < len(work):
                if sec == 'project':
                    S['tips'].append({'tag': t, 'text': f"{len(weak)} project{'s' if len(weak) > 1 else ''} barely match this job ("
                                      + '; '.join(f"\"{short(r['header'])}\"" for r in weak[:3]) + "). Shortlisted resumes had fewer of these: shorten them to one line, "
                                      "or replace one with work closer to the JD."})
                else:
                    S['tips'].append({'tag': t, 'text': "Keep every internship (they count), but cut the weak-match ones ("
                                      + '; '.join(f"\"{short(r['header'])}\"" for r in weak[:3]) + ") to their one or two bullets closest to this job."})
        if sec in ('internship', 'project') and biz:
            jt = wv['tech'] < sorted(wv.values())[-3]          # tech is not among the JD's top three abilities
            heavy = [r for r in S['entries'] if r.get('verdict') in ('ok', 'weak') and
                     next(x for x in E if x['i'] == r['i'])['s']['tech'] >= 0.67]
            t, _ = ev('share_tech_heavy_work', inverse=True)
            if t and jt and heavy:
                S['tips'].append({'tag': t, 'text': f"\"{short(heavy[0]['header'], 60)}\" reads as mostly technical. For this job, lead with the problem it solved and "
                                                    f"the result in {', '.join(NAME[a] for a in top3[:2])} terms; keep the tool names to the end of the bullet."})
        if sec == 'project':
            thin = [r for r in S['entries'] if r.get('thin')]
            t, _ = ev('proj_share_thin', inverse=True)
            if t and thin:
                S['tips'].append({'tag': t, 'text': f"{len(thin)} project{'s have' if len(thin) > 1 else ' has'} no real description (only links or a tool line). "
                                  "Give each one bullet on what you built and one on the result, or drop it."})
            t, _ = ev('proj_best_depth')
            if t and S['entries'] and max(len(r.get('flags', [])) for r in S['entries']) == 0:
                S['tips'].append({'tag': t, 'text': "None of your projects shows a measured result, a deployment, real users, data scale or a placing. "
                                  "Shortlisted resumes more often had at least one of these on their best project - add it where it is true."})
        if sec == 'internship':
            t, _ = ev('best_tier_neg')
            tiers = [r['tier'] for r in S['entries'] if 'tier' in r]
            if t and tiers and q and q.get('passed_tier12') is not None and q['passed_tier12'] - q['all_tier12'] >= 0.04:
                bt = min(tiers)
                S['tips'].append({'tag': t, 'text': f"Internship tier separated shortlisted students more than any wording: {100 * q['passed_tier12']:.0f}% of "
                                  f"shortlisted students had a tier 1 or 2 internship, against {100 * q['all_tier12']:.0f}% of all applicants. "
                                  + (f"Yours is {TIER[bt]}, so it already counts." if bt <= 2 else
                                     f"Your best is {TIER[bt]}; nothing to reword here, but an internship at a large firm, PSU or an IIT professor's lab "
                                     "would count for more than rewording, if you have the time.")})
        if sec == 'por' and screen == 'resume_only' and tag and q and q.get('passed_best_level_3plus') is not None:
            S['tips'].append({'tag': tag, 'text': f"This screen reads the resume alone, and POR strength counts here: {100 * q['passed_best_level_3plus']:.0f}% of shortlisted "
                              f"students had a lead role (head / lead / secretary or above), against {100 * q['all_best_level_3plus']:.0f}% of all applicants. "
                              "Strength = level, institute-wide reach, team size / people reached, a year or more in the role."})
        out['sections'].append(S)
    # --- resume-level notes ---
    if not biz:
        out['notes'].append({'tag': 'strong evidence', 'text': 'Software, quant and core screens in our data ran mostly on CGPA, department, contests '
                             'and internship tier. How your projects are worded moved them very little, so spend rewording time on your best internship, '
                             'and other time on CGPA / contest ratings.'})
    nums = [e['has_number'] for e in E if e['section'] in ('internship', 'project', 'por')]
    if nums and sum(nums) / len(nums) < 0.5:
        out['notes'].append({'tag': 'good practice', 'text': f"Only {sum(nums)} of {len(nums)} entries give a number (scale, result, team size). "
                             'Numbers make an entry easier to believe, but in our data adding them did not change shortlisting by itself, '
                             'so do this after the points above.'})
    return out
