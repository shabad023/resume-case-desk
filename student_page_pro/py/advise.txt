"""Timeline-aware advice for one resume and one job (12 Dec 2026).

    python3 scripts/advise.py models resume.txt --company "<company name>" [--months-left 0] [--semesters-left 0] [--locked]
    python3 scripts/advise.py models resume.txt --family "Consulting/Strategy/Business" --jd jd.txt --selection resume_only ...

How it works: every piece of advice is a what-if. The resume is re-scored with that one change applied (same model as
score_resume.py), and advice is ranked by how far it moves the resume's rank in the applicant pool.
Each what-if is capped at the level of the pool's top 10% of applicants (a change never pushes a feature beyond what
strong past applicants had), and rewording means one more JD-matching phrase per key ability, not a rewrite.
Only changes the student can still make in time are shown:
  --months-left    time before the resume must be final (default 0 = applying now: only rewording is possible;
                   1 = a new project, 2-4 = more projects and a new POR, 5+ = a new internship)
  --semesters-left semesters whose grades will count in the CGPA before applying (default 0)
  --locked         the resume is already verified on the portal: nothing can change (advice is skipped)
Never advised (cannot be changed): department, programme, Class XII, olympiad history, UG vs PG (JEE ranks are no longer allowed on resumes, so never shown).
"""
import sys, os, re, json, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoring import load_job, features, score, FAM
from portal_pdf import portal_text
from abilities import ABILITIES, PATTERNS
from resume_features import _pe
from featurize import entry_scores

NAME = {'tech': 'technical depth', 'data': 'data / analytics', 'product': 'product thinking', 'leadership': 'leadership',
        'comms': 'communication / stakeholders', 'ownership': 'ownership', 'research': 'research', 'problem_solving': 'problem solving',
        'business': 'business / finance', 'design': 'design'}


def jd_text(ctx, jd_path):
    if jd_path:
        return open(jd_path, errors='ignore').read()
    src = str(ctx['w'].get('jd_source', 'jd'))
    p = f"{ctx['models']}/jd_weights_{FAM[ctx['family']]}_texts.json"
    if not os.path.exists(p):
        return ''
    T = json.load(open(p))
    cno = src.split(':')[1] if src.startswith('proxy') else None
    prof = ctx['pool'].company_no.iloc[0] if len(ctx['pool']) else None
    return T.get(str(int(cno)) if cno else str(int(prof)), '')


def terms(text, ability, n=6):
    """Whole words / phrases of the JD that hit an ability's lexicon (regex stems widened to the full word)."""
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
        if len(t) > 2 and t not in out:
            out.append(t)
    return out[:n]


def year_info(text):
    """Completed semesters from the 'Year:' line, e.g. 'UG (IV Year I Semester)' -> 6."""
    m = re.search(r'Year:\s*(UG|PG|PhD)\s*\((\w+) Year (\w+) Semester', text)
    if not m:
        return None
    R = {'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6, 'VII': 7, 'VIII': 8}
    return m.group(1), (R.get(m.group(2), 1) - 1) * 2 + R.get(m.group(3), 1) - 1


def bullets_without_numbers(text, k=3):
    out, sec = [], None
    for l in text.split('\n'):
        s = l.strip()
        if s in _pe.SECTIONS and len(l) - len(l.lstrip()) >= 10:
            sec = _pe.SECTIONS[s]; continue
        if sec in ('internship', 'project', 'por') and _pe.BULLET.match(l):
            b = _pe.BULLET.sub('', l)
            if not re.search(r'\d', b):
                out.append(b[:110])
    return out[:k], len(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('models'); ap.add_argument('resume')
    ap.add_argument('--company'); ap.add_argument('--family'); ap.add_argument('--jd'); ap.add_argument('--selection', default='auto')
    ap.add_argument('--tier', action='append', default=[])
    ap.add_argument('--months-left', type=float, default=0); ap.add_argument('--semesters-left', type=int, default=0)
    ap.add_argument('--locked', action='store_true'); ap.add_argument('--json', action='store_true')
    a = ap.parse_args()
    text = portal_text(a.resume)
    ctx = load_job(a.models, a.company, a.family, a.jd, a.selection, a.tier, text)
    biz, ro = ctx['group'] == 'business', ctx['selection'] == 'resume_only'
    f0 = features(ctx, text)
    s0 = score(ctx, f0)
    out = {'job': ctx['target'], 'rank_now': round(100 * s0['pct'], 1), 'chance_now': round(100 * s0['chance'], 1),
           'pool_rate': round(100 * ctx['rate'], 1), 'actions': [], 'not_worth_it': [], 'cannot_change': []}
    if a.locked:
        out['note'] = 'Resume already verified: nothing on it can change for this application. Put the time into the test / interview.'
        return report(out, a.json)

    w = ctx['w']
    top3 = sorted(ABILITIES, key=lambda x: -w[f'w_{x}'])[:3]
    jdt = jd_text(ctx, a.jd)
    E = _pe.parse(text)
    sc = entry_scores(E)
    fit = lambda s: sum(w[f'w_{x}'] * s[x] for x in ABILITIES)
    ints = [(fit(s), e) for e, (k, _, _, s) in zip(E, sc) if k in ('internship', 'research_project')]
    best_int = max(ints, key=lambda t: t[0])[1] if ints else None

    q90 = ctx['pool'][ctx['cols']].astype(float).quantile(0.9)

    def trial(edits=None, **over):
        """Re-score with a change. Every model feature the change raises is capped at the pool's 90th percentile
        (or the student's own value if already higher): advice means 'reach what strong past applicants had', never more."""
        f = features(ctx, text, edits) if edits else dict(f0)
        for k, v in over.items():
            f[k] = v(f) if callable(v) else v
        for c in ctx['cols']:
            a0, a1 = f0.get(c), f.get(c)
            if a1 is not None and pd.notna(a1) and a0 is not None and pd.notna(a0) and a1 > a0 and pd.notna(q90[c]):
                f[c] = min(a1, max(a0, q90[c]))
        return score(ctx, f)

    A = []   # (id, title, when, guidance, score)
    # ---------- now: rewording (always possible before the resume is final) ----------
    nb, n_no = bullets_without_numbers(text)
    if f0['pct_bullets_number'] is not None and f0['pct_bullets_number'] < 80:
        A.append(('numbers', 'Put a number in more bullets', 'now (rewording)',
                  f"{n_no} internship / project / POR bullets have no number. Add the scale or result: users, rows of data, %, "
                  f"time saved, team size. For example: " + ' | '.join(f'"{b}"' for b in nb[:2]),
                  trial(pct_bullets_number=80.0)))
    if biz:
        want = {x: 'plus1' for x in top3}     # one more JD-matching phrase per top ability
        jd_words = {x: terms(jdt, x) for x in top3}
        if best_int is not None:
            have = (best_int['header'] or '') + ' ' + (best_int['body'] or '')
            miss = {x: [t for t in jd_words[x] if not re.search(re.escape(t), have, re.I)] for x in top3}
            hint = '; '.join(f"{NAME[x]}: {', '.join(miss[x][:4]) or '(say it in your own words)'}" for x in top3)
            A.append(('jd_internship', 'Rewrite your best internship in the JD\'s language', 'now (rewording)',
                      f"This JD weighs {', '.join(NAME[x] for x in top3)} most. In \"{best_int['header'][:60].strip()}\" show the work "
                      f"you actually did with these words from the JD -> {hint}. Only claim what you did: the model rewards these words "
                      f"because shortlisted resumes showed this work, so words without the work will not survive an interview.",
                      trial({'boost_best_intern': want})))
        if any(k == 'project' for k, _, _, _ in sc):
            A.append(('jd_projects', 'Rewrite your two best projects in the JD\'s language', 'now (rewording)',
                      f"Same idea for projects: lead with the {NAME[top3[0]]} / {NAME[top3[1]]} part of each project and its result.",
                      trial({'boost_top_projects': want})))
        if ro and f0.get('por_quant_share') is not None and pd.notna(f0.get('por_quant_share')):
            A.append(('por_numbers', 'Show the scale of your PORs', 'now (rewording)',
                      'This company shortlists on the resume alone, and POR strength counts a lot here. For each POR give team size, '
                      'people reached, money raised or events run (e.g. "led a 12-member team; 2,000+ participants").',
                      trial(por_quant_share_x_ro=1.0, por_log_reach_x_ro=lambda f: max(np.nan_to_num(f['por_log_reach_x_ro']), np.log1p(500)))))
    # ---------- weeks / months ----------
    # Timeline (Shabad, 13 Dec 2026): 1 month -> a new project; 2-4 months -> more projects and a new POR;
    # more than 4 months -> a new internship is realistic.
    if a.months_left >= 1:
        n_new = 2 if a.months_left >= 2 else 1
        if biz:
            A.append(('project', 'Add one project built around the JD' if n_new == 1 else 'Add one or two projects built around the JD',
                      '1+ month' if n_new == 1 else '2+ months',
                      f"A short project that shows {NAME[top3[0]]} and {NAME[top3[1]]} with a measurable result "
                      f"(e.g. using {', '.join((terms(jdt, top3[0]) + terms(jdt, top3[1]))[:4]) or 'the JD tools'})."
                      + (' With two months or more, a second project of the same kind is realistic.' if n_new == 2 else ''),
                      trial({'extra_entries': [('project', {x: 1.0 for x in top3})] * n_new}, n_projects=lambda f: f['n_projects'] + n_new)))
        elif ctx['family'] == 'Core/Hardware':
            A.append(('core_project', 'Add a hands-on core-engineering project', '1+ month',
                      'Core screens reward real engineering work (CAD / FEA / circuits / embedded / process simulation) with a result.',
                      trial(core_proj_top2_x_core=lambda f: max(f['core_proj_top2_x_core'], 0.6),
                            ev_core_x_core=lambda f: max(f['ev_core_x_core'], 0.6))))
        A.append(('award', 'Win or place in one competition', '1+ month',
                  ('A case competition / hackathon placing' if biz else 'A coding contest / hackathon / technical competition placing') +
                  ' adds an award line - awards count in both models.',
                  trial(n_awards=lambda f: f['n_awards'] + 1)))
    if a.months_left >= 2 and biz:
        # a new lead POR at club level: POR score 4.0 = the median best-POR score of resume-only applicants who list a POR
        def _por(f):
            out_ = {'n_por_lead': f['n_por_lead'] + 1}
            if ro:
                b = np.nan_to_num(f['por_best_score_x_ro']); t2 = np.nan_to_num(f['por_top2_score_x_ro'])
                s_ = sorted([b, max(t2 - b, 0.0), 4.0], reverse=True)
                out_.update(por_best_score_x_ro=s_[0], por_top2_score_x_ro=s_[0] + s_[1])
            return out_
        pv = _por(f0)
        A.append(('por', 'Take up one more position of responsibility (a lead role)', '2+ months',
                  'A lead role (coordinator / head / captain) where you can show the team size and what you ran or raised. '
                  + ('This company shortlists on the resume alone, so POR strength counts a lot.' if ro else
                     'Lead PORs count in the business model.') + ' Only take it if you can do real work in it before verification.',
                  trial(**{k: v for k, v in pv.items()})))
    if a.months_left >= 5:
        better = max(1, min(f0['best_intern_tier'], 4) - 1) if f0['best_intern_tier'] < 5 else 2
        A.append(('internship', 'Do one more internship at a tier-1 company' if better == 1 else f'Do one more internship at tier {better} or better', 'more than 4 months',
                  'Internship quality matters more than count. Skip certificate / pay-to-intern programmes (tier 4); a professor '
                  'project at IIT counts as tier 2.' + (' Pick work that matches the JD.' if biz else ''),
                  trial({'extra_entries': [('internship', {x: 0.67 for x in top3})]} if biz else None,
                        n_internships=lambda f: f['n_internships'] + 1, best_intern_tier=lambda f: min(f['best_intern_tier'], better),
                        neg_best_intern_tier=lambda f: -min(f['best_intern_tier'], better),
                        n_tier1_interns=lambda f: f['n_tier1_interns'] + (better == 1))))
    if a.months_left >= 3 and not biz:
        cur = f0['cf_rating0'] or 0
        tgt = max(cur + 300, 1400) if cur else 1400
        A.append(('cp', f'Raise your Codeforces rating to ~{tgt:.0f} and put it on the resume', '3+ months',
                  'Tech screens run on CGPA, awards and CP; a visible rating (with handle) is the most direct lever after CGPA.',
                  trial(cf_rating0=tgt, has_cp=1)))
    yi = year_info(text)
    if a.semesters_left >= 1 and f0['cgpa'] and yi and yi[1]:
        # The most CGPA can move: every remaining graded semester at SGPA 10.0 (Shabad, 13 Dec 2026). The what-if uses a
        # realistic SGPA of CGPA + 1 (max 10), which is never above that ceiling.
        done, k, cg = yi[1], a.semesters_left, f0['cgpa']
        ceiling = (cg * done + 10.0 * k) / (done + k)
        g = min(10.0, cg + 1.0)
        new = (cg * done + g * k) / (done + k)
        out['cgpa_room'] = {'semesters_done': done, 'semesters_left': k, 'now': round(cg, 3), 'max': round(ceiling, 2), 'target': round(new, 2), 'sgpa': round(g, 1)}
        A.append(('cgpa', f'Raise CGPA to ~{new:.2f}', f'{k} semester(s)',
                  f"You have {done} graded semesters behind you, so CGPA moves slowly: even 10.0 SGPA in all {k} remaining graded "
                  f"semester(s) takes it from {cg:.2f} to at most {ceiling:.2f}. "
                  + (f"A realistic goal is SGPA ~{g:.1f}, which gives ~{new:.2f}. " if g < 10 else "That needs a 10.0 every semester. ")
                  + f"CGPA is the strongest single factor in {'both models' if biz else 'tech screens'}.",
                  trial(cgpa=new)))
    elif a.semesters_left >= 1 and f0['cgpa']:
        out['not_worth_it'].append('CGPA what-if skipped: the resume header does not say how many semesters are done')
    elif a.semesters_left == 0:
        out['cannot_change'].append('CGPA (no graded semester left before this application)')
    out['cannot_change'] += ['department / programme', 'Class XII', 'olympiad history', 'UG vs PG']
    if a.months_left < 1:
        out['cannot_change'].append('new projects, PORs, internships or awards (under a month before the resume is final)')
    else:
        if a.months_left < 2 and biz:
            out['cannot_change'].append('a new position of responsibility (needs 2+ months to show real work)')
        if a.months_left < 5:
            out['cannot_change'].append('a new internship (realistic only with more than 4 months)')
    if not biz and a.months_left >= 1:
        out['not_worth_it'].append('More non-core projects or JD keywords: tech screens in this data do not reward them '
                                   '(JD-fit signal ~0.5); spend the time on CP / CGPA / awards.')

    base = s0['pct']
    for aid, title, when, why, s in A:
        d = 100 * (s['pct'] - base)
        rec = {'id': aid, 'action': title, 'when': when, 'rank_gain_pts': round(d, 1),
               'chance_after': round(100 * s['chance'], 1), 'how': why}
        if d >= 0.5:
            out['actions'].append(rec)
        else:
            out['not_worth_it'].append(f"{title} ({'no measurable gain' if d < 0.05 else f'+{d:.1f} pts only'})")
    out['actions'].sort(key=lambda r: -r['rank_gain_pts'])
    now_ids = {'numbers', 'jd_internship', 'jd_projects', 'por_numbers'}
    picked = [r['id'] for r in out['actions'] if r['id'] in now_ids]
    if len(picked) > 1:
        ed = {}
        if 'jd_internship' in picked: ed['boost_best_intern'] = {x: 'plus1' for x in top3}
        if 'jd_projects' in picked: ed['boost_top_projects'] = {x: 'plus1' for x in top3}
        over = {}
        if 'numbers' in picked: over['pct_bullets_number'] = 80.0
        if 'por_numbers' in picked:
            over['por_quant_share_x_ro'] = 1.0
            over['por_log_reach_x_ro'] = lambda f: max(np.nan_to_num(f['por_log_reach_x_ro']), np.log1p(500))
        s = trial(ed or None, **over)
        out['all_rewording_together'] = {'rank_after': round(100 * s['pct'], 1), 'chance_after': round(100 * s['chance'], 1)}
    return report(out, a.json)


def report(o, as_json):
    if as_json:
        print(json.dumps(o, indent=1, default=str)); return
    print(f"Job: {o['job']}")
    print(f"Now: better than {o['rank_now']:.0f}% of past applicants; estimated shortlist chance {o['chance_now']:.0f}% "
          f"(pool average {o['pool_rate']:.0f}%)")
    if o.get('note'):
        print(o['note']); return
    if not o['actions']:
        print('\nNo change you can still make moves the rank by more than half a point.')
    for i, r in enumerate(o['actions'], 1):
        print(f"\n{i}. {r['action']}   [{r['when']}]   rank +{r['rank_gain_pts']:.1f} pts -> chance ~{r['chance_after']:.0f}%")
        print('   ' + r['how'])
    if o.get('all_rewording_together'):
        t = o['all_rewording_together']
        print(f"\nAll rewording together: better than {t['rank_after']:.0f}% -> chance ~{t['chance_after']:.0f}%")
    if o['not_worth_it']:
        print('\nLow value for this job: ' + ' | '.join(map(str, o['not_worth_it'])))
    print('Cannot change for this application: ' + ', '.join(o['cannot_change']))
    print('\n(Estimates from past IIT Roorkee screens; the model ranks resumes with ~0.7 AUC, so treat gains as direction and size, not promises.)')


if __name__ == '__main__':
    main()
