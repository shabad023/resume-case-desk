"""POR quality and project depth features (quality, not relevance).

Usage: python3 -I por_project_quality.py <entries_full.parquet> <out.csv>
entries_full.parquet = parse_entries.parse() output with bullets joined by newlines (see parse_all.py).

POR (section 'por', competitive-programming / participant lines removed as they are activities, not roles)
  level   4 = top of a body (General Secretary, President, Secretary, Overall Coordinator, Chair, Convenor,
              Captain, Founder, Editor-in-chief)
          3 = second line (Joint/Additional/Deputy Secretary, Head, Lead, Manager, Vice-President, Co-convenor,
              Bhawan/Mess/Sports... Secretary, Contingent leader, Chief ...)
          2 = Coordinator, Representative, Mentor, Teaching Assistant, Senior Executive, Core member, Organiser
          1 = Member, Executive, Volunteer, Cadet, Associate
  scope   2 = institute-wide body (councils, fests, cells, placement, NSS/NCC/NSO, inter-IIT, alumni, senate)
          1 = club / group / section;  0 = bhawan, mess, department, branch, class
  scale   team size led, people reached, money raised (numbers read from the bullets)
  tenure  months between the header dates ('Present' = Oct 2026)
Project (kind project / research_project)
  thin        no real bullet (only GitHub/Link/Tools lines)
  quant       a measured result (%, accuracy/F1/AUC/RMSE..., 'x faster', 'reduced/improved by N')
  deployed    deployed / hosted / live / launched / app-store / cloud or a non-GitHub 'Link/Live/Demo' line
  users       real users, downloads, customers (a number next to them)
  data_scale  a number of rows / images / records / GB the project worked on
  award       won / runner-up / finalist / rank in a competition
  depth = quant + deployed + users + data_scale + award  (0 if thin)
"""
import re, sys
import numpy as np, pandas as pd

MON = {m: i for i, m in enumerate(['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'], 1)}
NOW = 2026 * 12 + 10
DATE = re.compile(r'(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*\'?(\d{2,4})|\b((?:19|20)\d{2})\b|(present|current|ongoing|now)', re.I)

def months(header):
    pts = []
    for m in DATE.finditer(header):
        if m.group(4):
            pts.append(NOW)
        elif m.group(1):
            y = int(m.group(2)); y = y + 2000 if y < 100 else y
            pts.append(y * 12 + MON[m.group(1)[:3].lower()])
        else:
            pts.append(int(m.group(3)) * 12 + 6)
    pts = [p for p in pts if 2015 * 12 < p <= NOW]
    if not pts:
        return np.nan
    return float(min(48, max(1, max(pts) - min(pts) + 1)))

# ---------------- POR ----------------
ACTIVITY = re.compile(r'compet[a-z]*\s*program|competitive programmer|^participa|^mentee$|^student$|^contestant|^athlete|^player$|^attendee', re.I)
TA = re.compile(r'teaching assistant|\bugta\b|\bta\b|tutor|instructor', re.I)
L3_MOD = re.compile(r'\b(vice|co\s*-?\s*conv[a-z]*|joint|additional|addl|deputy|assistant|associate secretary|asst)\b', re.I)
L4 = re.compile(r'\b(general secretary|gen\.? sec|president|overall coordinator|overall co-ordinator|chair(?:person|man|woman)?|'
                r'founder|co-founder|convenor|convener|editor[- ]in[- ]chief|captain|overall placement manager)\b', re.I)
SEC_PLAIN = re.compile(r'^(secretary|secy)\b', re.I)
L3 = re.compile(r'\b(secretary|head|lead|leader|manager|director|chief|captain|governor|in[- ]charge|'
                r'senior coordinator|overall|treasurer)\b', re.I)
L2 = re.compile(r'\b(co-?ordinator|coordinator|representative|rep|mentor|teaching assistant|ugta|ta|senior executive|'
                r'core|organi[sz]er|council member|executive manager|tutor|instructor|ambassador|editor|'
                r'senior member|associate)\b', re.I)
INST = re.compile(r'council|thomso|cognizance|e-?cell|entrepreneurship cell|placement|\bnss\b|\bncc\b|\bnso\b|national (service|cadet|sports)|'
                  r'inter[- ]?iit|alumni|\biarc\b|senate|gymkhana|institute|student affairs|\bsac\b|\bsrishti\b|'
                  r'jee cell|\bjee\b|student wellness|wellness|\bntsp\b|\bfest\b|techfest|\bgc\b|general championship|'
                  r'\bconvocation\b|\bmun\b|\bnsc\b', re.I)
LOCAL = re.compile(r'bhawan|hostel|\bmess\b|department|dept|branch|\bclass\b|batch|\bwing\b|\bhouse\b', re.I)

NUM = r'(\d[\d,]*\.?\d*)\s*(k|lakh|lakhs|lac|l|cr|crore|million|mn)?\s*\+?'
TEAM = re.compile(r'(?:team|group|committee|crew|squad|unit) of\s*' + NUM + r'|(?:led|leading|managed|managing|mentored|mentoring|'
                  r'heading|headed|supervised|coordinated|guided|trained)\s+(?:a\s+)?(?:team of\s+)?' + NUM + r'\s*'
                  r'(?:\w+\s){0,2}(?:members|volunteers|students|people|juniors|mentees|executives|coordinators|interns|cadets|freshers)', re.I)
REACH = re.compile(NUM + r'\s*(?:\w+\s){0,2}(?:students|participants|attendees|people|footfall|audience|registrations|'
                   r'visitors|teams|alumni|freshers|followers|viewers|readers|participations|attendance|residents|members)', re.I)
MONEY = re.compile(r'(?:rs\.?|inr|₹)\s*' + NUM + r'|' + r'(\d[\d,]*\.?\d*)\s*(lakh|lakhs|lac|crore|cr)\b', re.I)
MULT = {'k': 1e3, 'lakh': 1e5, 'lakhs': 1e5, 'lac': 1e5, 'l': 1e5, 'cr': 1e7, 'crore': 1e7, 'million': 1e6, 'mn': 1e6}

def val(n, u):
    try:
        v = float(n.replace(',', ''))
    except ValueError:
        return 0.0
    return v * MULT.get((u or '').lower(), 1)

NUM_RX = re.compile(NUM, re.I)
PEOPLE = r'(students|participants|attendees|people|footfall|audience|registrations|visitors|members|alumni|freshers|volunteers)\b'

def max_num(rx, text, money=False):
    """largest number (with k / lakh / crore units) inside any match of rx"""
    best = 0.0
    for m in rx.finditer(text):
        for n in NUM_RX.finditer(m.group(0)):
            v = val(n.group(1), n.group(2))
            year_like = 1990 <= v <= 2030
            if year_like and re.match(r'\s*(\+|' + PEOPLE + r')', m.group(0)[n.end():], re.I):
                year_like = False      # '2000+ students' / '2000 participants' is a count, not a year (11 Dec 2026 fix)
            if not money and (v > 1e7 or year_like):   # skip years / nonsense
                continue
            best = max(best, v)
    return best

def por_level(title):
    t = title.strip().lower()
    if not t or ACTIVITY.search(t):
        return None
    if TA.search(t):
        return 2
    if L3_MOD.search(t):
        return 3
    if L4.search(t) or SEC_PLAIN.search(t):
        return 4
    if L3.search(t):
        return 3
    if L2.search(t):
        return 2
    return 1

def org_key(org):
    o = re.sub(r',?\s*(iit|indian institute of technology)\s*roorkee.*', '', org.lower())
    return re.sub(r'[^a-z0-9 ]', '', o).strip()

# ---------------- Projects ----------------
LINKLINE = re.compile(r'^(github|git|code|repo|repository|link|links|live|demo|website|web|app|url|deployed|tools|tech stack|'
                      r'technologies|tech|stack|skills|report|paper|video|youtube|kaggle|notebook|colab|certificate)'
                      r'[^:]{0,20}:\s*(\[link\]|.*)$', re.I)
QUANT = re.compile(r'\d+(\.\d+)?\s*%|\b(accuracy|f1|auc|roc|rmse|mae|mape|precision|recall|r2|r²|bleu|rouge|map@|iou|dice|'
                   r'psnr|ssim|latency|throughput|sharpe|cagr|returns?)\b[^.]{0,40}\d|\d+(\.\d+)?\s*x\s*(faster|speed|improv|reduc|better|boost)|'
                   r'\b(reduc|improv|increas|boost|cut|decreas|lower|rais|enhanc)[a-z]*\b[^.]{0,40}\bby\s*\d', re.I)
DEPLOY = re.compile(r'\b(deploy(ed|ment)?|hosted|live (on|at)|launched|in production|production[- ]ready|play ?store|app ?store|'
                    r'vercel|netlify|heroku|render|aws|gcp|azure|firebase hosting|docker|kubernetes|published (on|to|the)|'
                    r'chrome (web )?store|pypi|npm package|released)\b', re.I)
LIVELINE = re.compile(r'^(live|demo|website|web ?app|app|deployed|link|url)[^:]{0,15}:', re.I)
USERS = re.compile(NUM + r'\s*(?:\w+\s){0,2}(users|downloads|installs|sign-?ups|visitors|subscribers|dau|mau|'
                   r'monthly active|daily active)\b|(?:used by|serving|served|onboarded|adopted by|reached|reaching|acquired)\s+'
                   + NUM, re.I)
DATA = re.compile(NUM + r'\s*(?:\w+\s){0,2}(rows|records|samples|images|data ?points|transactions|tweets|reviews|documents|'
                  r'videos|entries|patients|frames|sentences|tokens|files|pages|products|queries|logs|time ?series)|\d+\s*(gb|tb)\b', re.I)
# 11 Dec 2026: bare '1st/2nd/3rd', 'top N', 'gold/silver/bronze' removed - they set 65% of award flags
# ('top 3 categories', 'top 20 features', 'gold price'); kept only when tied to a place / prize / medal / competition.
AWARD = re.compile(r'\b(won|winner|winning|first (place|prize|position)|second (place|prize)|third (place|prize)|runner[- ]?up|finalist|'
                   r'(1st|2nd|3rd) (place|prize|position|rank)|top \d+ (teams?|finalists?|out of|among|in (the|a) )|rank(ed)? \d+|'
                   r'(gold|silver|bronze) medal|secured \d|podium)\b', re.I)


def bullets_of(body_list):
    return [b for b in body_list if b and not LINKLINE.match(b.strip())]


def main(ep, outp):
    e = pd.read_parquet(ep)
    e['body'] = e.body.fillna('')            # bullets joined with '\n'
    e['title'] = e.header.fillna('').str.split('|').str[0].str.strip()
    e['org'] = e.header.fillna('').str.split('|').str[1].fillna('').str.split(r'\s{2,}').str[0].str.strip()
    e['tenure'] = e.header.fillna('').map(months)

    # ---------- POR ----------
    p = e[e.section == 'por'].copy()
    p['lvl'] = p.title.map(por_level)
    p = p[p.lvl.notna()].copy()
    p['scope'] = np.where(p.org.str.contains(LOCAL.pattern, case=False) | p.title.str.contains(LOCAL.pattern, case=False), 0,
                          np.where(p.org.str.contains(INST.pattern, case=False) | p.title.str.contains(INST.pattern, case=False), 2, 1))
    txt = p.title + ' ' + p.body
    p['team'] = txt.map(lambda t: max_num(TEAM, t))
    p['reach'] = txt.map(lambda t: max_num(REACH, t))
    p['money'] = txt.map(lambda t: max_num(MONEY, t, money=True))
    p['quant'] = p.body.str.contains(r'\d', regex=True).astype(int)
    p['thin'] = (p.body.str.len() < 15).astype(int)
    scale = ((p.team >= 10) | (p.reach >= 200) | (p.money >= 50000)).astype(int)
    p['por_score'] = p.lvl + 0.5 * p.scope + scale + 0.5 * (p.tenure.fillna(1) >= 9)
    p['okey'] = p.org.map(org_key)
    g = p.groupby('resume_id')
    prog = p[p.okey != ''].groupby(['resume_id', 'okey']).lvl.agg(['min', 'max', 'size'])
    prog = ((prog['size'] >= 2) & (prog['max'] > prog['min'])).groupby('resume_id').any().astype(int)
    P = pd.DataFrame({
        'por_best_level': g.lvl.max(),
        'n_por_l3plus': g.lvl.apply(lambda s: (s >= 3).sum()),
        'n_por_l4': g.lvl.apply(lambda s: (s == 4).sum()),
        'por_best_score': g.por_score.max(),
        'por_top2_score': g.por_score.apply(lambda s: np.sort(s.values)[::-1][:2].sum()),
        'best_por_scope_l3': p[p.lvl >= 3].groupby('resume_id').scope.max(),
        'has_inst_lead_por': (p.lvl >= 3).mul(p.scope == 2).groupby(p.resume_id).max(),
        'por_max_team': g.team.max(),
        'por_log_reach': np.log1p(g.reach.max()),
        'por_has_money': (g.money.max() > 0).astype(int),
        'por_best_tenure': g.tenure.max(),
        'por_lead_months': p[p.lvl >= 3].groupby('resume_id').tenure.sum(),
        'por_quant_share': g.quant.mean(),
        'por_thin_share': g.thin.mean(),
        'has_por_progression': prog,
        'n_por_roles': g.size(),
    })
    P['por_max_team'] = np.log1p(P.por_max_team)

    # ---------- Projects ----------
    q = e[e.kind.isin(['project', 'research_project'])].copy()
    parts = q.body.str.split('\n')          # one item per bullet (entries file keeps bullets newline-joined)
    real = parts.map(bullets_of)
    q['real_text'] = real.map(' '.join)
    q['real_words'] = q.real_text.str.split().str.len().fillna(0)
    q['thin'] = (q.real_words < 8).astype(int)
    full = q.header.fillna('') + ' . ' + q.body
    q['p_quant'] = q.real_text.str.contains(QUANT).astype(int)
    q['p_deploy'] = (full.str.contains(DEPLOY) | parts.map(lambda L: any(LIVELINE.match(x) and 'github' not in x.lower() for x in L))).astype(int)
    q['users_n'] = q.real_text.map(lambda t: max_num(USERS, t))
    q['p_users'] = (q.users_n > 0).astype(int)
    q['p_data'] = q.real_text.str.contains(DATA).astype(int)
    q['p_award'] = full.str.contains(AWARD).astype(int)
    q['depth'] = np.where(q.thin == 1, 0, q.p_quant + q.p_deploy + q.p_users + q.p_data + q.p_award)
    h = q.groupby('resume_id')
    Q = pd.DataFrame({
        'proj_best_depth': h.depth.max(),
        'proj_top2_depth': h.depth.apply(lambda s: np.sort(s.values)[::-1][:2].sum()),
        'n_deep_projects': h.depth.apply(lambda s: (s >= 2).sum()),
        'n_thin_projects': h.thin.sum(),
        'proj_thin_share': h.thin.mean(),
        'proj_quant_share': h.p_quant.mean(),
        'has_deployed_project': h.p_deploy.max(),
        'has_project_users': h.p_users.max(),
        'proj_log_users': np.log1p(h.users_n.max()),
        'has_project_data_scale': h.p_data.max(),
        'has_project_award': h.p_award.max(),
        'proj_avg_words': h.real_words.mean(),
    })
    out = P.join(Q, how='outer')
    ids = pd.DataFrame(index=pd.Index(e.resume_id.unique(), name='resume_id'))
    out = ids.join(out)
    zero = [c for c in out.columns if c not in ('por_best_tenure', 'por_lead_months', 'best_por_scope_l3',
                                                'proj_thin_share', 'proj_quant_share', 'proj_avg_words',
                                                'por_quant_share', 'por_thin_share')]
    out[zero] = out[zero].fillna(0)
    out['por_lead_months'] = out.por_lead_months.fillna(0)
    out['best_por_scope_l3'] = out.best_por_scope_l3.fillna(-1)
    out = out.astype(float).round(4)
    out.reset_index().to_csv(outp, index=False)
    print(out.shape)
    print(out.describe().round(2).T.to_string())
    # diagnostics
    print('\nPOR level counts', p.lvl.value_counts().sort_index().to_dict(), ' scope', p.scope.value_counts().sort_index().to_dict())
    print('Project flags mean', q[['thin', 'p_quant', 'p_deploy', 'p_users', 'p_data', 'p_award']].mean().round(3).to_dict())
    p[['resume_id', 'title', 'org', 'lvl', 'scope', 'team', 'reach', 'money', 'tenure', 'por_score']].to_csv(outp.replace('.csv', '_por_entries.csv'), index=False)
    q[['resume_id', 'header', 'real_text', 'thin', 'p_quant', 'p_deploy', 'p_users', 'p_data', 'p_award', 'depth']].to_csv(outp.replace('.csv', '_proj_entries.csv'), index=False)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
