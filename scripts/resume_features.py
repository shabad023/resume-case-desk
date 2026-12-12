"""Raw resume features from an anonymised IIT Roorkee portal resume (12 Dec 2026).

Rebuilds the fields of the lost features.csv builder that the final models use, from the resume TEXT alone, so a new
resume is scored with exactly the same code that built the training data:
  program_full, program, is_pg, year_label, cgpa, class_xii_pct, class_x_pct,
  n_internships, n_projects, n_por, n_por_lead, n_awards, n_publications, n_bullets, pct_bullets_number,
  has_cp, cf_max_rating, has_jee_rank, has_olympiad, intern_orgs (for the tier lookup)
Agreement with the old features.csv: validate_features.py (cgpa, XII, X, awards 100%; internships 97.6%, PORs 99.4%,
lead PORs 93.9%, projects 89%, bullets-with-numbers 81.6% (corr 0.98), CP 97.7%, JEE 99.1%, olympiad 99.3%).
"""
import re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
_spec = importlib.util.spec_from_file_location('parse_entries', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'parse_entries.py'))
_pe = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_pe)
parse = _pe.parse

PROG = [(r'^b\.?\s?tech', 'btech'), (r'^m\.?\s?tech', 'mtech'), (r'^bs[\s-]?ms|^b\.?s\.?[\s-]?m\.?s', 'bsms'),
        (r'^int(egrated)?\.?\s*m\.?\s?tech|^imt', 'imt'), (r'^b\.?\s?arch', 'barch'), (r'^m\.?\s?arch', 'march'),
        (r'^b\.?s\.?\b|^bachelor of science', 'bs'), (r'^m\.?\s?sc', 'msc'), (r'^ph\.?\s?d', 'phd'),
        (r'^m\.?\s?des', 'mdes'), (r'^murp|^m\.?\s?urp', 'murp'), (r'^idd|dual degree', 'idd')]
NUMV = re.compile(r'(\d{1,3}(?:\.\d+)?)\s*(%)?\s*$')
XII = re.compile(r'class\s*xii|intermediate|senior secondary|\b12th\b|\bhsc\b|\bisc\b|class 12', re.I)
X = re.compile(r'class\s*x\b|matriculat|secondary school|\b10th\b|\bssc\b|\bicse\b|class 10', re.I)
CF = re.compile(r'codeforces|codechef|leetcode|atcoder', re.I)
RATING = re.compile(r'(?:rating|rated)[^\d]{0,40}(\d{3,4})|(\d{3,4})\s*(?:\+\s*)?(?:max\s*)?rating', re.I)
CP_ANY = re.compile(r'codeforces|codechef|leetcode|atcoder|\bicpc\b|competitive programming|hackerrank|google (kick ?start|code ?jam)|'
                    r'\bspecialist\b|\bexpert\b|candidate master|\bpupil\b|knight|guardian', re.I)
JEE = re.compile(r'\bjee\b|jee[- ]?(main|mains|advanced|adv)|\bair\s*\d|all india rank', re.I)
OLY = re.compile(r'olympiad|\bkvpy\b|\bntse\b', re.I)
DIGIT = re.compile(r'\d')


def program_code(full):
    s = (full or '').strip().lower()
    for rx, code in PROG:
        if re.search(rx, s):
            return code
    return None


def edu_value(line):
    m = NUMV.search(line.strip())
    if not m:
        return None
    v = float(m.group(1))
    if m.group(2) or v > 10:
        return v
    return v                                  # CGPA scale, caller decides


def extract(text):
    f = {}
    head = {}
    for l in text.split('\n')[:8]:
        if ':' in l:
            k, v = l.split(':', 1); head[k.strip().lower()] = v.strip()
    f['program_full'] = head.get('program')
    f['program'] = program_code(f['program_full'])
    f['year_label'] = head.get('year')
    f['is_pg'] = int(bool(re.match(r'(pg|phd)', (f['year_label'] or '').lower())))
    # education table: lines between 'Education' and the next section heading
    lines = text.split('\n')
    edu, inside = [], False
    for l in lines:
        s = l.strip()
        if s == 'Education' and len(l) - len(l.lstrip()) >= 10:
            inside = True; continue
        if inside and s in _pe.SECTIONS and len(l) - len(l.lstrip()) >= 10:
            break
        if inside and s and re.match(r'^\s*(19|20)\d{2}\b', l):
            edu.append(s)
    f['cgpa'] = f['class_xii_pct'] = f['class_x_pct'] = None
    for s in edu:
        v = edu_value(s)
        if v is None:
            continue
        if f['cgpa'] is None and re.search(r'roorkee', s, re.I) and v <= 10:
            f['cgpa'] = v
        elif f['class_xii_pct'] is None and XII.search(s):
            f['class_xii_pct'] = v * 9.5 if v <= 10 else v
        elif f['class_x_pct'] is None and X.search(s) and not XII.search(s):
            f['class_x_pct'] = (v * 9.5 if v <= 10 else v) or None
    E = parse(text)
    kinds = [e['kind'] for e in E]
    sec = [e['section'] for e in E]
    f['n_internships'] = sum(s == 'internship' for s in sec)
    f['n_projects'] = sum(s == 'project' for s in sec)
    f['n_por'] = sum(s == 'por' for s in sec)
    f['n_por_lead'] = sum(e['section'] == 'por' and e['is_lead'] for e in E)
    f['n_awards'] = sum(s == 'award' for s in sec)
    f['n_publications'] = sum(s == 'publication' for s in sec)
    # bullets of the entry sections, wrapped lines joined to their bullet; share that contain a number
    bl, section = [], None
    for l in lines:
        s = l.strip()
        if s in _pe.SECTIONS and len(l) - len(l.lstrip()) >= 10:
            section = _pe.SECTIONS[s]; continue
        if section in ('internship', 'project', 'por', 'award', 'publication'):
            if _pe.BULLET.match(l):
                bl.append(_pe.BULLET.sub('', l))
            elif bl and s and l[:1] in (' ', '\t'):
                bl[-1] += ' ' + s
    f['n_bullets'] = len(bl)
    f['pct_bullets_number'] = round(100 * sum(bool(DIGIT.search(b)) for b in bl) / len(bl), 1) if bl else None
    full = text
    award_text = ' '.join(e['header'] + ' ' + e['body'] for e in E if e['section'] == 'award')
    f['has_cp'] = int(bool(CP_ANY.search(full)))
    rats = []
    for m in re.finditer(r'[^.\n]*(?:codeforces|codechef|leetcode|atcoder)[^.\n]*', full, re.I):
        for r in RATING.finditer(m.group(0)):
            v = int(r.group(1) or r.group(2))
            if 800 <= v <= 3900:
                rats.append(v)
    f['cf_max_rating'] = max(rats) if rats else None
    f['has_jee_rank'] = int(bool(JEE.search(award_text)))
    f['has_olympiad'] = int(bool(OLY.search(full)))
    f['intern_orgs'] = ' || '.join(e['header'] for e in E if e['kind'] in ('internship', 'research_project'))
    return f
