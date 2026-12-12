"""Split an anonymised IITR resume text into sections and entries.

Each entry = header line ("Title | Organisation   dates") + its bullets.
Output: one row per entry with section, kind, header, bullets text, lead flag, research flag.
Usage: python3 -I parse_entries.py <resume_root_dir> <out.parquet>
11 Dec 2026: research tag no longer fires on "self-supervised / unsupervised" in a project title
(was 'supervis'; 214 course/self projects had been turned into research projects).
"""
import os, re, sys, json
import pandas as pd

SECTIONS = {
    'Education': 'education', 'Projects': 'project', 'Internships': 'internship',
    'Experience': 'internship', 'Work Experience': 'internship',
    'Positions of Responsibility & Extra Curriculars': 'por',
    'Awards / Scholarships / Academic Achievements': 'award', 'Skills': 'skills',
    'Area of Interest': 'interest', 'References': 'references',
    'Research Publications': 'publication',
}
BULLET = re.compile(r'^\s*[•●▪◦\-\*]\s+')
DATE = re.compile(r'(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*\'?\d{2,4}|\b(19|20)\d{2}\b|present', re.I)
LEAD = re.compile(r'\b(head|lead|leader|captain|coordinator|co-ordinator|secretary|president|vice[- ]president|'
                  r'founder|co-founder|convener|convenor|manager|chair|chairperson|overall|core team|'
                  r'general secretary|joint secretary|representative|organizer|organiser|mentor|governor)\b', re.I)
RESEARCH = re.compile(r'(\bprof\b\.?|\bprofessor\b|\bdr\.|under the guidance|guided by|under the supervision|supervised by|\bsupervisor\b|\bresearch (project|intern|assistant|fellow|work)|'
                      r'\bthesis\b|b\.?tech project|\bbtp\b|\bmtp\b|\bdissertation\b)', re.I)


def parse(text):
    lines = text.split('\n')
    section, entries, cur = None, [], None
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if s in SECTIONS and len(raw) - len(raw.lstrip()) >= 10:
            section, cur = SECTIONS[s], None
            continue
        if section not in ('project', 'internship', 'por', 'award', 'publication'):
            continue
        if BULLET.match(raw):
            b = BULLET.sub('', raw).strip()
            if cur is None or section == 'award':
                # awards are bullet lists: one entry per bullet
                cur = {'section': section, 'header': '', 'bullets': []}
                entries.append(cur)
            cur['bullets'].append(b)
        elif raw[:1] not in (' ', '\t') :
            cur = {'section': section, 'header': s, 'bullets': []}
            entries.append(cur)
        else:  # continuation of previous bullet or header
            if cur is None:
                cur = {'section': section, 'header': s, 'bullets': []}
                entries.append(cur)
            elif cur['bullets']:
                cur['bullets'][-1] += ' ' + s
            else:
                cur['header'] += ' ' + s
    out = []
    for e in entries:
        h = re.sub(r'\s{2,}', '  ', e['header'])
        title = DATE.split(h)[0] if h else ''
        body = ' '.join(e['bullets'])
        kind = e['section']
        is_research = bool(RESEARCH.search(h)) or bool(re.search(
            r'under the (guidance|supervision)|guided by|\bprof\b\.?|\bprofessor\b', body[:300], re.I))
        if kind == 'project' and is_research:
            kind = 'research_project'      # counts as a research internship (project decision)
        out.append({'section': e['section'], 'kind': kind, 'header': h, 'body': body,
                    'n_bullets': len(e['bullets']),
                    'is_lead': int(bool(LEAD.search(h))) if e['section'] == 'por' else 0,
                    'is_research': int(is_research)})
    return out


if __name__ == '__main__':
    root, outp = sys.argv[1], sys.argv[2]
    rows = []
    for d in sorted(os.listdir(root)):
        for f in sorted(os.listdir(os.path.join(root, d))):
            if not f.endswith('.txt'):
                continue
            rid = f[:-4]
            txt = open(os.path.join(root, d, f), errors='ignore').read()
            for i, e in enumerate(parse(txt)):
                e.update(resume_id=rid, entry_no=i)
                rows.append(e)
    df = pd.DataFrame(rows)
    df.to_parquet(outp, index=False)
    print(df.shape)
    print(df.groupby('kind').size())
