"""Turn a channeli portal resume PDF into the text format the models were trained on (12 Dec 2026).

    python3 scripts/portal_pdf.py resume.pdf [out.txt]

The training texts are `pdftotext -layout` output with the top block and school names rewritten by the anonymiser:
    CANDIDATE: [CANDIDATE]
    Year: UG (IV Year I Semester)
    Program: BS (Chemical Sciences)
    Expected graduation: 2027
and every Class X / XII line as '   2022    Intermediate (Class XII)    [SCHOOL]    93.20 %'.
This script does the same rewrite, so a fresh portal PDF gets the same features as the training rows
(name, phone, e-mail and registration number are dropped; nothing personal is kept).
"""
import re, subprocess, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resume_features import _pe

YEAR = re.compile(r'^(UG|PG|PhD|Ph\.D\.?)\s*\(.*Semester\)', re.I)
SCHOOL_ROW = re.compile(r'^(\s*)((?:19|20)\d{2})\s{2,}(.*?\((?:Class X|Class XII)\))\s{2,}(.*?)\s{2,}(\S.*?)\s*$')


def pdf_text(path):
    r = subprocess.run(['pdftotext', '-layout', path, '-'], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        raise ValueError('Could not read text from this PDF (is it a scanned image?)')
    return r.stdout


def left_col(line):
    """Header lines carry the institute logo text in a right column; keep the left part only."""
    return re.split(r'\s{6,}', line.strip())[0].strip()


def convert(raw):
    lines = raw.split('\n')
    # header = everything before the first section heading
    first = next((i for i, l in enumerate(lines)
                  if l.strip() in _pe.SECTIONS and len(l) - len(l.lstrip()) >= 10), None)
    if first is None:
        raise ValueError('This does not look like a channeli portal resume (no section headings found).')
    head = [left_col(l) for l in lines[:first] if l.strip()]
    yi = next((i for i, h in enumerate(head) if YEAR.match(h)), None)
    if yi is None:
        raise ValueError('Could not find the year line, e.g. "UG (IV Year I Semester)", at the top of the resume.')
    year = head[yi]
    program = head[yi + 1] if yi + 1 < len(head) and ':' not in head[yi + 1] else ''
    grad = ''
    for h in head:
        m = re.search(r'Registration No:\s*\S*?/(\d{4})', h)
        if m:
            grad = m.group(1)
    out = ['CANDIDATE: [CANDIDATE]', f'Year: {year}', f'Program: {program}', f'Expected graduation: {grad}', '']
    sec = None
    for l in lines[first:]:
        s = l.strip()
        if s in _pe.SECTIONS and len(l) - len(l.lstrip()) >= 10:
            sec = _pe.SECTIONS[s]
            out.append(l)
            if sec == 'references':                 # referees' names / contacts: dropped, like the training data
                out.append('[REFERENCES REMOVED]')
            continue
        if sec == 'references':
            continue
        m = SCHOOL_ROW.match(l)
        if m:
            l = f'{m.group(1)}{m.group(2)}    {m.group(3).strip()}    [SCHOOL]    {m.group(5)}'
        l = re.sub(r'(Handle\s*:\s*)[^\s,)]+', r'\1[HANDLE]', l, flags=re.I)
        if sec == 'publication':
            l = re.sub(r'^(\s*•\s*)[^"“]+?,\s*(["“])', r'\1[AUTHORS], \2', l)
        out.append(l)
    return '\n'.join(out)


def portal_text(path):
    """Text for the scorer from a .pdf (converted) or a .txt (used as it is)."""
    if path.lower().endswith('.pdf'):
        return convert(pdf_text(path))
    return open(path, errors='ignore').read()


if __name__ == '__main__':
    t = portal_text(sys.argv[1])
    if len(sys.argv) > 2:
        open(sys.argv[2], 'w').write(t)
    else:
        print(t)
