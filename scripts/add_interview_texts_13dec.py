"""13 Dec 2026, step 2 of 'APPLYING THE INTERVIEW-NOTICE DATA' (PROJECT_STATE.md): texts + index.csv rows.
For every PDF linked by link_interview_notices_13dec.py (_work/match_interview_13dec.csv: 1,387 = 1,166 interview
shortlist + 221 waitlist, 46 profiles), the matched Applied resume app_<cno>_<sid> becomes
  sei_<cno>_<sid> ('Shortlisted for interview', text copied to sei/)  or  wai_<cno>_<sid> ('Waitlisted', copied to wai/).
The anonymised text is the same file (the notice zips hold byte copies of the Applied PDFs). app/<id>.txt stays on disk.
Usage: python3 -I add_interview_texts_13dec.py <project_dir>   (backup: _work/backup_before_interview_rows_13dec/index.csv)"""
import os, sys, shutil, pandas as pd
P = sys.argv[1]
bk = f'{P}/_work/backup_before_interview_rows_13dec'
os.makedirs(bk, exist_ok=True)
if not os.path.exists(f'{bk}/index.csv'):
    shutil.copy2(f'{P}/index.csv', f'{bk}/index.csv')
idx = pd.read_csv(f'{P}/index.csv', dtype=str, keep_default_na=False)
m = pd.read_csv(f'{P}/_work/match_interview_13dec.csv', dtype={'company_no': str})
assert len(m) == 1387 and m.best_id.is_unique and (m.jaccard >= 0.85).all() and (m.ratio >= 0.96).all()
STAGE = {'sei': 'Shortlisted for interview', 'wai': 'Waitlisted'}
pos = idx.reset_index().set_index('resume_id')['index']
done = 0
for _, r in m.iterrows():
    old = r.best_id; new = r.stage + old[3:]
    i = pos.get(old)
    if i is None:                       # already moved by an earlier run
        assert (idx.resume_id == new).sum() == 1, old; continue
    assert idx.at[i, 'outcome'] == 'app' and old.split('_')[1].lstrip('0') == str(int(r.company_no)), old
    assert not os.path.exists(f'{P}/{r.stage}/{new}.txt'), new
    shutil.copy2(f'{P}/app/{old}.txt', f'{P}/{r.stage}/{new}.txt')
    idx.loc[i, ['resume_id', 'outcome', 'stage']] = [new, r.stage, STAGE[r.stage]]
    done += 1
assert idx.resume_id.is_unique
idx.to_csv(f'{P}/index.csv', index=False)
print('moved', done, '| index', len(idx), idx.outcome.value_counts().to_dict())
