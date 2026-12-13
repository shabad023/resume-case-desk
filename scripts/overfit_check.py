"""Overfitting check of the final two-model setup (13 Dec 2026, Shabad's request).
Usage: python3 -I overfit_check.py <model_data_dir> <entries.parquet> <raw_features.parquet> <org_tiers.csv> <index.csv> <out_dir>
Uses final_models.py's own pieces (features, te_*, demeaning, logistic fit). Company-grouped 5-fold CV on TRAIN, 3 shuffles.
1. Seen vs unseen: mean within-company AUC on the training folds vs the held-out companies.
2. Regularisation sweep: C (inverse strength) 0.01 ... 10; overfitting shows as held-out AUC falling as C grows.
3. Learning curve: train on 25 / 50 / 75 / 100% of the training companies, score the held-out ones.
4. Label shuffle: shortlist labels shuffled inside each company -> held-out AUC must fall to ~0.5 (no leak).
5. Coefficient stability: sign of each coefficient across the 15 fold fits.
6. Untouched test companies: fit on train, score test (the 18 test profiles)."""
import sys, os, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
md, ep, rawp, tierp, idxp, out = sys.argv[1:7]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'final_models.py')).read()
src = src.split("lines = []")[0].replace("md, ep, rawp, tierp, idxp, out = sys.argv[1:7]", "").replace("sys.path.insert(0, __file__.rsplit('/', 1)[0])", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ns = dict(md=md, ep=ep, rawp=rawp, tierp=tierp, idxp=idxp, out=out, __name__='fm'); exec(compile(src, 'fm', 'exec'), ns)
tr, te, FEATURES = ns['tr'], ns['te'], ns['FEATURES']; te_tables, apply_te, demean = ns['te_tables'], ns['apply_te'], ns['demean']
lines = []
def say(s=''): print(s); lines.append(str(s))
def fitC(d, cols, C):
    med = d[cols].astype(float).median()
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    m.fit(demean(d, cols, med), d.y_passed_screen, logisticregression__sample_weight=d.sample_weight); return m, med
def run(fd, pdd, C=0.5, ycol='y_passed_screen'):
    fd = fd.copy(); pdd = pdd.copy(); fd['y_passed_screen'] = fd[ycol]
    tabs, prior = te_tables(fd); fd, pdd = apply_te(fd, tabs, prior), apply_te(pdd, tabs, prior)
    p_fit, p_pred, coefs = pd.Series(np.nan, index=fd.index), pd.Series(np.nan, index=pdd.index), {}
    for g, cols in FEATURES.items():
        a, b = fd[fd.group == g], pdd[pdd.group == g]
        if a.y_passed_screen.nunique() < 2 or b.empty: continue
        m, med = fitC(a, cols, C)
        p_fit[a.index] = m.predict_proba(demean(a, cols, med))[:, 1]; p_pred[b.index] = m.predict_proba(demean(b, cols, med))[:, 1]
        coefs[g] = pd.Series(m[-1].coef_[0], index=cols)
    return p_fit, p_pred, coefs
def auc(d, p, ycol='y_passed_screen'):
    s = d.assign(p=p.values); s = s[(s.eval_ok == 1) & s.p.notna()]
    v = [roc_auc_score(g[ycol], g.p) for _, g in s.groupby('company_role') if g[ycol].nunique() == 2]
    return np.mean(v) if v else np.nan
def by_group(d, p):
    return {g: auc(d[d.group == g], p[d.group == g]) for g in ('business', 'tech')}
splits = [(a, b) for sd in (1, 2, 3) for a, b in GroupKFold(5, shuffle=True, random_state=sd).split(tr, tr.y_passed_screen, tr.company_no)]
# 1 + 2
say('1-2. Seen (training companies) vs unseen (held-out companies) AUC, by regularisation C (final models use C = 0.5)')
rows = []; COEF = []
for C in (0.01, 0.05, 0.5, 2, 10):
    seen, unseen, ub, ut = [], [], [], []
    for a, b in splits:
        pf, pp, co = run(tr.iloc[a], tr.iloc[b], C)
        seen.append(auc(tr.iloc[a], pf)); unseen.append(auc(tr.iloc[b], pp)); g = by_group(tr.iloc[b], pp); ub.append(g['business']); ut.append(g['tech'])
        if C == 0.5: COEF.append(co)
    rows.append(dict(C=C, seen=np.mean(seen), unseen=np.mean(unseen), gap=np.mean(seen) - np.mean(unseen), unseen_business=np.nanmean(ub), unseen_tech=np.nanmean(ut)))
say(pd.DataFrame(rows).round(3).to_string(index=False))
# 3 learning curve
say('\n3. Learning curve: share of training companies used -> AUC on held-out companies')
rng = np.random.default_rng(0); rows = []
for frac in (0.25, 0.5, 0.75, 1.0):
    v = []
    for a, b in splits:
        fa = tr.iloc[a]; comps = fa.company_no.unique()
        keep = rng.choice(comps, max(4, int(round(frac * len(comps)))), replace=False) if frac < 1 else comps
        _, pp, _ = run(fa[fa.company_no.isin(keep)], tr.iloc[b]); v.append(auc(tr.iloc[b], pp))
    rows.append(dict(share_of_companies=frac, heldout_auc=np.mean(v)))
say(pd.DataFrame(rows).round(3).to_string(index=False))
# 4 label shuffle
say('\n4. Labels shuffled inside each company (should give ~0.50 if nothing leaks)')
v = []
for sd, (a, b) in enumerate(splits[:5]):
    d = tr.copy(); r = np.random.default_rng(sd)
    d['y_shuf'] = d.groupby('company_role').y_passed_screen.transform(lambda s: r.permutation(s.values))
    _, pp, _ = run(d.iloc[a], d.iloc[b], ycol='y_shuf'); v.append(auc(d.iloc[b], pp, 'y_shuf'))
say(f'held-out AUC with shuffled labels: {np.mean(v):.3f} (5 folds: {", ".join(f"{x:.3f}" for x in v)})')
# 5 coefficient stability
say('\n5. Coefficient sign stability across 15 fold fits (C = 0.5)')
for g in ('business', 'tech'):
    C_ = pd.DataFrame([c[g] for c in COEF if g in c])
    st = pd.DataFrame({'mean': C_.mean(), 'sd': C_.std(), 'same_sign_share': (np.sign(C_) == np.sign(C_.mean())).mean()})
    st = st.reindex(st['mean'].abs().sort_values(ascending=False).index)
    say(f'{g}: {int((st.same_sign_share == 1).sum())} of {len(st)} features keep the same sign in every fit; unstable (< 80%): '
        + (', '.join(f'{k} ({v:.0%}, mean {m:+.3f})' for k, v, m in zip(st.index, st.same_sign_share, st['mean']) if v < 0.8) or 'none'))
    st.round(3).to_csv(f'{out}/overfit_coef_stability_{g}.csv')
# 6 test
pf, pp, _ = run(tr, te)
say(f'\n6. Fit on train, score the 18 test companies: seen (train) {auc(tr, pf):.3f}, test {auc(te, pp):.3f} ' + str({k: round(v, 3) for k, v in by_group(te, pp).items()}))
open(f'{out}/overfit_check_out.txt', 'w').write('\n'.join(lines) + '\n')
