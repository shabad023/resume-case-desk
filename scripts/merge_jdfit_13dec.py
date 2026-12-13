"""13 Dec 2026, step 5 of 'APPLYING THE INTERVIEW-NOTICE DATA': put the re-run JD-fit columns into train / test.
jd_weights.py now includes the 45 new JDs (+ proxies), so the family prior moved a little and every row of the six touched
families (Data, Consulting, SDE, Core, Finance, Quant) gets its JD-fit columns from the new jdfit_<family>.csv. Product rows
and all other columns are left as they were (ev_* in jdfit files = the same entry evidence already in train / test).
Usage: python3 -I merge_jdfit_13dec.py <project_dir>"""
import sys, pandas as pd
P = sys.argv[1]
FAM = ['data_analytics_ai', 'consulting_strategy_business', 'sde', 'core_hardware', 'finance_risk', 'quant_trading']
F = pd.concat([pd.read_csv(f'{P}/features_jd/jdfit_{f}.csv') for f in FAM]).set_index('resume_id')
assert F.index.is_unique
JD = [c for c in F.columns if not c.startswith('ev_')]
for name in ['train', 'test']:
    p = f'{P}/model_data/{name}.csv'
    d = pd.read_csv(p, low_memory=False)
    k = d.resume_id.isin(F.index)
    fams = d.loc[k, 'role_family'].unique()
    assert set(d.loc[~k, 'role_family']) <= {'Product'}, set(d.loc[~k, 'role_family'])
    # ev_* sanity: same evidence as already stored
    ev = [c for c in F.columns if c.startswith('ev_')]
    assert (d.loc[k, ev].values - F.loc[d.loc[k, 'resume_id'], ev].values).__abs__().max() < 1e-9
    before = d.loc[k, 'jd_fit'].copy()
    for c in JD:
        d.loc[k, c] = F.loc[d.loc[k, 'resume_id'], c].values
    d.to_csv(p, index=False)
    ch = (d.loc[k, 'jd_fit'] - before).abs()
    print(name, d.shape, '| rows updated', k.sum(), '| jd_fit was empty for', before.isna().sum(),
          '| old rows: max |change|', round(ch.max(), 4), 'mean', round(ch.mean(), 5))
