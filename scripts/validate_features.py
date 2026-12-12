"""Agreement of resume_features.py with the old features.csv (lost builder). Usage: python3 -I validate_features.py <raw_features.parquet> <features.csv>"""
import sys, numpy as np, pandas as pd
n = pd.read_parquet(sys.argv[1]).set_index('resume_id'); o = pd.read_csv(sys.argv[2], low_memory=False).set_index('resume_id').loc[n.index]
for c in ['cgpa','class_xii_pct','class_x_pct','n_internships','n_projects','n_por','n_por_lead','n_awards','n_publications','n_bullets',
          'pct_bullets_number','has_cp','cf_max_rating','has_jee_rank','has_olympiad']:
    a, b = o[c], pd.to_numeric(n[c], errors='coerce'); both = a.notna() & b.notna()
    print(f'{c:20s} same {(np.isclose(a, b, atol=0.051) | (a.isna() & b.isna())).mean():.3f}  corr {np.corrcoef(a[both], b[both])[0,1]:.3f}')
