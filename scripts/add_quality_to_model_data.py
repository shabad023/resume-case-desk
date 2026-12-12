"""Add POR-quality and project-depth columns (por_project_quality.py output) to train/test.
Usage: python3 -I add_quality_to_model_data.py <quality.csv> <model_data_dir> <out_dir>"""
import sys, pandas as pd
qp, md, out = sys.argv[1:4]
Q = pd.read_csv(qp)
for name in ['train', 'test']:
    d = pd.read_csv(f'{md}/{name}.csv', low_memory=False)
    d = d.drop(columns=[c for c in Q.columns if c != 'resume_id' and c in d.columns]).merge(Q, on='resume_id', how='left')
    d.to_csv(f'{out}/{name}.csv', index=False)
    print(name, d.shape, 'quality filled:', d.por_best_level.notna().sum())
