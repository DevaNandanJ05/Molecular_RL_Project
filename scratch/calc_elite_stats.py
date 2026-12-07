import pandas as pd
import numpy as np

df = pd.read_csv('docs/elite_candidates.csv')
print(f"Elite Cohort Statistics (N = {len(df)}):")
for col in ['docking_score', 'mw', 'logp', 'qed', 'sas', 'ro5_violations']:
    vals = df[col]
    print(f"  {col}: Mean = {vals.mean():.2f} +/- {vals.std():.2f}, Range = [{vals.min():.1f}, {vals.max():.1f}]")

hits = int(df['has_asp114'].sum())
total = len(df)
print(f"Asp114 Hit Rate: {hits}/{total} ({hits/total*100:.1f}%)")
