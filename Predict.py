import os
import pandas as pd
import numpy as np
import re
import warnings

warnings.filterwarnings('ignore')

file_path = 'dataset.csv'
for dirname, _, filenames in os.walk('/kaggle/input'):
    for f in filenames:
        if f.endswith('.csv') and 'dataset' in f:
            file_path = os.path.join(dirname, f)

if not os.path.exists(file_path):
    file_path = 'dataset.csv'

df = pd.read_csv(file_path)
orig_df = df.copy()

df['datetime'] = pd.to_datetime(df['datetime'], format='%d-%m-%Y %H:%M')
df = df.sort_values('datetime').reset_index(drop=True)

pattern = re.compile(r'NIFTY(\d{2}[A-Z]{3}\d{2})(\d+)(CE|PE)')
ce_cols, pe_cols = [], []
strike_map = {}

for c in df.columns:
    match = pattern.match(c)
    if match:
        strike_map[c] = int(match.group(2))
        if match.group(3) == 'CE':
            ce_cols.append(c)
        else:
            pe_cols.append(c)

ce_cols = sorted(ce_cols, key=lambda x: strike_map[x])
pe_cols = sorted(pe_cols, key=lambda x: strike_map[x])

filled_df = df.copy()

def interpolate_strikes(df_subset, cols):
    temp = df_subset[cols].T
    temp.index = temp.index.map(strike_map)
    temp = temp.interpolate(method='pchip', limit_direction='both')
    temp = temp.reset_index(drop=True).T
    temp.columns = cols
    return temp

filled_df[ce_cols] = interpolate_strikes(filled_df, ce_cols)
filled_df[pe_cols] = interpolate_strikes(filled_df, pe_cols)

opt_cols = ce_cols + pe_cols

filled_df.set_index('datetime', inplace=True)
filled_df[opt_cols] = filled_df[opt_cols].interpolate(method='time', limit_direction='both')
filled_df.reset_index(inplace=True)

filled_df['datetime'] = filled_df['datetime'].dt.strftime('%d-%m-%Y %H:%M')

filled_path = '/kaggle/working/filled_dataset.csv' if os.path.exists('/kaggle/working') else 'filled_dataset.csv'
sub_path = '/kaggle/working/submission.csv' if os.path.exists('/kaggle/working') else 'submission.csv'

filled_df.to_csv(filled_path, index=False)

rows = []
filled = pd.read_csv(filled_path)
for col in opt_cols:
    missing = orig_df[orig_df[col].isna()].index
    for idx in missing:
        dt = orig_df.loc[idx, "datetime"]
        val = filled.loc[idx, col]
        rows.append({"id": f"{dt}||{col}", "value": val})

sub = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
sub.to_csv(sub_path, index=False)
