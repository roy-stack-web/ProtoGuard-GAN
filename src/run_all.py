import os
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import kagglehub
from ctgan import CTGAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score
from constraint_validator import evaluate_flow_constraints

os.makedirs("experiments", exist_ok=True)
os.makedirs("results", exist_ok=True)

# 1. Load UNSW-NB15 dataset
path = kagglehub.dataset_download("mrwellsdavid/unsw-nb15")
train = pd.read_csv(os.path.join(path, "UNSW_NB15_training-set.csv"))
test = pd.read_csv(os.path.join(path, "UNSW_NB15_testing-set.csv"))
rare_attacks = ['Analysis', 'Backdoor', 'Shellcode', 'Worms']

# 2. Full Real-Data Audit (Train + Test by Category)
violation_rows = []
for split_name, df_split in [("Train (82k)", train), ("Test (175k)", test)]:
    for cat in ['ALL'] + sorted(df_split['attack_cat'].unique()):
        sub = df_split if cat == 'ALL' else df_split[df_split['attack_cat'] == cat]
        res = evaluate_flow_constraints(sub)
        violation_rows.append({
            'Split': split_name, 'Category': cat, 'Total_Rows': len(sub),
            'R1_ZeroBytes': int(res['r1'].sum()), 'R2_Heuristic_20B': int(res['r2'].sum()),
            'R3_InvalidState': int(res['r3'].sum()), 'R4_NonTCP_Win': int(res['r4'].sum()),
            'Total_Violations': int(res['any_invalid'].sum()),
            'Violation_Rate_%': round(res['any_invalid'].mean() * 100, 3)
        })
pd.DataFrame(violation_rows).to_csv("experiments/violation_analysis.csv", index=False)

# 3. Train CTGAN (seed=42) & Audit 1,000 Synthetic Flows
rare_df = train[train['attack_cat'].isin(rare_attacks)].drop(columns=['id', 'label'])
text_cols = ['proto', 'service', 'state', 'attack_cat']

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
gan = CTGAN(epochs=50, verbose=False)
gan.fit(rare_df, discrete_columns=text_cols)

fake_1000 = gan.sample(1000)
syn_res = evaluate_flow_constraints(fake_1000)
syn_summary = pd.DataFrame([
    {'Check': 'R1: Zero-Byte Flow', 'Violations': int(syn_res['r1'].sum()), 'Denominator': 1000, 'Rate_%': round(syn_res['r1'].mean()*100, 1)},
    {'Check': 'R2: Min Flow-Byte Heuristic', 'Violations': int(syn_res['r2'].sum()), 'Denominator': 1000, 'Rate_%': round(syn_res['r2'].mean()*100, 1)},
    {'Check': 'R3: Connectionless State', 'Violations': int(syn_res['r3'].sum()), 'Denominator': 1000, 'Rate_%': round(syn_res['r3'].mean()*100, 1)},
    {'Check': 'R4: Non-TCP Window Size', 'Violations': int(syn_res['r4'].sum()), 'Denominator': 1000, 'Rate_%': round(syn_res['r4'].mean()*100, 1)},
    {'Check': 'TOTAL (Any Rule Violated)', 'Violations': int(syn_res['any_invalid'].sum()), 'Denominator': 1000, 'Rate_%': round(syn_res['any_invalid'].mean()*100, 1)}
])
syn_summary.to_csv("experiments/synthetic_audit_summary.csv", index=False)

# Save Chart
plt.figure(figsize=(8, 4.5))
labels = ['R1: Zero Bytes', 'R2: <20B Heuristic', 'R3: Invalid State', 'R4: Non-TCP Win']
vals = [int(syn_res['r1'].sum()), int(syn_res['r2'].sum()), int(syn_res['r3'].sum()), int(syn_res['r4'].sum())]
bars = plt.bar(labels, vals, color=['#e74c3c', '#e67e22', '#9b59b6', '#2980b9'])
plt.title(f"Flow-Level Consistency Violations in 1,000 CTGAN Flows ({int(syn_res['any_invalid'].sum())}/1000)", fontsize=10.5, fontweight='bold')
plt.ylabel("Violating Flows (out of 1,000)")
plt.ylim(0, max(vals) + 100)
for b in bars:
    plt.text(b.get_x() + b.get_width()/2, b.get_height() + 12, f"{int(b.get_height())}", ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig("results/audit_chart.png", dpi=300)
plt.close()

# 4. 5-Seed Statistical Evaluation (+1,000 Exact Sample Parity)
seeds = [42, 100, 2024, 7, 99]
base_train = train.drop(columns=['id', 'label'])

def evaluate_rf(train_df, test_df, seed):
    comb = pd.concat([train_df.drop(columns=['attack_cat']), test_df.drop(columns=['id', 'label', 'attack_cat'])])
    comb_enc = pd.get_dummies(comb, columns=['proto', 'service', 'state'])
    X_tr, y_tr = comb_enc.iloc[:len(train_df)], train_df['attack_cat'].isin(rare_attacks).astype(int)
    X_te, y_te = comb_enc.iloc[len(train_df):], test_df['attack_cat'].isin(rare_attacks).astype(int)
    clf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_te)
    return precision_score(y_te, preds)*100, recall_score(y_te, preds)*100, f1_score(y_te, preds)*100

exp_records = []
for s in seeds:
    torch.manual_seed(s)
    np.random.seed(s)
    p_b, r_b, f_b = evaluate_rf(base_train, test, s)
    exp_records.append({'Seed': s, 'Method': '1. Baseline (No GAN)', 'Precision': p_b, 'Recall': r_b, 'F1': f_b})

    raw_1000 = gan.sample(1000)
    p_r, r_r, f_r = evaluate_rf(pd.concat([base_train, raw_1000], ignore_index=True), test, s)
    exp_records.append({'Seed': s, 'Method': '2. Raw GAN (+1000)', 'Precision': p_r, 'Recall': r_r, 'F1': f_r})

    valid_list = []
    while sum(len(x) for x in valid_list) < 1000:
        batch = gan.sample(2000)
        res_b = evaluate_flow_constraints(batch)
        valid_list.append(batch[~res_b['any_invalid']])
    clean_1000 = pd.concat(valid_list, ignore_index=True).head(1000)
    p_c, r_c, f_c = evaluate_rf(pd.concat([base_train, clean_1000], ignore_index=True), test, s)
    exp_records.append({'Seed': s, 'Method': '3. ProtoGuard (+1000 Valid)', 'Precision': p_c, 'Recall': r_c, 'F1': f_c})

pd.DataFrame(exp_records).to_csv("experiments/ids_comparison.csv", index=False)
print("All experiments completed and saved to experiments/ and results/.")
