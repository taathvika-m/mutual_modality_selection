"""
Full-scale validation of Theorem 1 & 2 on real MIMIC-IV v3.1 data
(v2 — fixes negative MI by using sklearn for continuous-vs-discrete pairs)
"""
import numpy as np
import pandas as pd
from scipy.special import digamma
from scipy.spatial.distance import cdist
from sklearn.feature_selection import mutual_info_classif

# --- KSG estimator (continuous vs continuous, for Theorem 2) ---
def estimate_mi(x, y, k=5):
    x = np.atleast_2d(x).T if x.ndim == 1 else np.asarray(x)
    y = np.atleast_2d(y).T if y.ndim == 1 else np.asarray(y)
    n = x.shape[0]
    xy = np.hstack([x, y])
    dist_xy = cdist(xy, xy, metric='chebyshev')
    dist_knn = np.sort(dist_xy, axis=1)[:, k]
    dist_x = cdist(x, x, metric='chebyshev')
    dist_y = cdist(y, y, metric='chebyshev')
    nx = np.sum(dist_x <= dist_knn[:, None], axis=1) - 1
    ny = np.sum(dist_y <= dist_knn[:, None], axis=1) - 1
    return digamma(k) - np.mean(digamma(nx + 1) + digamma(ny + 1)) + digamma(n)

base = "data/mimic-iv-full/hosp/"

print("Loading diagnoses...")
diag = pd.read_csv(base + "diagnoses_icd.csv.gz")
d_icd = pd.read_csv(base + "d_icd_diagnoses.csv.gz")

diag_merged = diag.merge(d_icd, on=["icd_code", "icd_version"], how="left")
akf_patients = set(
    diag_merged[diag_merged['long_title'].str.contains("Acute kidney failure", na=False)]['subject_id']
)
print(f"Patients with Acute Kidney Failure diagnosis: {len(akf_patients)}")

target_items = {50912, 50931, 51301}

print("Scanning labevents.csv.gz in chunks (this takes a few minutes)...")
sums = {item: {} for item in target_items}
counts = {item: {} for item in target_items}

chunksize = 2_000_000
usecols = ["subject_id", "itemid", "valuenum"]

for i, chunk in enumerate(pd.read_csv(base + "labevents.csv.gz", usecols=usecols, chunksize=chunksize)):
    chunk = chunk[chunk["itemid"].isin(target_items)].dropna(subset=["valuenum"])
    for item in target_items:
        sub = chunk[chunk["itemid"] == item]
        grouped = sub.groupby("subject_id")["valuenum"].agg(["sum", "count"])
        for sid, row in grouped.iterrows():
            sums[item][sid] = sums[item].get(sid, 0) + row["sum"]
            counts[item][sid] = counts[item].get(sid, 0) + row["count"]
    print(f"  processed chunk {i+1} ({(i+1)*chunksize:,} rows so far)")

def mean_dict(item):
    return {sid: sums[item][sid] / counts[item][sid] for sid in sums[item]}

creat = mean_dict(50912)
gluc = mean_dict(50931)
wbc = mean_dict(51301)

all_patients = sorted(set(creat) & set(gluc) & set(wbc))
print(f"Patients with all three labs present: {len(all_patients)}")

MAX_PATIENTS = 5000
if len(all_patients) > MAX_PATIENTS:
    rng = np.random.default_rng(42)
    all_patients = list(rng.choice(all_patients, size=MAX_PATIENTS, replace=False))
    print(f"Subsampled down to {MAX_PATIENTS} patients for MI estimation")

creat_vec = np.array([creat[p] for p in all_patients])
gluc_vec = np.array([gluc[p] for p in all_patients])
wbc_vec = np.array([wbc[p] for p in all_patients])
disease_label = np.array([1 if p in akf_patients else 0 for p in all_patients])

n_positive = np.sum(disease_label == 1)
n_negative = np.sum(disease_label == 0)
print(f"Disease prevalence in sample: {n_positive} positive, {n_negative} negative "
      f"({100*n_positive/len(disease_label):.1f}%)")

# === THEOREM 1: sklearn mutual_info_classif (handles continuous X vs discrete Y) ===
print("\n=== THEOREM 1 on FULL MIMIC-IV v3.1 Data ===")
print("Disease label: Acute Kidney Failure")
print("Estimator: sklearn mutual_info_classif (proper continuous-discrete MI)")
tau = 0.05  # nats

X_matrix = np.column_stack([creat_vec, gluc_vec, wbc_vec])
mi_values = mutual_info_classif(X_matrix, disease_label, n_neighbors=5, random_state=42)

for name, mi in zip(["Creatinine", "Glucose", "WBC"], mi_values):
    print(f"  {name}: I={mi:.4f} nats -> {'INCLUDE' if mi >= tau else 'EXCLUDE'}")

# === THEOREM 2: KSG (continuous vs continuous — works correctly here) ===
print("\n=== THEOREM 2: Redundancy between labs ===")
print("Estimator: KSG (both variables continuous)")
for n1, v1, n2, v2 in [("Creatinine", creat_vec, "Glucose", gluc_vec),
                        ("Creatinine", creat_vec, "WBC", wbc_vec),
                        ("Glucose", gluc_vec, "WBC", wbc_vec)]:
    mi = estimate_mi(v1, v2, k=5)
    # KSG can produce small negative values near zero — floor at 0
    mi = max(mi, 0.0)
    print(f"  {n1}-{n2}: I={mi:.4f} -> {'REDUNDANT' if mi > 0.5 else 'COMPLEMENTARY'}")
