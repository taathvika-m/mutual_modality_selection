"""
Real-data validation of Theorem 1 & 2 on MIMIC-IV Clinical Database Demo
(100 real de-identified patients, Beth Israel Deaconess Medical Center)

Run while full MIMIC-IV credentialing (CITI Data or Specimens Only Research)
is pending approval.
"""
import numpy as np
import pandas as pd
from scipy.special import digamma
from scipy.spatial.distance import cdist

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

base = "data/mimic-iv-demo/hosp/"
diag = pd.read_csv(base + "diagnoses_icd.csv.gz")
d_icd = pd.read_csv(base + "d_icd_diagnoses.csv.gz")
labs = pd.read_csv(base + "labevents.csv.gz")

diag_merged = diag.merge(d_icd, on=["icd_code", "icd_version"], how="left")
akf_patients = set(diag_merged[diag_merged['long_title'].str.contains("Acute kidney failure", na=False)]['subject_id'])
all_patients = sorted(labs['subject_id'].unique())
disease_label = np.array([1.0 if p in akf_patients else 0.0 for p in all_patients])

creat = labs[labs['itemid'] == 50912].groupby('subject_id')['valuenum'].mean()
gluc = labs[labs['itemid'] == 50931].groupby('subject_id')['valuenum'].mean()
wbc = labs[labs['itemid'] == 51301].groupby('subject_id')['valuenum'].mean()

creat_vec = np.array([creat.get(p, np.nan) for p in all_patients])
gluc_vec = np.array([gluc.get(p, np.nan) for p in all_patients])
wbc_vec = np.array([wbc.get(p, np.nan) for p in all_patients])

mask = ~(np.isnan(creat_vec) | np.isnan(gluc_vec) | np.isnan(wbc_vec))
creat_vec, gluc_vec, wbc_vec, disease_label = creat_vec[mask], gluc_vec[mask], wbc_vec[mask], disease_label[mask]

print("=== THEOREM 1 on REAL MIMIC-IV Demo Data ===")
print("Disease label: Acute Kidney Failure")
tau = 0.1
for name, vec in [("Creatinine", creat_vec), ("Glucose", gluc_vec), ("WBC", wbc_vec)]:
    mi = estimate_mi(vec, disease_label, k=5)
    print(f"{name}: I={mi:.4f} nats -> {'INCLUDE' if mi >= tau else 'EXCLUDE'}")

print("\n=== THEOREM 2: Redundancy between labs ===")
for n1, v1, n2, v2 in [("Creatinine", creat_vec, "Glucose", gluc_vec),
                        ("Creatinine", creat_vec, "WBC", wbc_vec),
                        ("Glucose", gluc_vec, "WBC", wbc_vec)]:
    mi = estimate_mi(v1, v2, k=5)
    print(f"{n1}-{n2}: I={mi:.4f} -> {'REDUNDANT' if mi > 0.7 else 'COMPLEMENTARY'}")
