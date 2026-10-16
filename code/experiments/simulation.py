# code/experiments/week2_simulation.py
import numpy as np
from code.mi_estimator.ksg import estimate_mutual_information

np.random.seed(42)
n = 2000

# Disease label (binary, roughly balanced)
disease = np.random.binomial(1, 0.4, n).astype(float)

# Imaging: strongly informative — built to correlate with disease
imaging = disease * 2.5 + np.random.randn(n) * 1.0

# Labs: moderately informative
labs = disease * 1.2 + np.random.randn(n) * 1.5

# Notes: built as pure noise — should get excluded
notes = np.random.randn(n) * 1.0
# --- Theorem 1: Modality Value ---
mi_imaging = estimate_mutual_information(imaging, disease, k=5, method=1)
mi_labs = estimate_mutual_information(labs, disease, k=5, method=1)
mi_notes = estimate_mutual_information(notes, disease, k=5, method=1)

tau = 0.1  # threshold, in nats

print("=== THEOREM 1: Modality Value ===")
for name, mi in [('imaging', mi_imaging), ('labs', mi_labs), ('notes', mi_notes)]:
    decision = "INCLUDE" if mi >= tau else "EXCLUDE"
    print(f"{name}: I={mi:.4f} nats -> {decision}")

# --- Theorem 2: Redundancy ---
mi_img_labs = estimate_mutual_information(imaging, labs, k=5, method=1)
mi_img_notes = estimate_mutual_information(imaging, notes, k=5, method=1)
mi_labs_notes = estimate_mutual_information(labs, notes, k=5, method=1)

print("\n=== THEOREM 2: Redundancy ===")
pairs = [('imaging-labs', mi_img_labs), ('imaging-notes', mi_img_notes), ('labs-notes', mi_labs_notes)]
for name, mi in pairs:
    status = "REDUNDANT (skip combining)" if mi > 0.7 else "COMPLEMENTARY (safe to combine)"
    print(f"{name}: I={mi:.4f} nats -> {status}")
