import numpy as np
from code.mi_estimator.ksg import estimate_mutual_information

def run_test():
    print("Running KSG Estimator Verification...")
    
    # 1. Setup correlated Gaussian test
    # True Mutual Information: I(X, Y) = -0.5 * ln(1 - r^2)
    r = 0.8
    exact_mi = -0.5 * np.log(1 - r**2)
    
    # Generate 5,000 synthetic 2D points with covariance r
    mean = [0, 0]
    cov = [[1.0, r], [r, 1.0]]
    rng = np.random.default_rng(seed=42)
    data = rng.multivariate_normal(mean, cov, size=5000)
    x, y = data[:, 0], data[:, 1]
    
    # 2. Test both KSG estimators with k=3
    est_mi_1 = estimate_mutual_information(x, y, k=3, method=1)
    est_mi_2 = estimate_mutual_information(x, y, k=3, method=2)
    
    print("--------------------------------------------------")
    print(f"Target Correlation (r):       {r}")
    print(f"Exact Theoretical MI:         {exact_mi:.4f} nats")
    print(f"KSG Estimator 1 (Method 1):   {est_mi_1:.4f} nats (diff: {abs(est_mi_1 - exact_mi):.4f})")
    print(f"KSG Estimator 2 (Method 2):   {est_mi_2:.4f} nats (diff: {abs(est_mi_2 - exact_mi):.4f})")
    print("--------------------------------------------------")
    
    # 3. Test independence conjecture (r = 0 should give MI ~ 0.0)
    x_indep = rng.standard_normal(size=5000)
    y_indep = rng.standard_normal(size=5000)
    
    est_indep_1 = estimate_mutual_information(x_indep, y_indep, k=3, method=1)
    est_indep_2 = estimate_mutual_information(x_indep, y_indep, k=3, method=2)
    
    print(f"Independence Test (r = 0):")
    print(f"KSG Method 1:                 {est_indep_1:.4f} nats (should be ~0.0)")
    print(f"KSG Method 2:                 {est_indep_2:.4f} nats (should be ~0.0)")
    print("--------------------------------------------------")

if __name__ == "__main__":
    run_test()
