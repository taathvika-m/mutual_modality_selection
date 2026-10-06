import numpy as np
from scipy.spatial import KDTree
from scipy.special import digamma


def estimate_mutual_information(
    x: np.ndarray,
    y: np.ndarray,
    k: int = 3,
    method: int = 1,
    jitter: float = 1e-10,
) -> float:
    """Estimates Mutual Information I(X; Y) using the

    Kraskov-Stögbauer-Grassberger (KSG) k-nearest neighbors estimator (Physical
    Review E, 2004).

    Parameters:
    - x: Array of shape (N, d_x) or (N,)
    - y: Array of shape (N, d_y) or (N,)
    - k: Number of nearest neighbors (typically 2 to 4)
    - method: 1 for I^(1) (hypercubes), 2 for I^(2) (hyper-rectangles)
    - jitter: Tiny noise amplitude to break coordinate ties/degeneracies
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]

    n_samples = x.shape[0]

    # Add tiny jitter to avoid distance ties (paper Sec. III A)
    if jitter > 0:
        rng = np.random.default_rng(seed=42)
        x = x + jitter * rng.standard_normal(x.shape)
        y = y + jitter * rng.standard_normal(y.shape)

    # Standardize marginals (paper Sec. III A)
    x = (x - np.mean(x, axis=0)) / (np.std(x, axis=0) + 1e-12)
    y = (y - np.mean(y, axis=0)) / (np.std(y, axis=0) + 1e-12)

    # Joint space under maximum norm (Chebyshev distance / L_infinity)
    z = np.hstack([x, y])
    tree_z = KDTree(z)
    tree_x = KDTree(x)
    tree_y = KDTree(y)

    # Query (k+1) neighbors because point itself is index 0 (distance 0)
    dists_z, _ = tree_z.query(z, k=k + 1, p=np.inf)
    eps = dists_z[:, k]  # distance to k-th neighbor (epsilon / 2)

    if method == 1:
        # I^(1): Count strictly inside eps - 1e-15 to mimic strict inequality < eps
        nx = np.array(
            [
                len(tree_x.query_ball_point(x[i], eps[i] - 1e-15, p=np.inf))
                - 1
                for i in range(n_samples)
            ]
        )
        ny = np.array(
            [
                len(tree_y.query_ball_point(y[i], eps[i] - 1e-15, p=np.inf))
                - 1
                for i in range(n_samples)
            ]
        )

        mi = (
            digamma(k)
            - np.mean(digamma(nx + 1) + digamma(ny + 1))
            + digamma(n_samples)
        )

    elif method == 2:
        # I^(2): Use marginal distances to kth neighbor
        k_indices = tree_z.query(z, k=k + 1, p=np.inf)[1][:, k]
        eps_x = np.max(np.abs(x - x[k_indices]), axis=1)
        eps_y = np.max(np.abs(y - y[k_indices]), axis=1)

        nx = np.array(
            [
                len(tree_x.query_ball_point(x[i], eps_x[i], p=np.inf)) - 1
                for i in range(n_samples)
            ]
        )
        ny = np.array(
            [
                len(tree_y.query_ball_point(y[i], eps_y[i], p=np.inf)) - 1
                for i in range(n_samples)
            ]
        )

        mi = (
            digamma(k)
            - (1.0 / k)
            - np.mean(digamma(nx) + digamma(ny))
            + digamma(n_samples)
        )
    else:
        raise ValueError("method must be 1 or 2")

    return float(max(0.0, mi))
