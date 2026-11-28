"""Linear probes: ridge regression from residual-stream activations to exact quantities."""
import numpy as np

def r2_probe(X, Y, lam=1e-2, seed=0):
    """Held-out R^2 (fit on half, test on half), averaged over the columns of Y.  X (N,d), Y (N,m)."""
    rng = np.random.default_rng(seed); idx = rng.permutation(len(X)); n = len(X) // 2
    tr, te = idx[:n], idx[n:]; mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    A = np.c_[(X - mu) / sd, np.ones(len(X))]
    Wt = np.linalg.solve(A[tr].T @ A[tr] + lam * len(tr) * np.eye(A.shape[1]), A[tr].T @ Y[tr])
    res = ((A[te] @ Wt - Y[te]) ** 2).sum(0); tot = ((Y[te] - Y[tr].mean(0)) ** 2).sum(0)
    ok = tot > 1e-9 * len(te)                      # a target with no variance has no R^2: report nan, not 1
    return float(np.mean(1 - res[ok] / tot[ok])) if ok.any() else float('nan')
