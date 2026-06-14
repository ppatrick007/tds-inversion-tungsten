"""Quick deterministic baseline (scheme B): MLP regression curve -> theta, to validate
that the inverse is learnable and surface which theta components are identifiable.
This is the fast point-estimate baseline; the SBI/NPE posterior (with UQ) is the main line.
"""
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from okmc_reverse.data.generate import load_dataset
from okmc_reverse.config.parameterization import THETA_NAMES, THETA_BOUNDS


def main():
    Th, X, _ = load_dataset("data/p3_prototype.npz")
    lo = np.array([THETA_BOUNDS[n][0] for n in THETA_NAMES])
    hi = np.array([THETA_BOUNDS[n][1] for n in THETA_NAMES])
    Th_n = (Th - lo) / (hi - lo)                       # theta -> [0,1] per-component
    Xl = np.log1p(np.maximum(X, 0.0))                  # log-compress the curve (spans decades)
    Xtr, Xte, Ytr, Yte = train_test_split(Xl, Th_n, test_size=0.2, random_state=0)
    sx = StandardScaler().fit(Xtr)
    mlp = MLPRegressor(hidden_layer_sizes=(128, 128), max_iter=800, random_state=0)
    mlp.fit(sx.transform(Xtr), Ytr)
    pred = mlp.predict(sx.transform(Xte))
    print(f"baseline MLP  train={len(Xtr)} test={len(Xte)}  curve(58)->theta(6)")
    print("per-theta test R^2 / MAE (theta normalised to [0,1]):")
    for i, name in enumerate(THETA_NAMES):
        print(f"  {name:16s} R2={r2_score(Yte[:, i], pred[:, i]):+.2f}  MAE={np.mean(np.abs(Yte[:, i]-pred[:, i])):.3f}")
    print(f"  {'OVERALL':16s} R2={r2_score(Yte, pred):+.2f}")


if __name__ == "__main__":
    main()
