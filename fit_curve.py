"""
Recover unknown parameters (theta, M, X) of the parametric curve:
    x = t*cos(theta) - e^(M|t|) * sin(0.3t) * sin(theta) + X
    y = 42 + t*sin(theta) + e^(M|t|) * sin(0.3t) * cos(theta)

Key insight: this is a rotation. Rotating the data by -theta around the
point (X, 42) should give:
    u = (x - X)*cos(theta) + (y - 42)*sin(theta) = t
    v = -(x - X)*sin(theta) + (y - 42)*cos(theta) = e^(M t) * sin(0.3 t)

So for the correct (theta, X), every point must satisfy
    v = e^(M u) * sin(0.3 u)
which lets us fit all three parameters with ordinary least squares.
"""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

data = pd.read_csv("data/xy_data.csv")
x = data["x"].to_numpy()
y = data["y"].to_numpy()

def residuals(p):
    theta, M, X = p
    u = (x - X) * np.cos(theta) + (y - 42.0) * np.sin(theta)   # = t
    v = -(x - X) * np.sin(theta) + (y - 42.0) * np.cos(theta)  # = e^(Mt) sin(0.3t)
    return v - np.exp(M * np.abs(u)) * np.sin(0.3 * u)

# Multi-start over the allowed parameter ranges to avoid local minima
best = None
rng_theta = np.linspace(0.01, np.deg2rad(50) - 0.01, 12)
rng_M = np.linspace(-0.045, 0.045, 7)
rng_X = np.linspace(1, 99, 12)

for th0 in rng_theta:
    for M0 in rng_M:
        for X0 in rng_X:
            try:
                sol = least_squares(
                    residuals, [th0, M0, X0],
                    bounds=([0, -0.05, 0], [np.deg2rad(50), 0.05, 100]),
                    method="trf",
                )
            except Exception:
                continue
            if best is None or sol.cost < best.cost:
                best = sol

theta, M, X = best.x
res = residuals(best.x)
u = (x - X) * np.cos(theta) + (y - 42.0) * np.sin(theta)

print(f"theta = {theta:.6f} rad  ({np.rad2deg(theta):.4f} deg)")
print(f"M     = {M:.6f}")
print(f"X     = {X:.6f}")
print(f"RMS residual   : {np.sqrt(np.mean(res**2)):.6g}")
print(f"Max |residual| : {np.max(np.abs(res)):.6g}")
print(f"recovered t range: {u.min():.3f} .. {u.max():.3f}  (expected 6..60)")
