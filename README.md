# Parametric Curve Parameter Estimation

Recovering the unknown parameters (θ, M, X) of the parametric curve:

```
x = t·cos(θ) − e^(M|t|)·sin(0.3t)·sin(θ) + X
y = 42 + t·sin(θ) + e^(M|t|)·sin(0.3t)·cos(θ)
```

from 1500 unordered (x, y) points sampled on the curve for 6 < t < 60.

## Result

| Parameter | Value |
|-----------|-------|
| θ | **exactly 30°, π/6** |
| M | **0.03** |
| X | **55** |

RMS residual: ~3.5 × 10⁻⁶ (limited only by the float precision of the CSV),
recovered t values span 6.05 – 60.0, matching the stated domain.

### Submission string (Desmos / LaTeX format)

```
\left(t*\cos(0.5236)-e^{0.03\left|t\right|}\cdot\sin(0.3t)\sin(0.5236)+55,42+t*\sin(0.5236)+e^{0.03\left|t\right|}\cdot\sin(0.3t)\cos(0.5236)\right)
```

## Approach

### 1. Recognize the structure of the equations

The equations look complicated, but they are exactly a **2D rotation**.
Define a "base curve" in an intermediate frame:

```
u = t                      (a straight line along the u-axis)
v = e^(M·t)·sin(0.3t)      (a growing oscillation around it)
```

Then the given (x, y) is just (u, v) rotated by angle θ and translated by
(X, 42):

```
x = u·cos(θ) − v·sin(θ) + X
y = u·sin(θ) + v·cos(θ) + 42
```

(Since 6 < t < 60, |t| = t, so e^(M|t|) = e^(Mt).)

### 2. Invert the rotation

For a candidate (θ, X), rotating the data backwards around the point (X, 42)
must reconstruct the base curve:

```
u =  (x − X)·cos(θ) + (y − 42)·sin(θ)   →  should equal t
v = −(x − X)·sin(θ) + (y − 42)·cos(θ)   →  should equal e^(M·u)·sin(0.3u)
```

This turns a hard "distance-from-point-to-parametric-curve" problem into a
simple algebraic one: for the *correct* parameters, every data point must
satisfy `v = e^(M·u)·sin(0.3·u)` — no knowledge of each point's t value is
needed, because u *is* t.

### 3. Least-squares fit

Minimize the residual

```
r_i(θ, M, X) = v_i − e^(M·u_i)·sin(0.3·u_i)
```

over all 1500 points, using `scipy.optimize.least_squares` (Trust Region
Reflective, with the box bounds given in the assignment: 0° < θ < 50°,
−0.05 < M < 0.05, 0 < X < 100).

Because the objective is oscillatory (the sin(0.3t) term creates local
minima), a **multi-start grid** over the allowed ranges (12 × 7 × 12 initial
guesses) is used and the lowest-cost solution is kept.

### 4. Validate

- Residuals collapse to ~10⁻⁶ (i.e., the data is noiseless up to CSV
  rounding), so the solution is exact, not approximate.
- Recovered u (=t) values span 6–60, matching the stated parameter range.

![Fit verification](fit_verification.png)

## Running the code

```bash
pip install numpy pandas scipy matplotlib
python fit_curve.py
```

## Files

- `fit_curve.py` — the parameter estimation script
- `data/xy_data.csv` — provided data points
- `fit_verification.png` — fitted curve overlaid on the data
