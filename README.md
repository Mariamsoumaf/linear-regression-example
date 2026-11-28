# Linear Regression by Hand: 5 Workers Example

A small example that solves **Simple Linear Regression** step by step (Least Squares),
then proves the result with NumPy.

**Research question:** Does education affect wages?
**Model:** `ln(wage) = a + b × education`

![Regression plot](regression_plot.png)

## Data
5 real workers from the **wage1** dataset (Wooldridge, *Introductory Econometrics*,
1976 U.S. Current Population Survey).

| Person | Education (x) | Wage $ | ln(wage) (y) |
|---|---|---|---|
| 1 | 8 | 3.50 | 1.25 |
| 2 | 10 | 3.45 | 1.24 |
| 3 | 12 | 4.50 | 1.50 |
| 4 | 14 | 4.63 | 1.53 |
| 5 | 16 | 6.25 | 1.83 |

## Steps
1. **Means:** x̄ = 12, ȳ = 1.47
2. **Table:** Σ(x−x̄)(y−ȳ) = 2.90, Σ(x−x̄)² = 40
3. **Slope:** b = 2.90 / 40 = **0.0725** → each extra year of education ≈ **+7%** wage
4. **Intercept:** a = 1.47 − 0.0725 × 12 = **0.60**
5. **Errors:** SSE = Σ(y − ŷ)² = 0.0252
6. **Evaluation:** SST = 0.2354, **R² = 0.89**, **RMSE = 0.071**

**Final equation:** `ln(wage) = 0.60 + 0.0725 × education`

**Proof:** `np.polyfit` gives the same a, b and R² ✅

## Run
```bash
pip install -r requirements.txt
python example_5_workers.py
```

## What This Example Proves (and What It Doesn't)
- ✅ It proves the **method**: the hand calculation gives the same result as NumPy.
- ❌ It does **not** prove Mincer's findings. It uses only 5 workers, and they were
  chosen as typical cases (middle wage for each education level), so R² is high.
  With all 526 workers, R² is much lower (about 0.19 for education only),
  because real wages are more spread out.

## Replication of Mincer (1974)
To test the research itself, the Mincer equation was applied to **all 526 workers**
of the wage1 dataset (1976 data), which is different from Mincer's data (1959, ~31,000 men):

`ln(wage) = a + b·education + c·experience + d·experience²`

| | Mincer (1974) | This project (wage1) |
|---|---|---|
| Return to 1 year of education | 10.7% | 9.0% |
| R² (education only) | 0.067 | 0.186 |
| R² (full model) | 0.285 | 0.300 |
| Sign of experience² | negative | negative |
| 5-fold cross-validation R² | — | 0.278 |

This is a **replication**: the same model on different data gives similar results.
The results are **consistent with** Mincer's findings and **support** his model.
One replication supports a study, but it does not prove it 100%.

## References
- Mincer, J. (1974). *Schooling, Experience, and Earnings*. New York: National Bureau of Economic Research.
- Wooldridge, J. M. *Introductory Econometrics: A Modern Approach*. Dataset: wage1.س