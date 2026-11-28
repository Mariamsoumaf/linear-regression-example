"""
Linear Regression by Hand: A Small Example with 5 Real Workers
Data: wage1 dataset (Wooldridge), 1976 U.S. Current Population Survey

This script solves y = a + b*x step by step (Least Squares),
then checks the answer with NumPy and draws the line.
"""
import numpy as np
import matplotlib.pyplot as plt

# ---------------- Step 0: The data ----------------
x = np.array([8, 10, 12, 14, 16])             # years of education
wage = np.array([3.50, 3.45, 4.50, 4.63, 6.25])  # hourly wage ($)
y = np.round(np.log(wage), 2)                 # ln(wage), rounded to 2 decimals
n = len(x)

print("Step 0: Data")
print(" Person | Education (x) | Wage $ | ln(wage) (y)")
for i in range(n):
    print(
        f"   {i+1}    |      {x[i]:2d}       | {wage[i]:5.2f}  |    {y[i]:.2f}")

# ---------------- Step 1: The means ----------------
x_mean = x.mean()
y_mean = y.mean()
print(f"\nStep 1: Means -> x_mean = {x_mean:.2f}, y_mean = {y_mean:.2f}")

# ---------------- Step 2: Calculation table ----------------
dx = x - x_mean
dy = y - y_mean
dxdy = dx * dy
dx2 = dx ** 2
print("\nStep 2: Calculation table")
print(" x - x_mean | y - y_mean | (x-x_mean)(y-y_mean) | (x-x_mean)^2")
for i in range(n):
    print(
        f"    {dx[i]:5.1f}   |   {dy[i]:6.2f}   |        {dxdy[i]:6.3f}        |     {dx2[i]:5.1f}")
print(f" Sums: Sxy = {dxdy.sum():.3f}, Sxx = {dx2.sum():.1f}")

# ---------------- Step 3: Slope b ----------------
b = dxdy.sum() / dx2.sum()
print(
    f"\nStep 3: Slope b = Sxy / Sxx = {dxdy.sum():.2f} / {dx2.sum():.0f} = {b:.4f}")

# ---------------- Step 4: Intercept a ----------------
a = y_mean - b * x_mean
print(
    f"Step 4: Intercept a = y_mean - b * x_mean = {y_mean:.2f} - {b:.4f}*{x_mean:.0f} = {a:.2f}")
print(f"\nEquation: ln(wage) = {a:.2f} + {b:.4f} * education")

# ---------------- Step 5: Predictions and errors ----------------
y_hat = a + b * x
errors = y - y_hat
sse = (errors ** 2).sum()
print("\nStep 5: Predictions and errors")
print(" x  | real y | predicted y_hat | error | error^2")
for i in range(n):
    print(f" {x[i]:2d} |  {y[i]:.2f}  |      {y_hat[i]:.3f}      | {errors[i]:6.3f} | {errors[i]**2:.4f}")
print(f" SSE = {sse:.4f}")

# ---------------- Step 6: Evaluation ----------------
sst = (dy ** 2).sum()
r2 = 1 - sse / sst
rmse = np.sqrt(sse / n)
print(f"\nStep 6: Evaluation")
print(f" SST  = {sst:.4f}")
print(f" R^2  = 1 - SSE/SST = 1 - {sse:.4f}/{sst:.4f} = {r2:.3f}")
print(f" RMSE = sqrt(SSE/n) = {rmse:.3f}")

# ---------------- Proof: check with NumPy ----------------
b_np, a_np = np.polyfit(x, y, 1)
r2_np = np.corrcoef(x, y)[0, 1] ** 2
print("\nProof (NumPy polyfit):")
print(f" b = {b_np:.4f}, a = {a_np:.2f}, R^2 = {r2_np:.3f}")
print(" Match with hand calculation:",
      np.isclose(b, b_np) and np.isclose(a, a_np) and np.isclose(r2, r2_np))

# ---------------- Plot ----------------
plt.figure(figsize=(7, 4.5))
plt.scatter(x, y, s=70, label="Real data (5 workers)", zorder=3)
xs = np.linspace(7, 17, 50)
plt.plot(xs, a + b * xs, color="tab:red",
         label=f"ln(wage) = {a:.2f} + {b:.4f}x   (R² = {r2:.2f})")
plt.scatter([x_mean], [y_mean], marker="x", s=100, color="black",
            label="Mean point (12, 1.47)", zorder=4)
for i in range(n):
    plt.vlines(x[i], min(y[i], y_hat[i]), max(y[i], y_hat[i]),
               colors="gray", linestyles="dotted")
plt.xlabel("Years of education (x)")
plt.ylabel("ln(wage) (y)")
plt.title("Linear Regression by Hand: 5 Workers")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("regression_plot.png", dpi=150)
print("\nPlot saved: regression_plot.png")
plt.show()
