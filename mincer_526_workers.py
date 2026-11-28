"""
Mincer Wage Equation: Linear Regression on 526 Real Workers
Data: wage1 dataset (Wooldridge), 1976 U.S. Current Population Survey

Research question: Do education and experience affect wages? By how much?

Part 2 (Linear Regression): 3 models, from simple to full Mincer equation
Part 3 (Model Evaluation): train/test split, R², RMSE, MAE, 5-fold cross-validation
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ---------------- Step 1: Load the data ----------------
data = pd.read_csv("data/wage1.csv")
print("Step 1: Data")
print(f" Rows: {len(data)} workers")
print(data[["wage", "educ", "exper"]].describe().round(2))

# ---------------- Step 2: Define the 3 models ----------------
# y = ln(wage), because a raise is a percentage, not a fixed amount
y = data["lwage"]
models = {
    "Model 1: Simple (educ)":            ["educ"],
    "Model 2: Multiple (educ + exper)":  ["educ", "exper"],
    "Model 3: Mincer (educ + exper + exper²)": ["educ", "exper", "expersq"],
}

# ---------------- Step 3: Train/test split (80% / 20%) ----------------
train_idx, test_idx = train_test_split(data.index, test_size=0.2, random_state=42)
print(f"\nStep 3: Train/test split -> train = {len(train_idx)}, test = {len(test_idx)}")

# ---------------- Step 4: Train, test and evaluate each model ----------------
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
results = []
fitted = {}
print("\nStep 4: Results")
for name, cols in models.items():
    X = data[cols]
    model = LinearRegression().fit(X.loc[train_idx], y.loc[train_idx])
    fitted[name] = (model, cols)

    pred_train = model.predict(X.loc[train_idx])
    pred_test = model.predict(X.loc[test_idx])

    r2_train = r2_score(y.loc[train_idx], pred_train)
    r2_test = r2_score(y.loc[test_idx], pred_test)
    rmse_test = np.sqrt(mean_squared_error(y.loc[test_idx], pred_test))
    mae_test = mean_absolute_error(y.loc[test_idx], pred_test)
    cv_r2 = cross_val_score(LinearRegression(), X, y, cv=kfold, scoring="r2").mean()

    coefs = " ".join(f"{'+' if c >= 0 else '-'} {abs(c):.4f}·{n}" for c, n in zip(model.coef_, cols))
    print(f"\n {name}")
    print(f"  ln(wage) = {model.intercept_:.3f} {coefs}")
    print(f"  R² train = {r2_train:.3f} | R² test = {r2_test:.3f} | "
          f"RMSE test = {rmse_test:.3f} | MAE test = {mae_test:.3f} | CV R² = {cv_r2:.3f}")
    results.append([name, r2_train, r2_test, rmse_test, mae_test, cv_r2])

table = pd.DataFrame(results, columns=["Model", "R2 train", "R2 test",
                                       "RMSE test", "MAE test", "CV R2 (5-fold)"])
print("\nStep 5: Comparison table")
print(table.round(3).to_string(index=False))

# ---------------- Step 6: Interpret the best model ----------------
best_model, best_cols = fitted["Model 3: Mincer (educ + exper + exper²)"]
b_educ, b_exper, b_expersq = best_model.coef_
peak = -b_exper / (2 * b_expersq)
print("\nStep 6: Interpretation (Model 3)")
print(f" Each extra year of education -> wage +{(np.exp(b_educ) - 1) * 100:.1f}%")
print(f" Wage is highest at about {peak:.0f} years of experience")
r2_tr, r2_te, r2_cv = table.iloc[2, 1], table.iloc[2, 2], table.iloc[2, 5]
if r2_tr - r2_te > 0.1:
    print(" Overfitting check: train R² is much higher than test R² -> possible overfitting")
else:
    print(" Overfitting check: test R² is NOT lower than train R² -> no overfitting")
print(f" Note: one split can be lucky. 5-fold CV R² ({r2_cv:.3f}) is the more reliable number.")

# ---------------- Step 7: Compare with Mincer (1974) ----------------
print("\nStep 7: Replication check vs Mincer (1974)")
print(f" Return to education: Mincer = 10.7% | This project = {b_educ*100:.1f}%")
print(f" R² full model:       Mincer = 0.285 | This project (CV) = {table.iloc[2, 5]:.3f}")

# ---------------- Step 8: Plots ----------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# (a) Education vs ln(wage) with Model 1 line
ax = axes[0, 0]
m1, _ = fitted["Model 1: Simple (educ)"]
ax.scatter(data["educ"], data["lwage"], alpha=0.35, s=15)
xs = np.linspace(0, 18, 50)
ax.plot(xs, m1.intercept_ + m1.coef_[0] * xs, color="tab:red",
        label=f"ln(wage) = {m1.intercept_:.2f} + {m1.coef_[0]:.3f}·educ")
ax.set(title="(a) Education vs ln(wage)", xlabel="Years of education", ylabel="ln(wage)")
ax.legend()

# (b) Experience effect (Model 3, education fixed at the mean)
ax = axes[0, 1]
ex = np.linspace(0, 50, 100)
educ_mean = data["educ"].mean()
pred_ex = best_model.intercept_ + b_educ * educ_mean + b_exper * ex + b_expersq * ex**2
ax.scatter(data["exper"], data["lwage"], alpha=0.35, s=15)
ax.plot(ex, pred_ex, color="tab:red", label="Model 3 (education = mean)")
ax.axvline(peak, color="gray", linestyle="--", label=f"Peak ≈ {peak:.0f} years")
ax.set(title="(b) Experience vs ln(wage)", xlabel="Years of experience", ylabel="ln(wage)")
ax.legend()

# (c) Residual plot for Model 3 (test set)
ax = axes[1, 0]
pred_test = best_model.predict(data.loc[test_idx, best_cols])
residuals = y.loc[test_idx] - pred_test
ax.scatter(pred_test, residuals, alpha=0.6, s=18)
ax.axhline(0, color="tab:red")
ax.set(title="(c) Residual plot, Model 3 (test set)",
       xlabel="Predicted ln(wage)", ylabel="Error (real − predicted)")

# (d) Model comparison
ax = axes[1, 1]
labels = ["Model 1\neduc", "Model 2\n+exper", "Model 3\n+exper²"]
w = 0.35
pos = np.arange(3)
ax.bar(pos - w/2, table["R2 test"], w, label="R² (test)")
ax.bar(pos + w/2, table["CV R2 (5-fold)"], w, label="R² (5-fold CV)")
for i in range(3):
    ax.text(pos[i] - w/2, table["R2 test"][i] + 0.005, f"{table['R2 test'][i]:.2f}", ha="center")
    ax.text(pos[i] + w/2, table["CV R2 (5-fold)"][i] + 0.005,
            f"{table['CV R2 (5-fold)'][i]:.2f}", ha="center")
ax.set_xticks(pos)
ax.set_xticklabels(labels)
ax.set(title="(d) Model comparison", ylabel="R²")
ax.legend()

plt.suptitle("Mincer Wage Equation: 526 Workers (wage1, 1976)", fontsize=14)
plt.tight_layout()
plt.savefig("mincer_results.png", dpi=150)
print("\nPlot saved: mincer_results.png")
plt.show()
