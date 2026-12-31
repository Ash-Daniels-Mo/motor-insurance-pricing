# Motor insurance pricing: GLM vs gradient boosting

## 1. Question
How much does gradient boosting gain over a GLM when pricing motor risk?

## 2. Key finding
The gain comes from **frequency**, not severity. Boosted frequency cuts test Poisson deviance from 0.4617 (GLM) to 0.4513, and the boosted pure premium ranks risk better (Gini 0.339 vs 0.263). On pure-premium Tweedie deviance only boosting is distinguishable from a constant premium (paired bootstrap difference -0.61, 95% CI [-1.10, -0.09]); the GLM's (-0.12, CI [-0.57, +0.56]) is not. Severity is hardly predictable from the rating factors: at the specified `alpha=1e-4` neither severity model beats a constant on Gamma deviance, and the claim-total balance on test is below 1 for both models. See [the notebook](notebooks/analysis.ipynb).

## 3. Data
freMTPL2freq + freMTPL2sev from OpenML (ids 41214 / 41215): 678,013 policies, 26,639 claim records. Train 508,509 / test 169,504 (75/25, random by policy).
Data notes: 9,116 policies had `ClaimNb > 0` but no claim amount; their claim count was set to 0 (a judgement call). 1,224 exposures above 1 were capped at 1. 195 severity records have no matching policy. Max claim count 16; largest claim 4.08 million, and the 10 largest claims are 15.6% of all claim cost.

## 4. Method
Frequency = `ClaimNb / Exposure`, Poisson loss, exposure-weighted. Severity = amount / `ClaimNb` on policies with claims, Gamma loss, weighted by `ClaimNb`. Pure premium = frequency x severity. GLMs: `PoissonRegressor` / `GammaRegressor`, `newton-cholesky`, `alpha=1e-4`, with `DrivAge` (10) and `VehAge` (6) quantile bins, log `Density`, `BonusMalus` capped at its training 99.5th percentile, one-hot `Area`, `Region`, `VehBrand`, `VehGas`, `VehPower`. Boosting: `HistGradientBoostingRegressor` (Poisson / Gamma loss, native categoricals, early stopping). All cut points learned on the training set.

## 5. Results (test set, n = 169,504)
| Model | Poisson dev (freq) | Gamma dev (sev) | Tweedie 1.9 dev (premium) [95% CI] | Gini [95% CI] | Pred/Obs claims, train / test |
|---|---|---|---|---|---|
| Constant | 0.4822 | 1.6993 | 34.917 [34.44, 35.64] | 0.067 [-0.10, 0.09] | 1.000 / 0.977 |
| GLM | 0.4617 | 1.8981 | 34.789 [34.02, 35.76] | 0.263 [0.15, 0.34] | 0.947 / 0.928 |
| Boosting | 0.4513 | 1.7779 | 34.308 [33.71, 35.20] | 0.339 [0.22, 0.45] | 0.879 / 0.863 |

Intervals: bootstrap over test policies (100 resamples, models fixed). The Gini intervals overlap, so the ranking gain is suggestive rather than established by this split. Claim-count balance (predicted/observed) is about 0.99 on test for all models. Sensitivity: a severity GLM with alpha chosen on an inner validation split (alpha = 1.0) gets Gamma dev 1.757 (still worse than the constant 1.699 on test), Tweedie 34.54, Gini 0.280. Capping per-claim severity at the training 99th percentile (15,521) lowers predicted mean severity by 20-25% and the premium balance to about 0.67 against raw observed claims, as expected. Calibration-by-decile and Lorenz plots are in the notebook.

### Stretch: direct Tweedie GLM and partial dependence
A direct `TweedieRegressor` on pure premium, powers 1.3 / 1.5 / 1.7 / 1.9, gets test Tweedie-1.9 deviance 35.05 / 34.90 / 34.83 / 34.78 and Gini 0.230 / 0.251 / 0.262 / 0.269: about level with the frequency x severity GLM (34.79, 0.263) and clearly behind boosting (34.31, 0.339). Its premium is better balanced on test (0.96-0.98) than the product GLM (0.93). The power was not chosen on the test set; all four are shown. Partial-dependence plots (5,000-policy sample, brute force) of the boosted and GLM frequency models for driver age, bonus-malus, vehicle age and density are in the notebook (section 10); SHAP was not installed, so it was not used. The README does not draw conclusions from the curves beyond what the notebook shows.

## 6. Limitations
- Random split by policy: policyholders may recur with similar profiles, so the flexible model may look optimistic; no identifiers allow a grouped or time-based split.
- Frequency x severity assumes independence; predicted frequency and severity are correlated (0.21 GLM, 0.29 boosting) and severity per claim varies with claim count.
- Claim totals are dominated by a few very large claims, so Tweedie deviance, balance and Gini are noisy; confidence intervals are wide.
- Setting claim-count to 0 for claims with no amount is a choice that may understate frequency.
- Predicted total claims is below observed for the pure premium (not for claim counts). It is not recalibrated here.
- Hyperparameters: GLM alpha fixed at 1e-4 per the brief; boosting settings (learning rate 0.05, 16 leaves, min leaf 200, L2 1.0, early stopping) were set once, not tuned.
- Rating factors (driver age, region, density, bonus-malus) raise fairness and regulatory questions; this is a methods comparison, not a pricing recommendation.

## 7. How to run
```
python -m venv .venv && .venv/Scripts/activate
pip install -r requirements.txt
python -m nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```
The first run downloads about 678k rows from OpenML (about a minute) and caches parquet in `data/`.

## 8. Reproducibility
Seed 42 (split, boosting). Versions in `requirements.txt` (Python 3.13). The inner validation split in the sensitivity section uses seed 1.
